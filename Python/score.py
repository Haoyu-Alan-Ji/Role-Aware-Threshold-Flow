"""Independent MH comparison using new draws exported by R/run_mh.R.

The frozen paper scores use a separate matched MCMC sample.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, gammaln, logsumexp
from scipy.stats import gaussian_kde, wasserstein_distance
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
REAL = ("boston", "gse32448")
METHODS = {"rat": "RAT-Flow", "affine": "Generic affine",
           "semantic_affine_control": "Thinner partition", "mfvb": "Traditional MFVB-DSS"}


def case_dir(setting, seed):
    section = "real" if setting in REAL else "simulation"
    return ROOT / "data" / section / setting / f"seed_{seed}"


def check_training_rows(case):
    """Confirm that R and Python use the same response, predictors and row order."""
    with np.load(case / "data.npz", allow_pickle=False) as z:
        rows = z["train"]
        xy = np.column_stack([z["y"][rows], z["X"][rows]])
    train = pd.read_csv(case / "train.csv", float_precision="round_trip")
    np.testing.assert_array_equal(train.to_numpy(dtype=xy.dtype), xy)


def load_reference(setting, seed):
    """Read the 5,000-draw view of an eight-chain run for this exact training set."""
    case = case_dir(setting, seed)
    directory = ROOT / "data" / "reference" / setting / f"seed_{seed}"
    descriptor = directory / "reference.csv"
    if not descriptor.is_file():
        raise FileNotFoundError(
            f"Missing {descriptor}. Run Rscript R/run_mh.R {setting} {seed} first."
        )
    check_training_rows(case)
    ref, = pd.read_csv(descriptor).to_dict("records")
    meta, = pd.read_csv(case / "metadata.csv").to_dict("records")
    draws = reference_path(setting, seed)
    expected = dict(setting=setting, seed=seed, family=meta["family"], p=meta["p"],
                    n_train=meta["n_train"], n_chains=8, iterations_per_chain=50000,
                    burnin_per_chain=10000, selection_stride=64, draws=5000,
                    train_md5=hashlib.md5((case / "train.csv").read_bytes()).hexdigest(),
                    draws_md5=hashlib.md5(draws.read_bytes()).hexdigest())
    if any(ref[k] != value for k, value in expected.items()):
        raise ValueError(f"Reference metadata or checksum differs in {directory}")
    if ref["family"] == "gaussian" and not np.isclose(ref["sigma2"], meta["sigma2"]):
        raise ValueError("Gaussian noise variance differs")
    return _read_draws(draws, meta["p"])


def _read_draws(draws, p):
    table = pd.read_csv(draws)
    expected_columns = ["draw_id"] + [f"b{j}" for j in range(p)]
    if table.columns.tolist() != expected_columns or not np.array_equal(table.draw_id, np.arange(5000)):
        raise ValueError(f"Unexpected draw layout in {draws}")
    beta = table.iloc[:, 1:].to_numpy(dtype=float)
    if not np.isfinite(beta).all():
        raise ValueError(f"Nonfinite reference draws in {draws}")
    return beta


# Frozen density grids and projection directions.
def _skl_grid(p, q, eps=1e-12):
    p = np.maximum(np.asarray(p, dtype=float), eps)
    q = np.maximum(np.asarray(q, dtype=float), eps)
    p /= p.sum()
    q /= q.sum()
    return float(0.5 * (np.sum(p * np.log(p / q)) + np.sum(q * np.log(q / p))))


def kde_skl_1d(x, y, n_grid=128):
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    if x.size < 2 or y.size < 2:
        return np.nan
    lo = min(np.quantile(x, 0.001), np.quantile(y, 0.001))
    hi = max(np.quantile(x, 0.999), np.quantile(y, 0.999))
    pad = 0.1 * (hi - lo + 1e-8)
    grid = np.linspace(lo - pad, hi + pad, int(n_grid))
    try:
        return _skl_grid(gaussian_kde(x)(grid), gaussian_kde(y)(grid))
    except (ValueError, np.linalg.LinAlgError):
        return np.nan


def kde_skl_2d(X, Y, n_grid=35):
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    xlo = min(np.quantile(X[:, 0], 0.001), np.quantile(Y[:, 0], 0.001))
    xhi = max(np.quantile(X[:, 0], 0.999), np.quantile(Y[:, 0], 0.999))
    ylo = min(np.quantile(X[:, 1], 0.001), np.quantile(Y[:, 1], 0.001))
    yhi = max(np.quantile(X[:, 1], 0.999), np.quantile(Y[:, 1], 0.999))
    gx = np.linspace(xlo - 0.1 * (xhi - xlo + 1e-8), xhi + 0.1 * (xhi - xlo + 1e-8), n_grid)
    gy = np.linspace(ylo - 0.1 * (yhi - ylo + 1e-8), yhi + 0.1 * (yhi - ylo + 1e-8), n_grid)
    xx, yy = np.meshgrid(gx, gy)
    pts = np.vstack([xx.ravel(), yy.ravel()])
    return _skl_grid(gaussian_kde(X.T)(pts), gaussian_kde(Y.T)(pts))


def _active_pairs(beta_true, max_pairs=10):
    idx = np.flatnonzero(np.abs(beta_true) > 1e-12)
    idx = idx[np.argsort(-np.abs(beta_true[idx]))]
    pairs = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            pairs.append((int(idx[a]), int(idx[b])))
    return pairs[:max_pairs]


def active_joint_sw2(B, ref_B, active_idx, seed, n_projections=256):
    """Monte Carlo sliced W2 of the FULL joint beta_A posterior (including spikes).

    Uses all VI and reference draws; integrates the empirical 1D W2 exactly even
    when the posterior sample counts differ. Projection directions are fixed by
    the dataset seed and are identical across VI methods for the same dataset.
    Returns SW2 on the original coefficient scale.
    """
    active_idx = np.asarray(active_idx, dtype=int)
    if active_idx.size == 0:
        return np.nan
    x = np.asarray(B, dtype=float)[:, active_idx]
    y = np.asarray(ref_B, dtype=float)[:, active_idx]
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return np.nan
    rng = np.random.default_rng(int(seed) + 1927)
    directions = rng.standard_normal((active_idx.size, int(n_projections)))
    directions /= np.linalg.norm(directions, axis=0, keepdims=True)
    x = np.sort(x @ directions, axis=0)
    y = np.sort(y @ directions, axis=0)
    boundaries = np.union1d(np.arange(nx + 1) / nx, np.arange(ny + 1) / ny)
    mid = (boundaries[1:] + boundaries[:-1]) / 2
    ix = np.minimum((mid * nx).astype(int), nx - 1)
    iy = np.minimum((mid * ny).astype(int), ny - 1)
    w2_squared = np.sum((boundaries[1:] - boundaries[:-1])[:, None]
                        * (x[ix] - y[iy]) ** 2, axis=0)
    return float(np.sqrt(w2_squared.mean()))


def fdp_cutoff(pip):
    # Keep entire PIP tie groups, exactly as in the accepted binary analysis.
    values, counts = np.unique(pip[pip > 0], return_counts=True)
    values, counts = values[::-1], counts[::-1]
    accepted = np.cumsum((1 - values) * counts) / np.cumsum(counts) <= .20 + 1e-12
    if not accepted.any():
        return 1.
    last = np.flatnonzero(accepted)[-1]
    lower = values[last + 1] if last + 1 < len(values) else 0.
    return float((values[last] + lower) / 2)


def pair_indices(beta_true, originals, seed):
    if beta_true.size:
        return _active_pairs(beta_true, 10)
    pairs = list(itertools.combinations(originals.tolist(), 2))
    chosen = np.random.default_rng(seed + 7482).choice(len(pairs), size=10, replace=False)
    return [pairs[i] for i in sorted(chosen)]


def heldout(data, beta):
    idx = data["test"]
    eta = data["X"][idx].astype(float) @ beta.T
    y = data["y"][idx]
    family = str(data["family"])
    if family == "gaussian":
        pred = eta.mean(axis=1)
        loss = (y - pred) ** 2
        metric = "test_MSE"
    elif family == "logistic":
        pred = np.clip(expit(eta).mean(axis=1), 1e-15, 1 - 1e-15)
        loss = -(y * np.log(pred) + (1 - y) * np.log1p(-pred))
        metric = "test_NLL"
    elif family == "poisson":
        rates = np.exp(eta)
        pred = rates.mean(axis=1)
        log_prob = y[:, None] * eta - rates - gammaln(y[:, None] + 1)
        loss = np.log(len(beta)) - logsumexp(log_prob, axis=1)
        metric = "test_NLL"
    else:
        raise ValueError(family)
    if not np.isfinite(loss).all() or not np.isfinite(pred).all():
        raise ValueError("Nonfinite held-out prediction")
    return metric, float(loss.mean()), pd.DataFrame(dict(index_zero_based=idx, y=y, posterior_mean=pred, loss=loss))


def compare(setting, seed, method, reference):
    folder = ROOT / "work" / "runs" / setting / f"seed_{seed}" / method
    case = case_dir(setting, seed) / "data.npz"
    posterior = folder / "posterior.npz"
    metadata = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    for path, field in [(case, "data_sha256"), (posterior, "posterior_sha256")]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != metadata[field]:
            raise ValueError(f"Checksum mismatch for {path}")
    if (metadata["setting"], metadata["seed"], metadata["method"]) != (setting, seed, method):
        raise ValueError(f"Wrong fit for {folder}")
    with np.load(case, allow_pickle=False) as archive:
        data = {k: archive[k] for k in ["X", "y", "beta_true", "test", "family", "noise_start"]}
    with np.load(posterior, allow_pickle=False) as archive:
        beta, active, pip = archive["B"], archive["A"].astype(bool), archive["pip"]
    if beta.shape != reference.shape or beta.shape != active.shape or not np.isfinite(beta).all():
        raise ValueError(f"Invalid draws in {folder}")
    if not np.all(beta[~active] == 0) or pip.shape != (beta.shape[1],) or not np.all((pip >= 0) & (pip <= 1)):
        raise ValueError(f"Invalid spike or PIP in {folder}")
    if method != "mfvb" or setting == "logistic_raw_scale":
        pip = active.mean(axis=0)

    truth = data["beta_true"]
    indices = np.flatnonzero(truth) if truth.size else np.arange(int(data["noise_start"]))
    marginals = [kde_skl_1d(beta[:, j], reference[:, j]) for j in indices]
    distances = [wasserstein_distance(beta[:, j], reference[:, j]) for j in indices]
    pairs = []
    for j, k in pair_indices(truth, indices, seed):
        try:
            distance = kde_skl_2d(beta[:, [j, k]], reference[:, [j, k]])
        except (ValueError, np.linalg.LinAlgError):
            distance = np.nan
        pairs.append(dict(j=j + 1, k=k + 1, pairwise_SKL=distance))
    pair_data = pd.DataFrame(pairs)
    if not np.isfinite(marginals).any() or not pair_data.pairwise_SKL.notna().any():
        raise ValueError("No valid marginal or joint density estimates")
    row = dict(setting=setting, seed=seed, method=METHODS[method], draws=len(beta),
               pairwise_SKL=pair_data.pairwise_SKL.median(), marginal_SKL=np.nanmedian(marginals),
               marginal_W1=np.median(distances), Wasserstein_SW2=active_joint_sw2(beta, reference, indices, seed),
               valid_pairs=pair_data.pairwise_SKL.count(), valid_marginals=np.isfinite(marginals).sum())
    for name in ["fit_seconds", "generation_seconds", "total_seconds", "peak_RSS_MiB"]:
        row[name] = metadata[name]
    cutoff = fdp_cutoff(pip) if setting == "logistic_raw_scale" else 0.5
    selected = pip > cutoff
    if truth.size:
        support = truth != 0
        row.update(TPR=selected[support].mean(), FPR=selected[~support].mean(),
                   AUROC=roc_auc_score(support, pip), support_size=selected.sum(), truth=support.sum())
    else:
        controls = selected[int(data["noise_start"]):]
        row.update(false_inclusions=controls.sum(), negative_controls=len(controls))
    metric, row_value, _ = heldout(data, beta)
    row[metric] = row_value
    row["reference"] = "independent component-wise MH"
    row["draws_md5"] = hashlib.md5(reference_path(setting, seed).read_bytes()).hexdigest()
    pair_data.to_csv(folder / "pairs.csv", index=False)
    pd.DataFrame([row]).to_csv(folder / "score.csv", index=False)
    return row


def reference_path(setting, seed):
    return ROOT / "data" / "reference" / setting / f"seed_{seed}" / "mcmc_beta_draws.csv.gz"


def main():
    protocol = json.loads((ROOT / "Python/protocol.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", required=True, choices=[*protocol["settings"], *REAL])
    parser.add_argument("--seed", required=True, type=int, choices=protocol["formal_seeds"])
    parser.add_argument("--method", choices=METHODS)
    args = parser.parse_args()
    methods = ["mfvb", "rat"] if args.setting in REAL else list(METHODS)
    if args.method:
        if args.method not in methods:
            parser.error("Method unavailable for this setting")
        methods = [args.method]
    reference = load_reference(args.setting, args.seed)
    with threadpool_limits(1):
        rows = [compare(args.setting, args.seed, m, reference) for m in methods]
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
