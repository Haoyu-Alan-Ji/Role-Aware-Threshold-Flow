"""Generate one independent copy of a simulation design from Supplemental Material B.1."""
import argparse
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
AR1 = {"rho025": 0.25, "rho050": 0.50, "rho075": 0.75}
SETTINGS = ("baseline", *AR1, "poisson", "logistic_raw_scale",
            "weak_signal", "low_snr", "p_gt_n")


def simulate(setting, seed):
    """Return the arrays stored in one data.npz, including zero-based split indices."""
    if setting not in SETTINGS or seed not in range(400, 410):
        raise ValueError("Expected a paper setting and a seed from 400 to 409.")
    n, p = (100, 500) if setting == "p_gt_n" else (160, 100)
    low, high = (0.1, 0.5) if setting == "weak_signal" else (0.3, 2.0)
    sigma2 = 10.0 if setting == "low_snr" else 1.0  # Used only for Gaussian responses.
    family = {"poisson": "poisson", "logistic_raw_scale": "logistic"}.get(setting, "gaussian")

    # The initial draw also fixes the position in the stream for the AR(1) supports.
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p)).astype(np.float32)
    X = X - X.mean(axis=0, keepdims=True)
    X = X / (X.std(axis=0, keepdims=True) + 1e-12)
    active = np.sort(rng.choice(p, size=10, replace=False))
    beta = np.zeros(p, dtype=np.float32)
    signs = rng.choice([-1.0, 1.0], size=10).astype(np.float32)
    beta[active] = signs * rng.uniform(low, high, size=10).astype(np.float32)

    # Independent Gaussian designs use float32 throughout. The other branches
    # evaluate the response in float64 before storing the final arrays in float32.
    if setting in AR1:
        rng = np.random.default_rng(seed + 991)
        rho = AR1[setting]
        X = rng.standard_normal((n, p))
        innovation = np.sqrt(1.0 - rho * rho)
        for j in range(1, p):
            X[:, j] = rho * X[:, j - 1] + innovation * X[:, j]
        X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
        y = X @ beta.astype(np.float64) + rng.normal(0, np.sqrt(sigma2), n)
    elif family == "gaussian":
        noise = float(np.sqrt(sigma2)) * rng.standard_normal(n).astype(np.float32)
        y = X @ beta + noise
    else:
        rng = np.random.default_rng(seed + 991)
        X, beta = X.astype(np.float64), beta.astype(np.float64)
        linear = X @ beta
        if family == "poisson":
            beta *= min(0.70 / (linear.std() + 1e-12),
                        1.70 / (np.max(np.abs(linear)) + 1e-12))
            y = rng.poisson(np.exp(X @ beta))
        else:
            y = rng.binomial(1, 1 / (1 + np.exp(-linear)))
    if family == "gaussian":
        y = y - y.mean()

    order = np.random.default_rng(12345).permutation(n).astype(np.int64)
    train, val, test = np.split(order, [3 * n // 5, 4 * n // 5])
    return dict(X=X.astype(np.float32), y=y.astype(np.float32),
                beta_true=beta.astype(np.float32), family=family, sigma2=sigma2,
                noise_start=np.int64(-1), feature_names=np.array([f"x{j+1}" for j in range(p)]),
                placement=np.arange(n, dtype=np.int64), groups=np.array([], dtype=str),
                train=train, val=val, test=test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", required=True, choices=SETTINGS)
    parser.add_argument("--seed", required=True, choices=range(400, 410), type=int)
    parser.add_argument("--out", required=True, type=Path,
                        help="New directory for this case, e.g. work/designs/baseline/seed_400")
    args = parser.parse_args()
    out = args.out.expanduser().resolve()
    if out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / "work"):
        parser.error("Within this package, use a new directory under work/.")
    if out.exists():
        parser.error(f"Refusing to overwrite an existing path: {out}")
    data = simulate(args.setting, args.seed)
    n, p = data["X"].shape
    out.mkdir(parents=True, exist_ok=False)
    with (out / "data.npz").open("xb") as stream:
        np.savez_compressed(stream, **data)
    with (out / "train.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["y", *data["feature_names"]])
        for i in data["train"]:
            writer.writerow([data["y"][i], *data["X"][i]])
    with (out / "metadata.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["setting", "seed", "n", "p", "family", "sigma2", "n_train", "n_val", "n_test"])
        writer.writerow([args.setting, args.seed, n, p, data["family"], data["sigma2"],
                         len(data["train"]), len(data["val"]), len(data["test"])])
    print(f"Saved {args.setting}, seed {args.seed} in {out}")


if __name__ == "__main__":
    main()
