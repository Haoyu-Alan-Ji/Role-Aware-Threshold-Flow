"""Summarize frozen rows or an independent replay with the supplemental bootstrap."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FORMAL = RESULTS / "unified_formal"
SETTINGS = ("baseline", "rho025", "rho050", "rho075", "poisson", "logistic_raw_scale",
            "weak_signal", "low_snr", "p_gt_n")
SEEDS = tuple(range(400, 410))
MFVB = "Traditional MFVB-DSS"
RAT = "RAT-Flow"
FLOWS = (RAT, "Generic affine", "Thinner partition")
METHODS = (MFVB, *FLOWS)
TABLE1 = ("baseline", "rho050", "poisson", "logistic_raw_scale")
TABLE2 = ("baseline", "weak_signal", "low_snr", "p_gt_n")


def csv(path):
    return pd.read_csv(path, float_precision="round_trip")


def frozen_rows():
    flow = csv(FORMAL / "vi_per_seed.csv")
    mf = csv(RESULTS / "final_10seed/per_seed_scores.csv")
    mf["total_seconds"] = mf.fit_seconds + mf.generation_seconds
    mf["peak_RSS_MiB"] = mf.peak_RSS_KiB / 1024
    high = csv(RESULTS / "high_dimensional/mfvb_100C.csv")
    mf = pd.concat([mf, high], ignore_index=True)
    mf["method"] = MFVB
    identity = ["setting", "seed", "posterior_sha256", "reference_sha256", "data_sha256"]
    mf = mf.merge(csv(FORMAL / "mfvb_marginal_w1_per_seed.csv"), how="outer",
                  on=identity, validate="one_to_one")
    if len(mf) != 90 or mf.marginal_W1.isna().any():
        raise ValueError("Unmatched MFVB-DSS data, references or draws")
    return pd.concat([flow, mf], ignore_index=True)


def replay_rows():
    files = sorted(p for t in SETTINGS for p in (ROOT / "work/runs" / t).glob("seed_*/*/score.csv"))
    if len(files) != 360:
        raise ValueError("A replay summary requires all 360 simulation scores under work/runs.")
    frame = pd.concat([csv(f) for f in files], ignore_index=True)
    if not frame.groupby(["setting", "seed"]).draws_md5.nunique().eq(1).all():
        raise ValueError("The four methods need the same MH draws in each case")
    return frame


def estimate(row, name, values, statistic, indices):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Missing {name} in {row['setting']} / {row['method']}")
    row[name] = statistic(values)
    row[name + "_ci_low"], row[name + "_ci_high"] = np.quantile(
        statistic(values[indices], axis=1), [0.025, 0.975]
    )


def summarize(frame):
    """Use identical seed indices across all paired methods and metrics."""
    data = frame.set_index(["setting", "method", "seed"]).sort_index()
    expected = pd.MultiIndex.from_product([SETTINGS, METHODS, SEEDS])
    if not data.index.is_unique or len(data) != 360 or not expected.isin(data.index).all():
        raise ValueError("Expected nine settings × four methods × seeds 400–409")
    indices = np.random.default_rng(2027).integers(10, size=(5000, 10))
    posterior, selection, costs = [], [], []
    for setting in SETTINGS:
        for method in METHODS:
            group = data.loc[(setting, method)].loc[list(SEEDS)]
            key = dict(setting=setting, method=method, n_seeds=len(SEEDS))
            post, sel, cost = key.copy(), key.copy(), key.copy()
            for field in ("pairwise_SKL", "marginal_SKL", "Wasserstein_SW2"):
                estimate(post, field, group[field], np.mean, indices)
            estimate(post, "marginal_W1_x100", group.marginal_W1 * 100, np.mean, indices)
            for field in ("TPR", "FPR", "AUROC", "support_size"):
                estimate(sel, field, group[field], np.mean, indices)
            sel["truth"] = 10
            for field in ("fit_seconds", "generation_seconds", "total_seconds", "peak_RSS_MiB"):
                estimate(cost, field, group[field], np.median, indices)
            cost["peak_RSS_max_MiB"] = group.peak_RSS_MiB.max()
            posterior.append(post)
            selection.append(sel)
            costs.append(cost)
    return pd.DataFrame(posterior), pd.DataFrame(selection), pd.DataFrame(costs)


def mh_costs():
    records = csv(FORMAL / "mh_a2_per_seed.csv")
    indices = np.random.default_rng(2027).integers(10, size=(5000, 10))
    rows = []
    for setting in SETTINGS:
        group = records[records.setting == setting].sort_values("seed")
        if tuple(group.seed) != SEEDS:
            raise ValueError(f"Missing MH timing for {setting}")
        row = dict(setting=setting, method="MH", n_seeds=len(group))
        estimate(row, "fit_seconds", group.mh_runtime_s / 8, np.median, indices)
        estimate(row, "total_seconds", group.total_runtime_s / 8, np.median, indices)
        estimate(row, "peak_RSS_MiB", group.R_peak_RSS_MiB, np.median, indices)
        row["peak_RSS_max_MiB"] = group.R_peak_RSS_MiB.max()
        rows.append(row)
    return pd.DataFrame(rows)


def build_tables(frame, frozen=True):
    a1, a3, a2 = summarize(frame)
    key = ["setting", "method", "n_seeds"]
    def with_intervals(frame, *names):
        columns = [name + suffix for name in names for suffix in ("", "_ci_low", "_ci_high")]
        return frame[key + columns]

    main = with_intervals(a1, "pairwise_SKL", "marginal_SKL").merge(
        with_intervals(a3, "AUROC"), on=key, validate="one_to_one"
    ).merge(with_intervals(a2, "peak_RSS_MiB", "total_seconds"), on=key, validate="one_to_one")
    first = main[main.setting.isin(TABLE1) & main.method.isin([MFVB, RAT])].copy()
    second = main[main.setting.isin(TABLE2) & main.method.isin(FLOWS)].copy()
    if frozen:
        mh = mh_costs()
        for suffix in ("", "_ci_low", "_ci_high"):
            total = mh.set_index("setting")["total_seconds" + suffix]
            for table in (first, second):
                table["mh_total_8way_s" + suffix] = table.setting.map(total)
        a2 = pd.concat([a2, mh], ignore_index=True)
        a2["setting"] = pd.Categorical(a2.setting, SETTINGS, ordered=True)
        a2 = a2.sort_values("setting", kind="stable")
    return {"table1": first, "table2": second, "a1_posterior": a1,
            "a2_cost": a2, "a3_selection": a3}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true", help="Read independent MH-based VI scores")
    args = parser.parse_args()
    rows = replay_rows() if args.replay else frozen_rows()
    destination = ROOT / "work" / ("replay_tables" if args.replay else "checked_tables")
    destination.mkdir(parents=True, exist_ok=True)
    for name, frame in build_tables(rows, frozen=not args.replay).items():
        frame.to_csv(destination / (name + ".csv"), index=False, lineterminator="\n")
    print(f"Tables written to {destination}")


if __name__ == "__main__":
    main()
