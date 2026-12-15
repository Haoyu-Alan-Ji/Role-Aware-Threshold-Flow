"""Check the archived inputs, reported epochs, timing records and tables offline."""
import hashlib
import json

import numpy as np
import pandas as pd

from .score import case_dir, check_training_rows
from .tables import FORMAL, RESULTS, ROOT, SEEDS, SETTINGS, build_tables, csv, frozen_rows


def check_simulations(rows):
    protocol = json.loads((ROOT / "Python/protocol.json").read_text(encoding="utf-8"))
    for (setting, seed), group in rows.groupby(["setting", "seed"]):
        directory = case_dir(setting, seed)
        checksum = hashlib.sha256((directory / "data.npz").read_bytes()).hexdigest()
        if not group.data_sha256.eq(checksum).all() or group.reference_sha256.nunique() != 1:
            raise ValueError(f"Inputs or references differ for {setting}, seed {seed}")
        check_training_rows(directory)
        with np.load(directory / "data.npz", allow_pickle=False) as data:
            if np.count_nonzero(data["beta_true"]) != 10:
                raise ValueError(f"Expected ten active coefficients in {directory}")
        for r in group.dropna(subset=["method_id"]).itertuples():
            config = protocol["settings"][setting][r.method_id]
            if r.method_id == "rat":
                target = config["posterior_selection"]["epoch"]
            else:
                target = config["reported_epochs"][str(seed)]
            if r.selected_epoch != target or r.training_epochs != config["full_budget"]:
                raise ValueError(f"Checkpoint or budget mismatch for {setting}, {r.method}, {seed}")
            for k in ["K", "temperature", "learning_rate", "gate_logit_slope", "gate_logit_offset",
                      "slab_mean_factor", "slab_sd_factor", "lr_floor_fraction", "lr_stage_decay"]:
                np.testing.assert_allclose(getattr(r, k), config[k], rtol=1e-12, atol=0)
    if not rows.draws.eq(5000).all():
        raise ValueError("Expected 5,000 draws in every fit")

    keys = ["setting", "method", "seed"]
    vi = csv(FORMAL / "vi_per_seed.csv").set_index(keys).sort_index()
    pairs = csv(FORMAL / "pair_scores.csv").groupby(keys)
    features = csv(FORMAL / "feature_scores.csv")
    active = features[features.true_beta != 0].groupby(keys)
    for detail, name, count in [(pairs, "pairwise_SKL", "valid_pairs"),
                                (active, "marginal_SKL", "valid_marginals"),
                                (active, "marginal_W1", None)]:
        pd.testing.assert_index_equal(detail.size().index, vi.index)
        np.testing.assert_array_equal(detail.size(), np.full(len(vi), 10))
        np.testing.assert_allclose(detail[name].median(), vi[name], atol=1e-12)
        if count:
            np.testing.assert_array_equal(detail[name].count(), vi[count])
    np.testing.assert_array_equal(features.groupby(keys).selected.sum(), vi.support_size)


def check_real():
    directory = RESULTS / "realworld"
    protocol = json.loads((ROOT / "Python/protocol.json").read_text(encoding="utf-8"))
    controls = csv(directory / "negative_control_pips.csv")
    scores = csv(directory / "scores.csv").set_index(["dataset", "method"])
    sources = csv(directory / "sources.csv")
    expected = pd.MultiIndex.from_product([["Boston Housing", "GSE32448"],
                                           ["RAT-Flow", "Traditional MFVB-DSS"]])
    for index in (scores.index, sources.set_index(["dataset", "method"]).index):
        if not index.is_unique or len(index) != 4 or not expected.isin(index).all():
            raise ValueError("Expected two frozen methods for each real dataset")
    for r in sources.itertuples():
        setting = {"Boston Housing": "boston", "GSE32448": "gse32448"}[r.dataset]
        config = protocol["real"][setting]
        if r.seed != config["seed"] or r.draws != 5000:
            raise ValueError(f"Unexpected seed or draw count for {r.dataset}")
        if r.method == "RAT-Flow" and r.rat_epoch != config["rat"]["posterior_selection"]["epoch"]:
            raise ValueError(f"Unexpected RAT-Flow epoch for {r.dataset}")
        case = case_dir(setting, r.seed)
        check_training_rows(case)
        if hashlib.sha256((case / "data.npz").read_bytes()).hexdigest() != r.data_sha256:
            raise ValueError(f"Data mismatch in {case}")
        path = ROOT / r.posterior_draws
        if hashlib.sha256(path.read_bytes()).hexdigest() != r.posterior_sha256:
            raise ValueError(f"Posterior mismatch in {path}")
        with np.load(path, allow_pickle=False) as archive:
            pip = archive["pip"]
            if archive["B"].shape != (r.draws, len(pip)) or archive["A"].shape != archive["B"].shape:
                raise ValueError(f"Invalid draw dimensions in {path}")
        group = controls[(controls.dataset == r.dataset) & (controls.method == r.method)]
        original, n = (13, 12) if setting == "boston" else (40, 30)
        np.testing.assert_array_equal(group.feature_index_1based, np.arange(original + 1, original + n + 1))
        np.testing.assert_allclose(group.PIP, pip[original:], atol=1e-10)
        record = scores.loc[(r.dataset, r.method)]
        if record.negative_controls != n or (group.PIP > .5).sum() != record.false_inclusions:
            raise ValueError(f"Control count mismatch for {r.dataset}, {r.method}")


def check_mh():
    formal = csv(FORMAL / "mh_per_chain.csv")
    timing = csv(FORMAL / "mh_a2_per_seed.csv")
    acceptance = csv(RESULTS / "tables/c4_acceptance.csv").set_index("setting")
    if tuple(acceptance.index) != SETTINGS:
        raise ValueError("Incomplete acceptance table")
    rates = {setting: [] for setting in SETTINGS}
    for row in timing.itertuples():
        if row.runtime_source.startswith("data/"):
            source = ROOT / row.runtime_source
            chains = csv(source.with_name("mh_chain_summary.csv"))
            summary = csv(source).iloc[0]
        else:
            chains = formal[(formal.setting == row.setting) & (formal.seed == row.seed)]
            jobs = csv(FORMAL / "mh_per_seed.csv")
            summary = jobs[(jobs.setting == row.setting) & (jobs.seed == row.seed)].iloc[0]
            np.testing.assert_allclose(summary.R_peak_RSS_MiB, row.R_peak_RSS_MiB)
        np.testing.assert_array_equal(chains.chain, np.arange(1, 9))
        pct = 100 * chains.mean_acceptance
        rates[row.setting].extend(pct)
        np.testing.assert_allclose(pct.mean(), acceptance.at[row.setting, f"seed_{row.seed}"],
                                   atol=.0050001, rtol=0)
        if not (chains.n_iter.eq(50000) & chains.warmup.eq(10000)).all():
            raise ValueError("Unexpected MH chain length")
        np.testing.assert_allclose([chains.runtime_s.sum(), summary.total_runtime_s],
                                   [row.mh_fit_8way_s * 8, row.mh_total_8way_s * 8], atol=1e-7)

    for setting, pct in rates.items():
        if len(pct) != 8 * len(SEEDS):
            raise ValueError(f"Missing chain rates for {setting}")
        np.testing.assert_allclose([min(pct), max(pct)],
                                   acceptance.loc[setting, ["chain_min_pct", "chain_max_pct"]],
                                   atol=.0050001, rtol=0)

    # Read the archived seed-400 summaries. No chains or diagnostics are regenerated.
    final = csv(RESULTS / "tables/c5_convergence.csv").set_index("setting")
    if tuple(final.index) != SETTINGS:
        raise ValueError("Incomplete convergence table")
    for setting, record in final.iterrows():
        expected = {"logistic_raw_scale": 150000, "p_gt_n": 350000}.get(setting, 50000)
        if not (record.seed == 400 and record.chains == 8 and record.iterations_per_chain == expected
                and record.warmup_per_chain == 10000 and record.retained_per_chain == expected - 10000
                and record.converged and record.max_rhat <= 1.01
                and record.min_bulk_ess >= 400 and record.min_tail_ess >= 400):
            raise ValueError(f"Unexpected convergence summary for {setting}")


def main():
    rows = frozen_rows()
    tables = build_tables(rows)
    check_simulations(rows)
    check_real()
    check_mh()
    for name, frame in tables.items():
        saved = csv(RESULTS / "tables" / (name + ".csv"))
        expected = frame.reset_index(drop=True).astype({"setting": str})
        if name in ("table1", "table2"):
            # Main-text bounds are a transcription. The paired bootstrap checks
            # apply to the full Supplemental Material tables below.
            columns = [k for k in expected if "_ci_" not in k]
            for field in columns[3:]:
                low = saved[field + "_paper_ci_low"]
                high = saved[field + "_paper_ci_high"]
                if not np.isfinite([low, high]).all() or not (low <= high).all():
                    raise ValueError(f"Invalid printed interval in {name}, {field}")
            saved, expected = saved[columns], expected[columns]
        pd.testing.assert_frame_equal(saved, expected, check_dtype=False, check_categorical=False,
                                      check_exact=False, rtol=1e-11, atol=1e-12)
    print("Verified 360 simulation fits, four frozen real-data fits, 90 MH timings, 720 chain rates, nine diagnostic summaries and five VI tables.")


if __name__ == "__main__":
    main()
