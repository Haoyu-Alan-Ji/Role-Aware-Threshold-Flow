# Reading the camera-ready results

The unit of comparison is a setting and seed. [The analysis](Python/tables.py) joins nine simulation settings, seeds 400–409 and four methods by their recorded identifiers. Each fit uses 5,000 draws.

## Simulation tables

- The [270 flow fits](results/unified_formal/vi_per_seed.csv) have [pair scores](results/unified_formal/pair_scores.csv) and [feature scores](results/unified_formal/feature_scores.csv). The [protocol](Python/protocol.json) specifies a fixed readout epoch for RAT-Flow. For Generic affine and Thinner partition, replay uses the recorded epoch for each seed. Training still runs for the full budget.
- The [80 MFVB-DSS rows](results/final_10seed/per_seed_scores.csv) and [ten high-dimensional rows](results/high_dimensional/mfvb_100C.csv) join to [marginal Wasserstein distances](results/unified_formal/mfvb_marginal_w1_per_seed.csv) by setting, seed and hashes of the input, posterior and matched sample.
- Within each seed the posterior metrics use median SKL over the ten prespecified active pairs, median marginal SKL and W₁ over the ten active variables, and SW₂ on the active vector. For high-dimensional Generic affine at seed 403, the density estimates for feature 131 and pair (332, 131) were singular. Each SKL median there uses nine valid entries.
- Across seeds, posterior and selection metrics are means. Runtime and process peak RSS are medians. Total time adds fitting and generation within seed, excluding the shared MFVB-DSS donor fit. Tables C.1–C.3 use paired percentile intervals from 5,000 seed resamples with seed 2027. For print, multiply raw SKLs by 10 and raw AUROC and SW₂ by 100. The column `marginal_W1_x100` is already scaled.
- Synthetic logistic uses the expected false discovery proportion rule at 0.20 with ties kept together. Other settings use PIP > 0.5. The [conditioner comparison](results/conditioner_sensitivity.csv) is an earlier, separate 100-replicate study. Its active SKL, inactive JS and timing columns retain the original units.
- The non-Gaussian example in [Figure 1](figures/intro_joint.pdf) is the Poisson case at seed 401, coordinates 34 and 62 (one-based). It was selected from the prespecified pairs for joint agreement. Its pairwise SKL is 0.035780821.

### Intervals in Tables 1 and 2

The two main CSVs preserve the manuscript’s printed limits in the same units as each unscaled estimate. For example, 99.9% is stored as 0.999. Point estimates agree with the full supplemental tables at print precision. Twelve intervals in Table 1 and 23 in Table 2 differ from the corresponding supplemental intervals in at least one printed endpoint. For Gaussian RAT-Flow total time, both estimates are 19.8 s, with [17.2, 25.7] in the main text and [17.2, 26.9] in Table C.2. The offline check verifies the shared point estimates and the full supplemental intervals. The table export applies the supplemental bootstrap consistently, including to the two main subsets.

## Real data

[The source list](results/realworld/sources.csv) identifies the four saved VI posteriors. Boston uses 13 original predictors and 12 controls. Its frozen standardization used 304 permuted rows including the first validation row, while fitting used 303 rows. GSE32448 uses a patient-level split, 40 original genes and 30 controls. GSE transfers only same-seed MFVB-DSS gate probabilities to RAT-Flow. [False inclusions](results/realworld/negative_control_pips.csv) count injected controls with PIP above 0.5. The original features have unknown support.

## MH measurements

[Per-seed timings](results/unified_formal/mh_a2_per_seed.csv) use the [original Gaussian runs](data/reference/benchmarks/) for baseline, weak signal, low SNR and high dimension. The three AR(1) settings, Poisson and synthetic logistic use the [formal runs](results/unified_formal/mh_per_seed.csv) and their [chain records](results/unified_formal/mh_per_chain.csv). Each R process ran eight chains sequentially. The eight-way time is the sum of chain times plus R overhead, divided by eight. Peak memory refers to the sequential R process. The CSV names prefixed a1, a2 and a3 correspond to Supplemental Tables C.1, C.2 and C.3.

[Table C.4](results/tables/c4_acceptance.csv) gives percentages over all proposals including warm-up, averaged across eight chains per seed. The range covers all 80 individual chains per setting. [Table C.5](results/tables/c5_convergence.csv) uses separate runs at seed 400. Seven settings ended at 50,000 sweeps per chain, synthetic logistic at 150,000 and high dimension at 350,000. These extensions do not enter the timing table.

The matched scoring sample differs from the MH benchmark in the conditional distribution of nonzero coefficients. See Section B.3 of the [Supplemental Material](Supplemental_Material.pdf). The [independent comparison](Python/score.py) uses new benchmark draws and writes only to the run directory.
