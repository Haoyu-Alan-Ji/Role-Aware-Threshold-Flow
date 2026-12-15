# Role-Aware Threshold Flow

**Role-Aware Threshold Flow: Flow-Based Variational Inference for Bayesian Variable Selection** · AAAI-27

[Download the Supplemental Material (PDF)](https://raw.githubusercontent.com/Haoyu-Alan-Ji/Role-Aware-Threshold-Flow/main/Supplemental_Material.pdf) · [View PDF](Supplemental_Material.pdf) · [Introduction notebook](test/introduction.ipynb) · [Result sources](PACKAGE_MANIFEST.md)

The [Supplemental Material](Supplemental_Material.pdf) contains A. Additional Method Details, B. Experimental Protocol and C. Additional Experimental Results.

## Read the reported results

| Paper | Data |
|---|---|
| Figure 1 | [LVR-DSS, coupling updates and joint posterior](figures/intro_joint.pdf) |
| Table 1 | [RAT-Flow and MFVB-DSS](results/tables/table1.csv) |
| Table 2 | [RAT-Flow, Generic affine and Thinner partition](results/tables/table2.csv) |
| Table 3 | [Boston Housing and GSE32448](results/realworld/scores.csv) and [negative-control PIPs](results/realworld/negative_control_pips.csv) |
| Tables C.1–C.3 | [Posterior distances](results/tables/a1_posterior.csv), [computation](results/tables/a2_cost.csv) and [variable selection](results/tables/a3_selection.csv) |
| Tables C.4–C.5 and Figure C.1 | [MH acceptance (%)](results/tables/c4_acceptance.csv), [seed-400 convergence](results/tables/c5_convergence.csv) and [traces](figures/mh_convergence_representative.pdf) |
| Conditioner sensitivity | [Separate conditioner comparison](results/conditioner_sensitivity.csv) |

For each simulation setting and seed, the four methods were scored against one matched MCMC sample. The archived tables and per-seed scores are included. The original scoring draws are unavailable in this release. **The component-wise MH benchmark measures computation and mixing separately.** Using its draws for a new comparison changes the scoring distribution (Supplemental Material, Section B.3).

From the repository root with Python 3.11, check the saved data, checkpoints, posterior summaries, control counts and MH records offline.

```sh
python -m pip install numpy==1.26.4 pandas==3.0.2 scipy==1.17.0 scikit-learn==1.8.0 threadpoolctl==3.6.0
python -m Python.check
```

The main tables preserve the printed intervals in columns ending in `_paper_ci_low` and `_paper_ci_high`. The point estimates agree with the supplement, but some interval endpoints differ. [Source notes](PACKAGE_MANIFEST.md) describe the distinction.

To export five simulation comparisons from archived scores using the supplemental bootstrap for all intervals, run `python -m Python.tables`. It writes to `work/checked_tables/`. Both commands work without fitting or sampling. The notebook requires JupyterLab in the same environment.

## Fit the models

[Python/model.py](Python/model.py) uses LVR-DSS coordinates `(s, u, t)` for the paper's magnitude $U$, activation coordinate $V$ and shared threshold $\tau$. Each RAT-Flow cycle updates $U\to V\to\tau$. Training uses $U_j\,\mathrm{sigmoid}((V_j-\tau)/\delta)$ at a fixed temperature $\delta$. Sampling uses $U_j\,\mathbf{1}(V_j>\tau)$ with exact zeros. The code argument `tau` denotes the training temperature.

[Generic affine](Python/model.py) alternates coordinate parity. Thinner partition updates the two contiguous halves of each local block and then the global threshold. [MFVB-DSS](Python/mfvb.py) uses Bernoulli indicators and Gaussian slabs. [The protocol](Python/protocol.json) fixes the architecture, initialization, training schedule and reported epochs.

```sh
python -m pip install -r Python/requirements.txt
python -m Python.fit --setting baseline --seed 400
```

This fits the applicable methods using the prepared inputs, without R or MCMC. To request a single method, add `--method rat`, `mfvb`, `affine` or `semantic_affine_control`. The last two denote Generic affine and Thinner partition. The runner fits or reuses the same-seed MFVB-DSS initializer where required. It saves checkpoints, 5,000 posterior draws per fit and timings under `work/runs/<setting>/seed_<seed>/`.

The nine simulation settings each use seeds 400–409.

```text
baseline  rho025  rho050  rho075  poisson  logistic_raw_scale
weak_signal  low_snr  p_gt_n
```

The [frozen designs](data/simulation/) are the inputs for fitting and MH. To inspect the generator separately, run `python -m Python.simulate --setting baseline --seed 400 --out work/designs/baseline/seed_400` with a new output directory. Linear algebra libraries can affect last-digit rounding.

For `boston` and `gse32448` use seed 400 and the two methods RAT-Flow and MFVB-DSS. [Prepared data and four VI posteriors](data/real/) are included. Optional extraction checks use `Rscript R/prepare_real.R boston` (MASS) or `Rscript R/prepare_real.R gse32448` (GEOquery, Biobase and network access).

## Component-wise MH

**Timing and acceptance.** Base R runs eight sequential chains of 50,000 sweeps, including 10,000 warm-up sweeps each. The example is a full run.

```sh
Rscript R/run_mh.R baseline 400
```

[R/run_mh.R](R/run_mh.R) writes a chain summary, timings and retained draws under `data/reference/baseline/seed_400/`. For an independent comparison after fitting, run `python -m Python.score --setting baseline --seed 400`. This uses the exported 5,000 rows (625 per chain, stride 64). After scoring every simulation fit, `python -m Python.tables --replay` summarizes these independent comparisons under `work/replay_tables/`.

**Convergence.** The separate [seed-400 diagnostic](Python/mh_diagnostics.py) requires R and Rscript on PATH, a C++ toolchain for `R CMD SHLIB`, the R package `posterior`, NumPy and pandas. It uses all post-warm-up sweeps. Run only if new diagnostic chains are needed.

```sh
python -m Python.mh_diagnostics run baseline
```

Replace `baseline` with another simulation setting as needed. Every 50,000 sweeps the driver checks maximum rank-normalized split R-hat ≤ 1.01 and minimum bulk and tail ESS ≥ 400. The default limit is 350,000 sweeps per chain. Rerun the same command to resume saved blocks under `work/mh_diagnostics/`. Allow roughly 23 GB for the high-dimensional latent states alone. With accepted runs for `baseline`, `logistic_raw_scale` and `p_gt_n`, install Matplotlib and use `python -m Python.mh_diagnostics plot` to plot those new chains.
