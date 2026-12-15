# Role-Aware Threshold Flow

## Overview

RAT-Flow approximates the joint posterior of regression coefficients for Bayesian variable selection. The package supports Gaussian, Poisson and binary logistic regression. It provides coefficient draws with exact zeros, posterior inclusion probabilities (PIPs) and held-out prediction metrics.

The latent variable representation of a discrete spike-and-slab prior (LVR-DSS) assigns each predictor a magnitude $U_j$ and an activation variable $V_j$. A shared threshold $\tau$ determines which predictors enter the model. For the unit-scale slab used here,

$$
\beta_j = U_j\,\mathbf{1}(V_j>\tau).
$$

Each RAT-Flow cycle updates $U$, then $V$, then $\tau$. Training replaces the indicator with a smooth sigmoid. Posterior sampling restores the exact indicator. See the [model](Python/model.py) and [illustration](figures/intro_joint.pdf).

## Installation

Use Python 3.11 and R 4.x with `Rscript` on your PATH. Base R suffices for the Metropolis–Hastings (MH) example. The Python fits run on CPU. Run the commands below from the repository root.

```sh
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then install the [Python dependencies](Python/requirements.txt) and Matplotlib for the example plots.

```sh
python -m pip install -r Python/requirements.txt
python -m pip install "matplotlib>=3.6"
Rscript --version
```

The requirements file pins NumPy, pandas, SciPy, scikit-learn, threadpoolctl and PyTorch. On Windows it also installs psutil for memory measurements. Optional convergence diagnostics require the R package `posterior` and a C++ toolchain, as described below.

## Quick Start

Compare RAT-Flow with a new component-wise MH run on the Gaussian baseline at seed 400. Both methods use the same training rows, Gaussian likelihood with known variance 1, and independent standard normal priors on $U$, $V$ and $\tau$. The model has no intercept. The R sampler targets the exact indicator model. RAT-Flow uses a surrogate during optimization.

**Scope.** This example uses the public R sampler as the reference for a new comparison. The paper used a separate matched sample for posterior scoring. Those draws are unavailable here, so the example does not reproduce the historical distances exactly.

### Step 1. Prepare the dataset

Use the [included Gaussian simulation](data/simulation/baseline/seed_400/). It has 160 observations, 100 predictors and 10 active coefficients. The split contains 96 training, 32 validation and 32 test observations. Python reads `data.npz`, including the row indices. R reads `metadata.csv` and `train.csv`, with the response `y` followed by `x1` through `x100`.

Check that the training values and their order agree before sampling.

```sh
python -c "from Python.score import case_dir, check_training_rows; check_training_rows(case_dir('baseline', 400))"
```

The check returns silently on success. To generate a separate copy of this simulation, use the optional [generator](Python/simulate.py) with a new output directory.

```sh
python -m Python.simulate --setting baseline --seed 400 --out work/designs/baseline/seed_400
```

The generator writes the same three file types. Steps 2–4 use the **included** files under `data/simulation/`. The runners select inputs by setting and seed. They do not automatically load `work/designs/` or accept an arbitrary data path.

### Step 2. Generate an MCMC reference using R

```sh
Rscript R/run_mh.R baseline 400
```

[The R sampler](R/run_mh.R) initializes eight independent chains from the prior and runs them sequentially. Each chain takes 50,000 sweeps over all 201 latent coordinates. Proposal scales adapt during the first 10,000 sweeps and remain fixed thereafter. This is a full sampling job and can take considerably longer than the variational fit.

The sampler writes to `data/reference/baseline/seed_400/`. It refuses to overwrite an existing export. If you already have a complete export for this input, proceed to Step 3.

| File | Contents |
|---|---|
| `all_beta_draws.csv.gz` | All 320,000 post-warm-up states, with `chain`, `iteration` and coefficients `b0` through `b99` |
| `mcmc_beta_draws.csv.gz` | 5,000 rows for scoring, with `draw_id` and the same coefficient columns. Every 64th retained sweep gives 625 draws per chain. |
| `reference.csv` | Input and draw checksums, family, dimensions and chain settings |
| `mh_chain_summary.csv`, `mh_runtime_summary.csv` | Per-chain acceptance, proposal scales and runtime summaries |

The 5,000-row export serves only the comparison. The separate convergence analysis uses every post-warm-up state. A fixed run length alone does not establish convergence.

### Step 3. Fit RAT-Flow

```sh
python -m Python.fit --setting baseline --seed 400 --method rat
```

[The fitting script](Python/fit.py) fits or reuses same-seed MFVB-DSS for initialization. It uses the fitted inclusion probabilities and conditional slab moments to initialize the flow. Fitting does not read MH draws.

The baseline uses four cycles, each with three affine updates. The conditioners are two-layer MLPs with 64 hidden units per layer. The fixed training temperature is $\delta=0.075$. The likelihood uses $U_j\,\mathrm{sigmoid}((V_j-\tau)/\delta)$ during training. Adam starts at a learning rate of `5e-6` and uses 64 Monte Carlo samples per update. The runner completes 800 epochs, restores the specified epoch-25 checkpoint and generates 5,000 posterior draws in the same command.

Open `work/runs/baseline/seed_400/rat/` to find the fitted parameters (`selected.pt`), checkpoint history (`checkpoints.csv`), configuration and timings (`fit.json`), and `posterior.npz`. The latter contains three arrays.

| Array | Shape | Meaning |
|---|---|---|
| `B` | 5,000 × 100 | Coefficient draws with exact zeros |
| `A` | 5,000 × 100 | Inclusion indicators for the same draws |
| `pip` | 100 | Column means of `A` |

### Step 4. Compare RAT-Flow with MCMC

```sh
python -m Python.score --setting baseline --seed 400 --method rat
```

[The scorer](Python/score.py) checks the training data and MH export, then compares 5,000 draws per method. It writes two files beside `posterior.npz`.

- `score.csv` reports median marginal symmetric KL divergence (SKL) and Wasserstein-1 distance over the ten active coefficients, median pairwise SKL over ten prespecified active pairs, and sliced Wasserstein-2 distance on the full active vector. It also records selection metrics and test MSE.
- `pairs.csv` gives one-based indices `j` and `k` and the individual pairwise SKLs. The reported medians use valid estimates. Check `valid_marginals` and `valid_pairs` in `score.csv`.

For a visual comparison, run this Python block in a notebook or Python session started at the repository root after scoring. It uses the first prespecified pair and keeps the zero draws. The last panel compares PIPs for all 100 predictors.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Python.score import load_reference

folder = Path("work/runs/baseline/seed_400/rat")
mh = load_reference("baseline", 400)
with np.load(folder / "posterior.npz", allow_pickle=False) as data:
    rat, pip_rat = data["B"], data["pip"]
    np.testing.assert_allclose(pip_rat, data["A"].mean(axis=0))
assert mh.shape == rat.shape == (5000, 100)
pip_mh = (mh != 0).mean(axis=0)

pairs = pd.read_csv(folder / "pairs.csv")
j, k = pairs.loc[0, ["j", "k"]].to_numpy(dtype=int) - 1
print(pd.read_csv(folder / "score.csv").T)
print(pairs.head(1))
print(pd.DataFrame({"predictor": np.arange(1, 101), "MH": pip_mh,
                    "RAT-Flow": pip_rat}).nlargest(10, "RAT-Flow"))

fig, ax = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
bins = np.histogram_bin_edges(np.r_[mh[:, j], rat[:, j]], bins=40)
for label, draws in [("MH", mh), ("RAT-Flow", rat)]:
    ax[0].hist(draws[:, j], bins=bins, histtype="step", label=label)
    ax[1].scatter(draws[:, j], draws[:, k], s=3, alpha=0.12)
ax[0].set(xlabel=f"Coefficient {j+1}", ylabel="Draws", title="Marginal")
ax[0].legend()
ax[1].set(xlabel=f"Coefficient {j+1}", ylabel=f"Coefficient {k+1}", title="Joint")
ax[2].plot([0, 1], [0, 1], color="0.6", linestyle="--")
ax[2].scatter(pip_mh, pip_rat, s=12)
ax[2].set(xlabel="MH PIP", ylabel="RAT-Flow PIP", title="Inclusion")
fig.savefig(folder / "comparison.pdf")
plt.show()
```

The plot is saved as `comparison.pdf` in the RAT-Flow run directory. The marginal histogram uses common bins. The joint plot uses the same two columns for both samples. Points near the diagonal in the PIP panel indicate similar inclusion probabilities.

## Configuration and Additional Examples

### Changing a fit

[Python/protocol.json](Python/protocol.json) controls fitting. Use a separate working copy for changes. For example, to try six cycles in a fresh copy, change `settings.baseline.rat.K` from `4` to `6` and repeat Step 3. The runner checks the protocol hash before reusing fitted models. There are no command-line overrides for individual hyperparameters.

| JSON path | What to change |
|---|---|
| `settings.baseline.rat.K` | Number of RAT-Flow cycles. Use an integer of at least 2. |
| `training.architecture` | Set `conditioner_type` to `mlp` or `resnet`. Set `hidden_units` and `num_hidden_layers` for width and depth. These settings apply to all flows. |
| `settings.baseline.rat.temperature` | Positive, fixed training temperature. The argument `tau` in the Python model denotes this temperature. The latent threshold is `t`. |
| `settings.baseline.rat` | Set `learning_rate`, `lr_stage_decay`, `lr_floor_fraction` and `elbo_samples`. The baseline uses a stagewise learning rate. Synthetic logistic uses a constant rate. |
| `settings.baseline.rat.stage_lengths` | Keep the sum equal to `full_budget` and choose a `posterior_selection.epoch` that is evaluated during training. |
| `training` | Adam `betas`, `epsilon` and gradient clipping via `grad_clip` |

The model uses `(s, u, t)` for the paper's $(U,V,\tau)$. Keep the 5,000-draw count for the supplied MH comparison. The flow controls use the recorded checkpoint epoch for each seed.

### Other models and datasets

Use seeds 400–409 for `baseline`, `rho025`, `rho050`, `rho075`, `weak_signal`, `low_snr`, `p_gt_n`, `poisson` and `logistic_raw_scale`. For Boston Housing and GSE32448, use `boston` and `gse32448` with seed 400. The real-data settings support RAT-Flow and MFVB-DSS.

```sh
python -m Python.fit --setting poisson --seed 400 --method rat
python -m Python.fit --setting logistic_raw_scale --seed 400 --method rat
python -m Python.fit --setting baseline --seed 400 --method mfvb
python -m Python.fit --setting baseline --seed 400 --method affine
python -m Python.fit --setting baseline --seed 400 --method semantic_affine_control
```

The last two commands fit Generic affine and Thinner partition. Omit `--method` to fit all applicable methods. For new comparisons use the same setting and seed in Steps 2–4 and the same method in Steps 3–4. Synthetic logistic uses predictive negative log likelihood. The Poisson case uses count likelihood. For the two real datasets the selection error counts only injected negative controls.

### Separate MH convergence diagnostics

Install the R package with `Rscript -e "install.packages('posterior', repos='https://cloud.r-project.org')"`. You also need `R`, `Rscript` and a C++ toolchain for `R CMD SHLIB`.

```sh
python -m Python.mh_diagnostics run baseline
```

This command starts or resumes a separate eight-chain run for seed 400 under `work/mh_diagnostics/`. Checks use all states after sweep 10,000 at intervals of 50,000 sweeps. The driver checks for maximum rank-normalized split R-hat ≤ 1.01 and minimum bulk and tail ESS ≥ 400 across estimable quantities. The default limit is 350,000 sweeps per chain. If needed, increase `--max-sweeps` in multiples of 50,000 to continue the same chains. High-dimensional runs can require over 22 GB for saved states alone.

After successful runs for `baseline`, `logistic_raw_scale` and `p_gt_n`, `python -m Python.mh_diagnostics plot` plots the retained trajectories with warm-up indicated separately.

## Repository Structure

| Path | Purpose |
|---|---|
| [R/run_mh.R](R/run_mh.R) | Component-wise MH and posterior export |
| [Python/model.py](Python/model.py), [training.py](Python/training.py), [mfvb.py](Python/mfvb.py) | LVR-DSS, coupling layers, training and mean-field inference |
| [Python/simulate.py](Python/simulate.py), [fit.py](Python/fit.py), [score.py](Python/score.py) | Simulation, fitting and posterior comparison |
| [Python/mh_diagnostics.py](Python/mh_diagnostics.py), [R/](R/) | Diagnostic runs, convergence checks and traces |
| [data/](data/) | Prepared designs, train/validation/test splits and archived benchmark records |
| [results/](results/) | Reported scores and summaries |
| [test/introduction.ipynb](test/introduction.ipynb) | Read-only walkthrough of the archived results with JupyterLab |
| `work/` | Local outputs from fitting, scoring and diagnostic runs |

## Paper and Supplemental Material

Haoyu Ji and Steffen Ventz. *Role-Aware Threshold Flow: Flow-Based Variational Inference for Bayesian Variable Selection*. AAAI-27.

[Download the Supplemental Material (PDF)](https://raw.githubusercontent.com/Haoyu-Alan-Ji/Role-Aware-Threshold-Flow/main/Supplemental_Material.pdf) · [View PDF](Supplemental_Material.pdf) · [LaTeX source](Supplemental_Material.tex)

- **A. Additional Method Details** gives the prior examples and negative ELBO derivation.
- **B. Experimental Protocol** describes the designs, priors, approximations, optimization, MH runs and computation.
- **C. Additional Experimental Results** gives posterior recovery, cost, selection, MH acceptance rates and convergence diagnostics. The convergence results apply only to seed 400.

To rebuild the supplement, run `pdflatex Supplemental_Material.tex` twice from the root with a full LaTeX installation. The source uses the [trace figure](figures/mh_convergence_representative.pdf) in `figures/`.

### Archived results

| Paper | Files |
|---|---|
| Figure 1 | [LVR-DSS and joint posterior](figures/intro_joint.pdf) |
| Tables 1–3 | [MFVB-DSS comparison](results/tables/table1.csv), [flow controls](results/tables/table2.csv), [real data](results/realworld/scores.csv) and [control PIPs](results/realworld/negative_control_pips.csv) |
| Tables C.1–C.3 | [Posterior distances](results/tables/a1_posterior.csv), [cost](results/tables/a2_cost.csv) and [selection](results/tables/a3_selection.csv) |
| Tables C.4–C.5 | [MH acceptance](results/tables/c4_acceptance.csv) and [convergence](results/tables/c5_convergence.csv) |
| Conditioner sensitivity | [Separate comparison](results/conditioner_sensitivity.csv) |

[Source notes](PACKAGE_MANIFEST.md) explain the archived intervals and aggregation. Run `python -m Python.check` to check the saved inputs and summaries offline. `python -m Python.tables` writes comparisons from the stored scores under `work/checked_tables/` using the supplemental bootstrap. Neither command fits a model or launches a sampler.

## Citation

```bibtex
@inproceedings{ji2027ratflow,
  author    = {Ji, Haoyu and Ventz, Steffen},
  title     = {{Role-Aware Threshold Flow}: Flow-Based Variational Inference for {Bayesian} Variable Selection},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
