"""Seed-400 convergence experiment for the component-wise MH benchmark.

The fixed-length acceptance and timing runs use R/run_mh.R separately.
Each diagnostic run keeps every latent state, including the warm-up period.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "R"
WORK = ROOT / "work/mh_diagnostics"
SETTINGS = ("baseline", "rho025", "rho050", "rho075", "poisson", "logistic_raw_scale",
            "weak_signal", "low_snr", "p_gt_n")
CHAINS, BLOCK, ROUND, WARMUP = 8, 5_000, 50_000, 10_000


def directory(setting):
    return WORK / setting / "seed_400"


def inputs(setting):
    path = ROOT / "data/simulation" / setting / "seed_400/data.npz"
    with np.load(path, allow_pickle=False) as data:
        tr = data["train"]
        x = np.asarray(data["X"][tr], dtype="<f8", order="F")
        y = np.asarray(data["y"][tr], dtype="<f8")
        family = {"gaussian": 0, "logistic": 1, "poisson": 2}[str(data["family"].item())]
        sigma2 = float(data["sigma2"].item()) if family == 0 else 1.
        truth = data["beta_true"]
    if x.shape != (len(y), len(truth)) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Invalid training rows in {path}")
    return x.tobytes(order="F") + y.tobytes(), (len(y), x.shape[1], family, sigma2), truth


def build(folder):
    driver = R / "mh_kernel.cpp"
    shutil.copy2(driver, folder / driver.name)
    lib = folder / ("mh_kernel.dll" if os.name == "nt" else "mh_kernel.so")
    subprocess.run(["R", "CMD", "SHLIB", "-o", lib.name, driver.name], cwd=folder,
                   env=dict(os.environ, PKG_CXXFLAGS="-ffp-contract=off"), check=True)
    return lib


def segment(out, design, lib, start, workers):
    """Restart each R stream at its saved RNG state and proposal scales."""
    dest = out / "chunks" / f"{start + BLOCK:010d}"
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "segment"
        stage.mkdir()

        def one(c):
            name = f"chain_{c}"
            old = dest.parent / f"{start:010d}" / (name + ".rds")
            raw = stage / (name + ".bin")
            checkpoint = stage / (name + ".rds")
            cmd = ["Rscript", "--vanilla", R / "mh_chain.R", lib, out / "train.bin",
                   *design, 400 + 100_000*c, start, BLOCK, old, raw, checkpoint,
                   stage / (name + ".csv")]
            subprocess.run(list(map(str, cmd)), check=True)
            if raw.stat().st_size != BLOCK * (2 * design[1] + 1) * 8 or not checkpoint.is_file():
                raise ValueError(f"Incomplete chain {c} at sweep {start + BLOCK}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(one, range(1, CHAINS + 1)))
        stage.rename(dest)


def records(out, p, steps):
    """Map each file as sweep by coordinate, in the order U, V, tau."""
    def read(end, chain):
        path = out / "chunks" / f"{end:010d}" / f"chain_{chain}.bin"
        if path.stat().st_size != BLOCK * (2*p + 1) * 8:
            raise ValueError(f"Unexpected segment length in {path}")
        return np.memmap(path, dtype="<f8", mode="r", shape=(BLOCK, 2*p + 1))

    return [[read(end, c) for end in range(BLOCK, steps + 1, BLOCK)]
            for c in range(1, CHAINS + 1)]


def coordinates(chains, p):
    """After warm-up, send each unthinned series in chain-major order."""
    def block(cols):
        return np.stack([np.concatenate([a[:, cols] for a in chain[WARMUP // BLOCK:]])
                         for chain in chains])

    tau = block(-1)
    size = np.zeros(tau.shape, dtype=np.int32)
    width = max(1, min(8, 32_000_000 // tau.nbytes))
    for start in range(0, p, width):
        end = min(start + width, p)
        u = block(slice(start, end))
        v = block(slice(start+p, end+p))
        active = v > tau[:, :, None]
        size += active.sum(axis=2, dtype=np.int32)
        for j in range(end - start):
            beta = np.where(active[:, :, j], u[:, :, j], 0.)
            for name, draws in [("beta", beta), ("U", u[:, :, j]), ("V", v[:, :, j])]:
                yield f"{name}_{start+j+1}", draws
    yield "tau", tau
    yield "model_size", size


def assess(out, setting, p, steps):
    path = out / "rounds" / f"{steps:010d}"
    path.mkdir(parents=True, exist_ok=True)
    chains = records(out, p, steps)
    tmp = path / "statistics.csv"
    cmd = ["Rscript", "--vanilla", R / "mh_posterior.R", str(steps-WARMUP),
           str(CHAINS), str(3*p+2), tmp]
    names = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        with proc.stdin as stream:
            for name, samples in coordinates(chains, p):
                names.append(name)
                stream.write(np.ascontiguousarray(samples, dtype="<f8").tobytes())
        if proc.wait():
            raise RuntimeError("R posterior diagnostics failed")
    frame = pd.read_csv(tmp)
    frame.insert(0, "coordinate", names)
    tmp.unlink()
    # Only a pooled-constant decoded coefficient or model size is unestimable.
    # Its continuous latent coordinates are still individually checked.
    decoded = frame.coordinate.str.startswith("beta_") | (frame.coordinate == "model_size")
    frame["excluded"] = decoded & frame.constant_pooled
    eligible = frame[~frame.excluded]
    stats = eligible[["rhat", "bulk_ess", "tail_ess"]]
    ok = (np.isfinite(stats).all(axis=1) & (stats.rhat <= 1.01)
          & (stats.bulk_ess >= 400) & (stats.tail_ess >= 400))
    frame.to_csv(path / "coordinates.csv", index=False)
    eligible[~ok].to_csv(path / "extension_coordinates.csv", index=False)
    summary = dict(setting=setting, seed=400, chains=CHAINS, iterations_per_chain=steps,
                   warmup_per_chain=WARMUP, retained_per_chain=steps-WARMUP,
                   max_rhat=stats.rhat.max(), min_bulk_ess=stats.bulk_ess.min(),
                   min_tail_ess=stats.tail_ess.min(), converged=bool(ok.all()))
    pd.DataFrame([summary]).to_csv(path / "summary.csv", index=False)
    print(setting, steps, "sweeps per chain,", int((~ok).sum()), "failed coordinates", flush=True)
    return summary


def run(setting, workers, limit):
    out = directory(setting)
    training, design, _ = inputs(setting)
    chunks = out / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    # Reject accidental continuations with changed training rows or sampler code.
    sources = [R / "mh_kernel.cpp", R / "mh_chain.R", R / "mh_posterior.R", Path(__file__)]
    sig = hashlib.sha256(training + repr(design).encode() +
                         b"".join(f.read_bytes() for f in sources)).hexdigest()
    marker, dataset = out / "source.sha256", out / "train.bin"
    if marker.exists():
        if marker.read_text() != sig or dataset.read_bytes() != training:
            raise ValueError("Input or code changed. Use a fresh working directory.")
    elif any(chunks.iterdir()):
        raise ValueError("Missing input fingerprint for archived MH segments.")
    else:
        dataset.write_bytes(training)
        marker.write_text(sig)

    final = out / "summary.csv"
    if final.exists():
        print(f"Already converged: {final}")
        return
    completed = sorted(int(d.name) for d in chunks.iterdir() if d.name.isdigit())
    steps = len(completed)*BLOCK
    if completed != list(range(BLOCK, steps+1, BLOCK)):
        raise ValueError("Missing or out-of-order MH segments")
    subprocess.run(["Rscript", "--vanilla", "-e",
                    "stopifnot(requireNamespace('posterior', quietly=TRUE))"], check=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        lib = build(Path(tmp))
        while steps <= limit:
            if steps and steps % ROUND == 0:
                summary = assess(out, setting, design[1], steps)
                if summary["converged"]:
                    pd.DataFrame([summary]).to_csv(out / "accepted.tmp", index=False)
                    (out / "accepted.tmp").replace(final)
                    return
            if steps == limit:
                break
            segment(out, design, lib, steps, workers)
            steps += BLOCK
    raise SystemExit(f"No accepted round at this limit. Resume with --max-sweeps {steps+ROUND}.")


def trace_values(chain, indices, p):
    """Include warm-up for display. The two beta indices use the known simulation truth."""
    blocks = []
    for x in chain:
        tau = x[:, -1]
        active = x[:, p:2*p] > tau[:, None]
        blocks.append(np.column_stack([x[:, indices]*active[:, indices], tau, active.sum(axis=1)]))
    return np.concatenate(blocks)


def display_indices(values):
    """Limit vector file size by keeping ordered endpoints and extrema in each display bin."""
    width = max(1, len(values) // 4000)
    stop = len(values) // width * width
    groups = values[:stop].reshape(-1, width)
    start = np.arange(0, stop, width)
    return np.unique(np.concatenate([start, start+groups.argmin(axis=1),
                                     start+groups.argmax(axis=1), start+width-1,
                                     np.arange(stop, len(values))]))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({"pdf.fonttype": 42, "path.simplify": False, "font.size": 8})
    fig, axes = plt.subplots(4, 3, figsize=(7.2, 5.3), sharex="col", layout="constrained")
    for col, (setting, title) in enumerate([("baseline", "Gaussian baseline"),
                                            ("logistic_raw_scale", "Synthetic logistic"),
                                            ("p_gt_n", r"High-dimensional $p>n$")]):
        out = directory(setting)
        result = pd.read_csv(out / "summary.csv").iloc[0]
        if result.setting != setting or result.seed != 400 or result.converged != True:
            raise ValueError(f"No accepted seed-400 round for {setting}")
        steps = int(result.iterations_per_chain)
        training, (_, p, _, _), truth = inputs(setting)
        if training != (out / "train.bin").read_bytes():
            raise ValueError(f"Training rows changed for {setting}")
        indices = [int(np.argmax(np.abs(truth))), int(np.flatnonzero(truth == 0)[0])]
        axes[0, col].set_title(title, fontsize=9)
        labels = [rf"Active $\beta_{{{indices[0]+1}}}$", rf"Inactive $\beta_{{{indices[1]+1}}}$",
                  r"Threshold $\tau$", "Model size"]
        for row, ax in enumerate(axes[:, col]):
            ax.axvspan(1, WARMUP, color="0.87")
            ax.set_ylabel(labels[row])
            ax.set_xlim(1, steps)
            ax.tick_params(labelsize=7)
        for chain in records(out, p, steps):
            traces = trace_values(chain, indices, p)
            for row, ax in enumerate(axes[:, col]):
                values = traces[:, row]
                show = display_indices(values)
                ax.plot(show+1, values[show], lw=.25, alpha=.5)
    fig.supxlabel("Sweep (shaded interval: warm-up)", fontsize=9)
    fig.savefig(WORK / "mh_convergence_representative.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    job = commands.add_parser("run", help="Generate or continue diagnostic chains for seed 400.")
    job.add_argument("setting", choices=SETTINGS)
    job.add_argument("--workers", type=int, choices=range(1, CHAINS+1), default=1,
                     help="Number of concurrent chains; always runs all eight.")
    job.add_argument("--max-sweeps", type=int, default=350_000,
                     help="Per-chain limit in multiples of 50,000, including warm-up.")
    commands.add_parser("plot", help="Plot three completed diagnostic runs without sampling.")
    args = parser.parse_args()
    if args.action == "plot":
        plot()
    else:
        if args.max_sweeps < ROUND or args.max_sweeps % ROUND:
            parser.error("--max-sweeps must be a positive multiple of 50000")
        run(args.setting, args.workers, args.max_sweeps)


if __name__ == "__main__":
    main()
