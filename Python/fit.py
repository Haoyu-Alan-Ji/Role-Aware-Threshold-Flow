"""Fit the frozen VI methods to one prepared setting and seed."""
import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from . import mfvb, training


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = Path(__file__).with_name("protocol.json")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def peak_rss_mib():
    if os.name == "nt":
        import psutil
        return psutil.Process().memory_info().peak_wset / 1024**2
    import resource
    scale = 1024**2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


def data_path(setting, seed, group):
    return ROOT / "data" / group / setting / f"seed_{seed}" / "data.npz"


def run_directory(setting, seed):
    return ROOT / "work" / "runs" / setting / f"seed_{seed}"


def validate_saved_fit(folder, identity):
    metadata = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    if any(metadata.get(k) != v for k, v in identity.items()):
        raise ValueError(f"Input, protocol or method mismatch at {folder}")
    if sha256(folder / "posterior.npz") != metadata["posterior_sha256"]:
        raise ValueError(f"Posterior checksum mismatch at {folder}")
    if identity["method"] == "mfvb":
        if sha256(folder / "mfvb.parameters.npz") != metadata["parameters_sha256"]:
            raise ValueError(f"MFVB parameter checksum mismatch at {folder}")


def fit_one(setting, seed, method, group, protocol):
    path = data_path(setting, seed, group)
    directory = run_directory(setting, seed)
    output = directory / method
    identity = dict(setting=setting, seed=seed, method=method, data_sha256=sha256(path),
                    protocol_sha256=sha256(PROTOCOL))
    donor = None
    if method != "mfvb" and setting != "boston":
        validate_saved_fit(directory / "mfvb", {**identity, "method": "mfvb"})
        parameters = directory / "mfvb" / "mfvb.parameters.npz"
        with np.load(parameters, allow_pickle=False) as saved:
            donor = dict(saved)
        identity["donor_parameters_sha256"] = sha256(parameters)

    if output.exists():
        validate_saved_fit(output, identity)
        print(f"Using {output.relative_to(ROOT)}")
        return

    with np.load(path, allow_pickle=False) as source:
        data = {k: source[k] for k in ("X", "y", "train", "val", "family", "sigma2")}

    threads = protocol["training"]["cpu_threads"][group]
    if method == "mfvb":
        counts = protocol["mfvb"]["cpu_threads"]
        threads = counts.get(setting, counts["default"])
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    draws = protocol["evaluation"]["draws"]
    with threadpool_limits(threads):
        start = time.perf_counter()
        if method == "mfvb":
            config = protocol["mfvb"]
            fit = mfvb.fit(data, seed, config)
            selected = fit["selected_epoch"]
            epochs = len(fit["history"])
        else:
            configs = protocol["real"] if group == "real" else protocol["settings"]
            config = configs[setting][method]
            model, selected, history = training.fit_flow(
                data, config, protocol["training"], donor, seed, draws
            )
            epochs = config["full_budget"]
        fit_time = time.perf_counter() - start
        start = time.perf_counter()
        if method == "mfvb":
            beta, active, pip = mfvb.draw(fit, seed, draws, setting)
        else:
            beta, active, pip = training.draw_flow(model, setting, seed, draws)
        draw_time = time.perf_counter() - start
        peak = peak_rss_mib()

    expected = (draws, data["X"].shape[1])
    if beta.shape != expected or active.shape != expected or pip.shape != (expected[1],):
        raise ValueError("Invalid posterior dimensions")
    if not np.isfinite(beta).all() or not np.isfinite(pip).all() or np.any(beta[~active] != 0):
        raise ValueError("Invalid posterior draws")

    directory.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=directory) as stage:
        folder = Path(stage) / method
        folder.mkdir()
        if method == "mfvb":
            history = pd.DataFrame({"epoch": np.arange(1, epochs + 1), "negative_bound": fit["history"]})
            params = {k: fit[k] for k in ("pip", "mean_active", "sd_active")}
            np.savez_compressed(folder / "mfvb.parameters.npz", **params)
            identity["parameters_sha256"] = sha256(folder / "mfvb.parameters.npz")
        else:
            torch.save(model.state_dict(), folder / "selected.pt")
        history.to_csv(folder / "checkpoints.csv", index=False)
        np.savez_compressed(folder / "posterior.npz", B=beta, A=active, pip=pip)
        metadata = dict(
            **identity, config=config, draws=draws, posterior_seed=seed + 130000,
            posterior_sha256=sha256(folder / "posterior.npz"),
            selected_epoch=selected, training_epochs=epochs, fit_seconds=fit_time,
            generation_seconds=draw_time, total_seconds=fit_time + draw_time,
            peak_RSS_MiB=peak, threads=threads, torch_version=str(torch.__version__),
        )
        (folder / "fit.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        folder.rename(output)
    print(f"{protocol['methods'][method]} · epoch {selected}/{epochs} · {output.relative_to(ROOT)}")


def main():
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", required=True, choices=[*protocol["settings"], *protocol["real"]])
    parser.add_argument("--seed", type=int, required=True, choices=protocol["formal_seeds"])
    parser.add_argument("--method", choices=protocol["methods"], help="Default: all applicable methods")
    args = parser.parse_args()
    setting, seed = args.setting, args.seed
    group = "real" if setting in protocol["real"] else "simulation"
    methods = ["mfvb", "rat"] if group == "real" else ["mfvb", *protocol["settings"][setting]]
    if group == "real" and seed != protocol["real"][setting]["seed"]:
        parser.error("Boston Housing and GSE32448 use seed 400")
    if args.method:
        if args.method not in methods:
            parser.error(f"{args.method} is unavailable for {setting}")
        methods = [args.method]
        if args.method != "mfvb" and setting != "boston":
            methods.insert(0, "mfvb")

    # Each method runs in a separate process for peak RSS measurement.
    context = multiprocessing.get_context("spawn")
    for method in methods:
        worker = context.Process(target=fit_one, args=(setting, seed, method, group, protocol))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise SystemExit(f"{setting}, seed {seed}, {method} failed (exit {worker.exitcode})")


if __name__ == "__main__":
    main()
