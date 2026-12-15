"""Training diagnostics and checkpoint conventions for the published fits."""
from __future__ import annotations

import math
import random
from typing import Any, Dict, Mapping, Optional

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit, ndtri

from .checkpoint_rule import predict_lasso_recovery_score_from_record
from .model import build_flow_vi


def jaccard_distance(a, b) -> float:
    a, b = set(a), set(b)
    return 0.0 if len(a | b) == 0 else 1.0 - len(a & b) / len(a | b)


class EMA:
    def __init__(self, beta: float = 0.9):
        self.beta = float(beta)
        self.value = None

    def update(self, x: float) -> float:
        self.value = float(x) if self.value is None else self.beta * self.value + (1.0 - self.beta) * float(x)
        return self.value


def set_optimizer_lr(optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(lr)


def save_model_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _tensor(x):
    if torch.is_tensor(x):
        return x.detach().cpu().float()
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def sample_posterior_latents(model, R: int = 2000) -> Dict[str, Any]:
    model.eval()
    with torch.no_grad():
        sample = model.q0.rsample(R)
        z0 = sample[1] if isinstance(sample, tuple) else sample
        out = model.posterior_flow(z0, return_logdet=True)
        eps = out[0] if isinstance(out, tuple) else out
        dec = model.generative_model.decode(eps)
    keep = [
        "eps", "xi", "s", "u", "t", "margin", "gate", "active", "beta", "beta_hard",
    ]
    return {k: v.detach().cpu() for k, v in dec.items() if k in keep and hasattr(v, "detach")}


def hard_support_from_draws(draws: Mapping[str, Any], support_threshold: float = 0.5) -> Dict[str, Any]:
    beta = _tensor(draws["beta"])
    active = _tensor(draws.get("active", (beta.abs() > 1e-12).float()))
    if "beta_hard" in draws:
        beta_hard = _tensor(draws["beta_hard"])
    elif "s" in draws:
        beta_hard = _tensor(draws["s"]) * active
    else:
        raise KeyError("Hard posterior draws require beta_hard or the latent slab s.")
    pip = active.mean(dim=0)
    mask = pip > float(support_threshold)
    idx = torch.where(mask)[0].cpu().numpy().astype(int).tolist()
    return {
        "support_idx": idx,
        "support_mask": mask.cpu(),
        "support_size": len(idx),
        "vote_rate": pip.cpu(),
        "support_score": pip.cpu(),
        "beta_hard_samples": beta_hard.cpu(),
        "beta_hard_mean": beta_hard.mean(dim=0).cpu(),
        "boundary": _tensor(draws.get("margin", beta)).cpu(),
    }


def predictive_metrics(X, y, beta_hard_samples, sigma2: Optional[float] = None, family: str = "gaussian") -> Dict[str, float]:
    X = _tensor(X)
    y = _tensor(y).view(-1)
    B = _tensor(beta_hard_samples)

    eta = X @ B.T

    if family == "gaussian":
        pred = eta
    elif family == "poisson":
        pred = torch.exp(eta)
    elif family in {"bernoulli", "binomial", "logistic"}:
        pred = torch.sigmoid(eta)
    else:
        raise ValueError(f"Unknown family: {family}")

    yhat = pred.mean(dim=1)
    resid = y - yhat
    mse = resid.pow(2).mean().item()

    out = {
        "mse": float(mse),
        "rmse": float(mse ** 0.5),
        "normalized_l1": float(resid.abs().sum().item() / (y.abs().sum().item() + 1e-12)),
        "r2": float(1.0 - resid.pow(2).sum().item() / ((y - y.mean()).pow(2).sum().item() + 1e-12)),
    }

    if family == "gaussian" and sigma2 is not None:
        s2 = max(float(sigma2), 1e-12)
        ll = -0.5 * (((y[:, None] - eta) ** 2) / s2 + math.log(2.0 * math.pi * s2))
        out["heldout_loglik"] = torch.logsumexp(ll, dim=1).sub(math.log(eta.shape[1])).mean().item()
        out["nll"] = -out["heldout_loglik"]

    return out


def set_all_seeds(seed: int, deterministic: bool = False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def checkpoint_features(draws, beta_hard=None):
    beta = draws["beta"]
    active = draws.get("active", (beta.abs() > 1e-12).float())
    gate = draws.get("gate", active)

    pip = active.float().mean(dim=0)
    gate_mean = gate.float().mean(dim=0)
    beta_abs = beta.abs()
    beta_sd_j = beta.std(dim=0)
    beta_mean_abs_j = beta.mean(dim=0).abs()
    beta_l2 = torch.linalg.vector_norm(beta, dim=1)

    out = {
        "pip_mean": float(pip.mean().detach().cpu()),
        "pip_q50": float(torch.quantile(pip, 0.50).detach().cpu()),
        "pip_q90": float(torch.quantile(pip, 0.90).detach().cpu()),
        "expected_support": float(pip.sum().detach().cpu()),
        "gate_mean": float(gate_mean.mean().detach().cpu()),
        "expected_gate_mass": float(gate_mean.sum().detach().cpu()),
        "beta_abs_mean": float(beta_abs.mean().detach().cpu()),
        "beta_abs_q90": float(torch.quantile(beta_abs, 0.90).detach().cpu()),
        "beta_mean_abs_j_median": float(beta_mean_abs_j.median().detach().cpu()),
        "beta_mean_abs_j_q90": float(torch.quantile(beta_mean_abs_j, 0.90).detach().cpu()),
        "beta_soft_sd_j_mean": float(beta_sd_j.mean().detach().cpu()),
        "beta_soft_sd_j_median": float(beta_sd_j.median().detach().cpu()),
        "beta_l2_draw_mean": float(beta_l2.mean().detach().cpu()),
        "beta_l2_draw_sd": float(beta_l2.std().detach().cpu()),
        "pip_mean_vec": pip.detach().cpu().numpy().tolist(),
        "gate_mean_vec": gate_mean.detach().cpu().numpy().tolist(),
        # legacy aliases used by the learned checkpoint rule
        "softgate_mean_vec": pip.detach().cpu().numpy().tolist(),
        "expected_support_soft": float(pip.sum().detach().cpu()),
        "softgate_mean": float(pip.mean().detach().cpu()),
        "softgate_sd": float(pip.std().detach().cpu()),
        "softgate_mean_j_sum": float(pip.sum().detach().cpu()),
    }
    if beta_hard is not None:
        hard_pip = (beta_hard.abs() > 1e-12).float().mean(dim=0)
        out.update({
            "pip_hard_mean": float(hard_pip.mean().detach().cpu()),
            "expected_support_hard": float(hard_pip.sum().detach().cpu()),
        })
    return out


def evaluate_checkpoint(
    model,
    X_val,
    y_val,
    sigma2,
    family,
    R,
    support_threshold,
    prev_record,
    loss_value,
    loss_ema,
    log_grad_ema,
    tau_now,
):
    draws = sample_posterior_latents(model, R=R)
    hard = hard_support_from_draws(draws, support_threshold=support_threshold)
    pred = predictive_metrics(X_val, y_val, hard["beta_hard_samples"], sigma2=sigma2, family=family)

    rec = {
        "support_idx": hard["support_idx"],
        "support_size": hard["support_size"],
        "loss": float(loss_value),
        "loss_ema": float(loss_ema),
        "log_grad_ema": float(log_grad_ema),
        **{f"val_{k}": v for k, v in pred.items()},
    }

    if prev_record is None:
        rec.update({"dS": 0, "churn": 0.0, "pred_improve_rel": 0.0, "loss_improve_rel": 0.0, "grad_slope": 0.0, "pip_churn": 0.0})
    else:
        rec["dS"] = int(rec["support_size"] - prev_record["support_size"])
        rec["churn"] = float(jaccard_distance(rec["support_idx"], prev_record["support_idx"]))
        rec["pred_improve_rel"] = float(max(float(prev_record["val_mse"]) - float(rec["val_mse"]), 0.0) / max(float(prev_record["val_mse"]), 1e-12))
        rec["loss_improve_rel"] = float(max(float(prev_record["loss"]) - float(rec["loss"]), 0.0) / max(abs(float(prev_record["loss"])), 1e-12))
        rec["grad_slope"] = float(rec["log_grad_ema"] - prev_record["log_grad_ema"])

    rec.update(checkpoint_features(draws, beta_hard=hard["beta_hard_samples"]))
    if prev_record is not None and "pip_mean_vec" in prev_record:
        rec["pip_churn"] = float(np.mean(np.abs(np.asarray(rec["pip_mean_vec"]) - np.asarray(prev_record["pip_mean_vec"]))))
        rec["softgate_churn"] = rec["pip_churn"]
    else:
        rec["softgate_churn"] = 0.0

    rec["checkpoint_score"] = float(predict_lasso_recovery_score_from_record(rec))

    return rec


@torch.no_grad()
def initialize(model, config, donor, threshold_sd, binary):
    """Map same-seed MFVB probabilities and conditional slab moments to the base."""
    if config.get("initialization") == "native":
        return
    q, mean, sd = (donor[k] for k in ("pip", "mean_active", "sd_active"))
    p = len(q)
    if not np.isfinite([q, mean, sd]).all() or (sd <= 0).any() or ((q < 0) | (q > 1)).any():
        raise ValueError("Invalid MFVB parameters")
    q = q.clip(1e-6, 1 - 1e-6)
    slope = config.get("gate_logit_slope", 1.0)
    offset = config.get("gate_logit_offset", 0.0)
    if binary or (slope, offset) != (1.0, 0.0):
        q = expit(slope * logit(q) + offset).clip(1e-6, 1 - 1e-6)
    margin_sd = math.hypot(1.0, threshold_sd)
    threshold = -margin_sd * ndtri(q.mean())
    gate_loc = np.r_[threshold + margin_sd * ndtri(q), threshold]
    gate_sd = np.r_[np.ones(p), threshold_sd]
    base = model.q0
    base.loc[p:].copy_(torch.from_numpy(gate_loc))
    base.raw_log_scale[p:].copy_(torch.from_numpy(np.log(gate_sd)))
    if config.get("initialization") == "mfvb_gate_only":
        return

    # The logistic fit rescales in NumPy. The stagewise fit applies its
    # calibration after the donor moments have been cast to the model dtype.
    if binary:
        mean = config["slab_mean_factor"] * mean
        sd = config["slab_sd_factor"] * sd
    base.loc[:p].copy_(torch.from_numpy(mean))
    base.raw_log_scale[:p].copy_(torch.from_numpy(np.log(sd)))
    if not binary:
        base.loc[:p].mul_(config["slab_mean_factor"])
        base.raw_log_scale[:p].add_(math.log(config["slab_sd_factor"]))


def fit_flow(data, config, training, donor, seed, draws):
    """Train the complete budget, then restore the reported state."""
    binary = config["setting"] == "logistic_raw_scale"
    tr, va = data["train"], data["val"]
    x, y = (torch.tensor(data[k][tr], dtype=torch.float32) for k in ("X", "y"))
    dtype = torch.float64 if binary else torch.float32
    xv, yv = (torch.tensor(data[k][va], dtype=dtype) for k in ("X", "y"))
    set_all_seeds(seed)
    depth = config["K"]
    model = build_flow_vi(
        X=x, y=y, sigma2=1.0 if binary else float(data["sigma2"]),
        family=str(data["family"]), tau=config["temperature"],
        K_q=depth // 2, K_g=depth - depth // 2, coupling_type=config["architecture"],
        **training["architecture"],
    )
    initialize(model, config, donor, training["threshold_sd"], binary)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config["learning_rate"],
        betas=tuple(training["betas"]), eps=training["epsilon"],
    )
    # Replay the published readout, even when floating-point differences
    # elsewhere on the trajectory would change the diagnostic ranking.
    if "reported_epochs" in config:
        target = config["reported_epochs"][str(seed)]
    else:
        target = config["posterior_selection"]["epoch"]
    if binary:
        state, history = train_binary(model, optimizer, xv, yv, config, training, seed, draws, target)
    else:
        state, history = train_stagewise(
            model, optimizer, xv, yv, float(data["sigma2"]), str(data["family"]), config, training, target
        )
    if state is None:
        raise RuntimeError("Missing reported checkpoint")
    model.load_state_dict(state)
    model.generative_model.set_tau(config["temperature"])
    return model, target, history


def train_stagewise(model, optimizer, xv, yv, sigma2, family, config, training, target):
    """Use the frozen stage lengths and preserve every diagnostic draw."""
    tau = config["temperature"]
    loss_ema = EMA(training["ema_beta"])
    grad_ema = EMA(training["ema_beta"])
    history = []
    previous = None
    state = None
    epoch = 0
    for stage, length in enumerate(config["stage_lengths"]):
        scale = max(config["lr_floor_fraction"], config["lr_stage_decay"] ** max(stage - 1, 0))
        lr = config["learning_rate"] * scale
        set_optimizer_lr(optimizer, lr)
        for step in range(1, length + 1):
            epoch += 1
            model.train()
            optimizer.zero_grad(set_to_none=True)
            model.generative_model.set_tau(tau)
            loss = model.neg_elbo(num_samples=config["elbo_samples"], elbo_beta=1.0)
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"]))
            optimizer.step()
            loss_value = loss.item()
            smooth_loss = loss_ema.update(loss_value)
            smooth_norm = grad_ema.update(math.log(max(norm, 1e-12)))
            if step != 1 and step != length and step % config["checkpoint_spacing"]:
                continue
            rec = evaluate_checkpoint(
                model=model, X_val=xv, y_val=yv, sigma2=sigma2, family=family,
                R=training["diag_R_train"], support_threshold=0.5,
                prev_record=previous, loss_value=loss_value, loss_ema=smooth_loss,
                log_grad_ema=smooth_norm, tau_now=tau,
            )
            previous = rec
            if not np.isfinite([rec[config["checkpoint_statistic"]], loss_value]).all():
                raise FloatingPointError(f"Nonfinite checkpoint at epoch {epoch}")
            history.append(dict(epoch=epoch, stage=stage, lr=lr, temperature=tau,
                                loss=loss_value, loss_ema=smooth_loss, checkpoint_score=rec["checkpoint_score"]))
            if epoch == target:
                state = save_model_state(model)
    if epoch != config["full_budget"]:
        raise ValueError("Incomplete stage schedule")
    return state, pd.DataFrame(history).round(training["history_round_digits"])


@torch.no_grad()
def binary_readout(model, seed, draws):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 130000)
        z, _ = model.sample_posterior(draws)
        decoded = model.generative_model.decode(z)
    return decoded["beta_hard"], decoded["active"].bool()


def train_binary(model, optimizer, xv, yv, config, training, seed, draws, target):
    """Evaluate held-out Bernoulli NLL using common hard posterior draws."""
    torch.manual_seed(seed + 240000)
    tau = config["temperature"]
    history = []
    state = None
    for epoch in range(config["full_budget"] + 1):
        model.generative_model.set_tau(tau)
        if epoch:
            optimizer.zero_grad(set_to_none=True)
            loss = model.neg_elbo(config["elbo_samples"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite logistic loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"], error_if_nonfinite=True)
            optimizer.step()
        if epoch % config["checkpoint_spacing"]:
            continue
        beta, _ = binary_readout(model, seed, draws)
        signed = (2 * yv[:, None] - 1) * (xv @ beta.double().T)
        nll = -torch.sigmoid(signed).mean(1).log().mean().item()
        if not math.isfinite(nll):
            raise FloatingPointError(f"Nonfinite validation NLL at epoch {epoch}")
        history.append(dict(epoch=epoch, temperature=tau, validation_nll=nll))
        if epoch == target:
            state = save_model_state(model)
    return state, pd.DataFrame(history)


def draw_flow(model, setting, seed, draws):
    if setting == "logistic_raw_scale":
        beta, active = binary_readout(model, seed, draws)
        b, a = beta.numpy(), active.numpy()
    else:
        torch.manual_seed(seed + 130000)
        samples = sample_posterior_latents(model, draws)
        b = samples["beta_hard"].numpy()
        a = samples["active"].numpy().astype(bool)
    return b, a, a.mean(0)
