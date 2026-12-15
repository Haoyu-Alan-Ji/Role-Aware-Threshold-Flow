"""Traditional Bernoulli point-mass + Gaussian slab MFVB.

The Gaussian model uses gradient E-steps and empirical-Bayes EM updates.
The other families use Adam and retain the best training bound.
"""
from __future__ import annotations
import math

import numpy as np
import torch
import torch.nn.functional as F


def _fit_mfvb_adam(X, y, family='gaussian', sigma2=1., epochs=700, lr=.035,
             seed=400, print_every=0, slab_var=1.0):
    if slab_var <= 0:
        raise ValueError('slab_var must be positive')
    torch.manual_seed(int(seed))
    torch.set_num_threads(max(1, torch.get_num_threads()))
    device = torch.device('cpu')
    X = torch.as_tensor(X, dtype=torch.float64, device=device)
    y = torch.as_tensor(y, dtype=torch.float64, device=device).reshape(-1)
    n, p = X.shape
    rlogits = torch.nn.Parameter(torch.full((p,), -2.4, dtype=torch.float64))
    mean = torch.nn.Parameter(torch.zeros(p, dtype=torch.float64))
    logsd = torch.nn.Parameter(torch.full((p,), -1.0, dtype=torch.float64))
    optimizer = torch.optim.Adam([rlogits, mean, logsd], lr=lr)
    history = []
    best, best_params = float('inf'), None
    x2 = X.square()
    for epoch in range(int(epochs)):
        optimizer.zero_grad(set_to_none=True)
        probs = torch.sigmoid(rlogits)
        sd2 = torch.exp(2.0 * logsd.clamp(-6, 2))
        mu = X @ (probs * mean)
        var = x2 @ (probs * (sd2 + mean.square()) - (probs * mean).square())
        if family == 'gaussian':
            ell = -.5 * (((y - mu).square() + var).sum() / sigma2 + n * math.log(2 * math.pi * sigma2))
        elif family == 'poisson':
            # Independence yields an EXACT Poisson likelihood expectation under q.
            # E exp(sum X_j z_j beta_j)=product_j (1-r_j + r_j exp(X_j m_j+.5 X_j^2 v_j)).
            tmp = X * mean + .5 * x2 * sd2
            logmgf = torch.logaddexp(F.logsigmoid(-rlogits), F.logsigmoid(rlogits) + tmp).sum(1)
            ell = (y * mu - torch.exp(logmgf) - torch.lgamma(y + 1.)).sum()
        elif family in {'logistic', 'bernoulli'}:
            # Jaakkola-Jordan variational lower bound for the logistic likelihood.
            xi = (mu.square() + var).clamp_min(1e-12).sqrt().detach()
            lam = (torch.sigmoid(xi) - .5) / (2. * xi)
            ell = (F.logsigmoid(xi) + ( (2 * y - 1) * mu - xi) / 2. - lam * (mu.square() + var - xi.square())).sum()
        else:
            raise ValueError(family)
        # Exact q(pi) optimal Beta(1+sum r,1+p-sum r) integrated analytically.
        nr = probs.sum()
        beta_term = torch.lgamma(1 + nr) + torch.lgamma(1 + p - nr) - torch.lgamma(torch.as_tensor(2 + p, dtype=torch.float64))
        entropy = -(probs * F.logsigmoid(rlogits) + (1 - probs) * F.logsigmoid(-rlogits)).sum()
        kl_slab = .5 * ((mean.square() + sd2) / slab_var - 1 + math.log(slab_var) - torch.log(sd2))
        objective = -(ell + beta_term + entropy - (probs * kl_slab).sum())
        if not torch.isfinite(objective):
            raise FloatingPointError(f'MFVB nonfinite objective at epoch {epoch}')
        objective.backward()
        torch.nn.utils.clip_grad_norm_([rlogits, mean, logsd], 50.)
        optimizer.step()
        loss = float(objective.detach())
        history.append(loss)
        if loss < best:
            best_epoch = epoch + 1
            best = loss
            best_params = (rlogits.detach().clone(), mean.detach().clone(), logsd.detach().clone())
        if print_every and (epoch + 1) % print_every == 0:
            print(f'[mfvb] epoch {epoch+1}/{epochs} neg_bound={loss:.4f} Esize={float(probs.sum()):.2f}')
    with torch.no_grad():
        rl, m, ls = best_params
        probs = torch.sigmoid(rl).cpu().numpy()
        means = m.cpu().numpy()
        std = torch.exp(ls).cpu().numpy()
    return dict(pip=probs, mean_active=means, sd_active=std,
                neg_elbo_bound=best, slab_prior_var=slab_var,
                selected_epoch=best_epoch, history=history)


def _fit_mfvb_vem(X, y, sigma2=1., epochs=700, lr=.035, seed=400,
                  slab_var=1., slab_mode='em', restarts=1, print_every=0):
    """Fully factorized Bernoulli-Gaussian q, optimized by gradient-based variational EM.

    E-step: Adam optimizes all independent q_j parameters jointly.
    M-step: pi=mean(phi), and optional slab variance = weighted second moment.
    The Gaussian likelihood remains exact and uses the full design matrix.
    """
    if sigma2 <= 0 or slab_var <= 0:
        raise ValueError('sigma2 and slab_var must be positive')
    if slab_mode not in {'em', 'fixed'}:
        raise ValueError('slab_mode must be em or fixed')
    X = torch.as_tensor(np.asarray(X), dtype=torch.float64)
    y = torch.as_tensor(np.asarray(y).reshape(-1), dtype=torch.float64)
    n, p = X.shape
    if y.numel() != n:
        raise ValueError('X/y dimension mismatch')
    x2 = X.square()
    col2 = x2.sum(0)
    rng = np.random.default_rng(int(seed))
    history = []
    n_steps = max(1, int(epochs))
    em_interval = max(1, math.ceil(n_steps / min(30, max(1, math.ceil(n_steps / 10)))))
    best_elbo = -np.inf
    best = None

    for restart in range(max(1, int(restarts))):
        torch.manual_seed(int(seed) + restart)
        pi = .1 if restart == 0 else float(rng.uniform(.03, .3))
        slab_v = float(slab_var)
        phi0 = np.full(p, pi) if restart == 0 else rng.uniform(.01, min(.8, 2*pi), p)
        mu0 = np.zeros(p) if restart == 0 else rng.normal(0, .01, p)
        v0 = 1.0 / (col2.numpy() / sigma2 + 1.0 / slab_v)
        logits = torch.nn.Parameter(torch.tensor(np.log(phi0 / (1 - phi0)), dtype=torch.float64))
        means = torch.nn.Parameter(torch.tensor(mu0, dtype=torch.float64))
        logsd = torch.nn.Parameter(torch.tensor(.5 * np.log(v0), dtype=torch.float64))
        optimizer = torch.optim.Adam([logits, means, logsd], lr=lr)
        em_iters = 0

        def bound():
            phi = torch.sigmoid(logits)
            sd2 = torch.exp(2 * logsd.clamp(-8, 4))
            eb = phi * means
            vb = phi * (sd2 + means.square()) - eb.square()
            resid = y - X @ eb
            ll = -.5 * (n * math.log(2 * math.pi * sigma2) +
                        (resid.square().sum() + col2 @ vb) / sigma2)
            pc = phi.clamp(1e-12, 1 - 1e-12)
            z = (phi * math.log(pi) + (1 - phi) * math.log1p(-pi) -
                 pc * torch.log(pc) - (1 - pc) * torch.log1p(-pc)).sum()
            kl = .5 * ((means.square() + sd2) / slab_v - 1 + math.log(slab_v) - torch.log(sd2))
            return ll + z - (phi * kl).sum()

        def step():
            optimizer.zero_grad(set_to_none=True)
            obj = -bound()
            if not torch.isfinite(obj):
                raise FloatingPointError('Nonfinite Gaussian MFVB ELBO')
            history.append(float(obj.detach()))
            obj.backward()
            torch.nn.utils.clip_grad_norm_([logits, means, logsd], 50.)
            optimizer.step()

        for epoch in range(n_steps):
            step()
            if (epoch + 1) % em_interval == 0 or epoch + 1 == n_steps:
                with torch.no_grad():
                    phi = torch.sigmoid(logits)
                    sd2 = torch.exp(2 * logsd.clamp(-8, 4))
                    pi = float(np.clip(phi.mean().item(), 1e-9, 1 - 1e-9))
                    if slab_mode == 'em':
                        slab_v = float(max((phi * (means.square() + sd2)).sum().item() /
                                           max(phi.sum().item(), 1e-12), 1e-9))
                    em_iters += 1
                if print_every and em_iters % print_every == 0:
                    with torch.no_grad():
                        print(f'[MFVB Adam/EM] restart={restart+1} iter={em_iters} '
                              f'ELBO={bound().item():.5f} pi={pi:.5f} slab_var={slab_v:.5f}')
        # Final E-step under the last M-step hyperparameters.
        for _ in range(10):
            step()
        with torch.no_grad():
            score = bound().item()
            if score > best_elbo:
                best_elbo = score
                best = (torch.sigmoid(logits).numpy().copy(), means.numpy().copy(),
                        torch.exp(logsd.clamp(-8, 4)).numpy().copy(), pi, slab_v, em_iters)

    phi, mu, sd, pi, slab_v, em_iters = best
    return dict(pip=phi, mean_active=mu, sd_active=sd,
                neg_elbo_bound=-best_elbo, slab_prior_var=slab_v,
                pi_hat=pi, em_iterations=em_iters,
                selected_epoch=len(history), history=history)


def fit(data, seed, config):
    """Use the same training rows as the flows and return the donor parameters."""
    train = data["train"]
    inputs = dict(X=data["X"][train], y=data["y"][train], sigma2=float(data["sigma2"]),
                  epochs=config["epochs"], lr=config["learning_rate"], seed=seed,
                  slab_var=config["initial_slab_variance"])
    family = str(data["family"])
    if family == "gaussian":
        return _fit_mfvb_vem(**inputs, restarts=config["restarts"], slab_mode="em")
    return _fit_mfvb_adam(**inputs, family=family)


def draw(parameters, seed, draws, setting):
    rng = np.random.default_rng(seed + 130000)
    pip = parameters["pip"]
    active = rng.random((draws, len(pip))) < pip
    slab = rng.normal(parameters["mean_active"], parameters["sd_active"], size=active.shape)
    beta = (active * slab).astype(np.float32)
    return beta, active, active.mean(0) if setting == "logistic_raw_scale" else pip
