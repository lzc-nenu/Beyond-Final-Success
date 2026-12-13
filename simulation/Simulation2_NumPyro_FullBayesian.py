#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 统一层级：任务 j → 事实单元 k → 作答尝试 r（以 manuscript 的设置为准）。
# task/task_key/J 对应任务；item/target_id/fact 对应任务内的评分事实单元。
# fact_id 是提交的证据内容；T_ij 为任务总用时，M_ij 为任务内各事实单元的尝试总量。
"""
Simulation 2: Separating Competence from Persistence and Recovering
Many-Attempt, Many-Fact Performance

Fully Bayesian NumPyro implementation of Simulation 2 in
Simulation_Studies_Attempt_Fact_Task_Model_DIC_WAIC_LOO.tex.

PAPER DESIGN (unchanged from the manuscript)
---------------------------------------------
N = 1000 players
J = 10 tasks
K_j = 4 facts per task
R_max = 8 attempts per fact
mu_alpha = 0.20
mu_delta = 0.25
chi = 0.40
sigma_T = 0.35
100 Monte Carlo replications
2 chains, 1000 warm-up, 1000 retained draws/chain
target_accept_prob = 0.90

True latent correlation matrix:
Omega_2 = [[ 1.00,  0.25,  0.05],
           [ 0.25,  1.00, -0.20],
           [ 0.05, -0.20,  1.00]]
where eta_i = (theta_i^A, nu_i^A, kappa_i^E)^T.

Generating distributions:
log a_jk      ~ Normal(log(1.10), 0.20^2)
b_jk          ~ Normal(0.25, 0.65^2)
alpha_jk      ~ Normal(0.20, 0.40^2)
delta_j       ~ Normal(0.25, 0.05^2)
log lambda_j  ~ Normal(log(0.75), 0.15^2)
zeta_j        ~ Normal(-0.20, 0.08^2)
beta_j        ~ Normal(4.00, 0.25^2)
sigma_T        = 0.35
chi            = 0.40

Success hazard:
logit(h_ijkr) = a_jk (theta_i^A - b_jk) + delta_j (r - 1)

Continuation hazard after a failed attempt:
logit(c_ijkr) = alpha_jk + lambda_j kappa_i^E + zeta_j (r - 1)

Duration model:
log T_ij^A ~ Normal(beta_j + chi log(1 + M_ij) - nu_i^A, sigma_T^2)

Fitted models:
P: Proposed three-trait attempt-history model.
C: Competence-driven continuation model; removes kappa_i^E and uses
   logit(c_ijkr) = alpha_jk - lambda_j theta_i^A + zeta_j(r-1).
Z: Final-fact 2PL; replaces attempt history by Z_ijk and cannot recover
   persistence or attempt-volume mechanisms.

Identification constraints implemented exactly as in the simulation design:
E(theta)=E(nu)=E(kappa)=0, Var(theta)=Var(nu)=Var(kappa)=1;
a_jk > 0, lambda_j > 0; Omega is a correlation matrix and positive definite.
The LKJ-Cholesky parameterization plus z_i ~ N(0,I) implements the standardized
latent scales without estimating latent variances.

Priors (the simulation-study priors, not the narrower manuscript defaults):
b_jk          ~ Normal(0, 2^2)
log a_jk      ~ Normal(0, 0.70^2)
delta_j       ~ Normal(0, 0.75^2)
alpha_jk      ~ Normal(0, 2^2)
log lambda_j  ~ Normal(0, 0.70^2)
zeta_j        ~ Normal(0, 0.75^2)
beta_j        ~ Normal(4, 1.5^2)
chi           ~ HalfNormal(1)
sigma_T       ~ HalfNormal(1)
Omega          ~ LKJ(1)

The script is optimized in four ways while leaving the statistical model intact:
1) histories are stored by (R_ijk, terminal status) rather than a long event table;
2) the exact fact-history likelihood is vectorized over N x J x K x R_max;
3) person effects use a non-centered LKJ-Cholesky representation;
4) posterior predictive evaluation uses a random subset of posterior draws,
   which does not alter posterior estimation.

Dependencies:
    pip install numpy numpyro "jax[cpu]"
For GPU/TPU, install the appropriate JAX build from the official JAX guide.

Examples:
    # Exact manuscript design (default; computationally intensive):
    python Simulation2_NumPyro_FullBayesian.txt

    # One exact-size replication for checking a machine/install:
    python Simulation2_NumPyro_FullBayesian.txt --replications 1

    # Fast smoke test only (NOT a paper result):
    python Simulation2_NumPyro_FullBayesian.txt --smoke-test

Outputs:
    simulation2_results/per_replication_metrics.csv
    simulation2_results/summary_metrics.csv
    simulation2_results/config.json

IMPORTANT:
The paper design contains 100 replications x 3 Bayesian models x 2 chains.
No implementation can make that design instantaneous. The --smoke-test option
exists only to verify installation and code flow; manuscript results must use
the default paper settings.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# NumPyro/JAX imports are intentionally kept together. set_host_device_count()
# is called in main() before the first device query/computation.
import jax
import jax.numpy as jnp
from jax import random
from jax.nn import log_sigmoid

import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import summary as numpyro_summary
from numpyro.infer import MCMC, NUTS
from numpyro.infer.initialization import init_to_median


# -----------------------------------------------------------------------------
# Fixed paper design
# -----------------------------------------------------------------------------
PAPER_N = 1000
PAPER_J = 10
PAPER_K = 4
PAPER_RMAX = 8
PAPER_REPLICATIONS = 100
PAPER_CHAINS = 2
PAPER_WARMUP = 1000
PAPER_SAMPLES = 1000
PAPER_TARGET_ACCEPT = 0.90
PAPER_PPC_DRAWS = 50  # evaluation only; does not alter posterior estimation

MU_ALPHA = 0.20
MU_DELTA = 0.25
CHI_TRUE = 0.40
SIGMA_T_TRUE = 0.35

OMEGA2 = np.array(
    [[1.00, 0.25, 0.05],
     [0.25, 1.00, -0.20],
     [0.05, -0.20, 1.00]],
    dtype=float,
)

# Terminal codes for one fact history.
TERMINAL_CENSORED = -1
TERMINAL_STOP = 0
TERMINAL_SUCCESS = 1

EPS = 1e-12


# -----------------------------------------------------------------------------
# Utility functions
# -----------------------------------------------------------------------------
def expit_np(x: np.ndarray) -> np.ndarray:
    """Stable logistic function."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size < 2 or np.std(x) < EPS or np.std(y) < EPS:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def rankdata_average(x: np.ndarray) -> np.ndarray:
    """Average ranks, 0-based; implemented without SciPy."""
    x = np.asarray(x)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    sorted_x = x[order]
    start = 0
    while start < len(x):
        end = start + 1
        while end < len(x) and sorted_x[end] == sorted_x[start]:
            end += 1
        avg = 0.5 * (start + end - 1)
        ranks[order[start:end]] = avg
        start = end
    return ranks


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    return safe_corr(rankdata_average(np.asarray(x)), rankdata_average(np.asarray(y)))


def rmse(est: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(est) - np.asarray(true)) ** 2)))


def mae(est: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(est) - np.asarray(true))))


def mean_bias(est: np.ndarray, true: np.ndarray) -> float:
    return float(np.mean(np.asarray(est) - np.asarray(true)))


def quantile_ci(samples: np.ndarray, axis: int = 0, level: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
    a = (1.0 - level) / 2.0
    return np.quantile(samples, a, axis=axis), np.quantile(samples, 1.0 - a, axis=axis)


def recovery_metrics(samples: np.ndarray, true: np.ndarray, prefix: str) -> Dict[str, float]:
    """Bias/RMSE/MAE/coverage from posterior samples; sample axis must be 0."""
    samples = np.asarray(samples)
    true = np.asarray(true)
    est = np.mean(samples, axis=0)
    lo, hi = quantile_ci(samples, axis=0, level=0.95)
    return {
        f"{prefix}_bias": mean_bias(est, true),
        f"{prefix}_rmse": rmse(est, true),
        f"{prefix}_mae": mae(est, true),
        f"{prefix}_coverage95": float(np.mean((true >= lo) & (true <= hi))),
        f"{prefix}_mean_ci_width": float(np.mean(hi - lo)),
    }


def latent_score_metrics(samples: np.ndarray, true: np.ndarray, prefix: str) -> Dict[str, float]:
    m = recovery_metrics(samples, true, prefix)
    est = np.mean(samples, axis=0)
    m[f"{prefix}_pearson"] = safe_corr(est, true)
    m[f"{prefix}_spearman"] = spearman_corr(est, true)
    return m


def top20_classification(est: np.ndarray, true: np.ndarray, prefix: str) -> Dict[str, float]:
    est = np.asarray(est)
    true = np.asarray(true)
    true_cut = np.quantile(true, 0.80)
    est_cut = np.quantile(est, 0.80)
    y = true >= true_cut
    yp = est >= est_cut
    tp = np.sum(y & yp)
    tn = np.sum((~y) & (~yp))
    fp = np.sum((~y) & yp)
    fn = np.sum(y & (~yp))
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    accuracy = (tp + tn) / max(len(y), 1)
    f1 = 2 * precision * sens / max(precision + sens, EPS)
    return {
        f"{prefix}_sensitivity": float(sens),
        f"{prefix}_specificity": float(spec),
        f"{prefix}_precision": float(precision),
        f"{prefix}_accuracy": float(accuracy),
        f"{prefix}_f1": float(f1),
    }


def percentile_rank_shift(est1: np.ndarray, est2: np.ndarray) -> float:
    r1 = rankdata_average(np.asarray(est1)) / max(len(est1) - 1, 1)
    r2 = rankdata_average(np.asarray(est2)) / max(len(est2) - 1, 1)
    return float(np.mean(np.abs(r1 - r2)))


def profile_code(theta: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    """
    1 efficient expert:       theta > .5, kappa < -.5
    2 persistent expert:      theta > .5, kappa >  .5
    3 persistent struggler:   theta < -.5, kappa >  .5
    4 low-persist struggler:  theta < -.5, kappa < -.5
    0 otherwise.
    """
    theta = np.asarray(theta)
    kappa = np.asarray(kappa)
    out = np.zeros(theta.shape, dtype=int)
    out[(theta > 0.5) & (kappa < -0.5)] = 1
    out[(theta > 0.5) & (kappa > 0.5)] = 2
    out[(theta < -0.5) & (kappa > 0.5)] = 3
    out[(theta < -0.5) & (kappa < -0.5)] = 4
    return out


def profile_recovery(theta_hat: np.ndarray, kappa_hat: np.ndarray,
                     theta_true: np.ndarray, kappa_true: np.ndarray) -> Dict[str, float]:
    pred = profile_code(theta_hat, kappa_hat)
    true = profile_code(theta_true, kappa_true)
    names = {1: "efficient_expert", 2: "persistent_expert",
             3: "persistent_struggler", 4: "low_persistence_struggler"}
    out: Dict[str, float] = {}
    idx_all = true > 0
    out["P_profile_accuracy_among_defined"] = float(np.mean(pred[idx_all] == true[idx_all])) if np.any(idx_all) else float("nan")
    for code, name in names.items():
        idx = true == code
        out[f"P_profile_recall_{name}"] = float(np.mean(pred[idx] == code)) if np.any(idx) else float("nan")
        out[f"true_n_{name}"] = float(np.sum(idx))
    return out


def calibration_error_binary_or_continuous(pred_mean: np.ndarray, observed: np.ndarray, n_bins: int = 10) -> float:
    """Mean absolute observed-predicted difference across quantile bins."""
    p = np.asarray(pred_mean, dtype=float).ravel()
    y = np.asarray(observed, dtype=float).ravel()
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    diffs = []
    weights = []
    for idx in bins:
        if idx.size:
            diffs.append(abs(float(np.mean(y[idx]) - np.mean(p[idx]))))
            weights.append(idx.size)
    if not diffs:
        return float("nan")
    return float(np.average(diffs, weights=weights))


def posterior_predictive_metrics(pred: Mapping[str, np.ndarray], data: Mapping[str, np.ndarray], prefix: str) -> Dict[str, float]:
    """Task-level predictive metrics for M, S, Q when available."""
    out: Dict[str, float] = {}
    for name in ("M", "S", "Q"):
        if name not in pred:
            continue
        draws = np.asarray(pred[name])
        obs = np.asarray(data[name])
        phat = draws.mean(axis=0)
        out[f"{prefix}_{name}_rmse"] = rmse(phat, obs)
        out[f"{prefix}_{name}_mae"] = mae(phat, obs)
        lo, hi = quantile_ci(draws, axis=0, level=0.95)
        out[f"{prefix}_{name}_predictive_coverage95"] = float(np.mean((obs >= lo) & (obs <= hi)))
        out[f"{prefix}_{name}_calibration_mae10"] = calibration_error_binary_or_continuous(phat, obs, n_bins=10)

    if "M" in pred and "S" in pred:
        m_obs = np.asarray(data["M"])
        s_obs = np.asarray(data["S"])
        m_cut = np.quantile(m_obs, 0.80)
        s_cut = np.quantile(s_obs, 0.80)
        observed_joint = float(np.mean((m_obs >= m_cut) & (s_obs >= s_cut)))
        joint_draw = np.mean((pred["M"] >= m_cut) & (pred["S"] >= s_cut), axis=(1, 2))
        out[f"{prefix}_joint_highM_highS_observed_rate"] = observed_joint
        out[f"{prefix}_joint_highM_highS_pred_rate"] = float(np.mean(joint_draw))
        out[f"{prefix}_joint_highM_highS_abs_error"] = float(abs(np.mean(joint_draw) - observed_joint))
        obs_corr = safe_corr(m_obs.ravel(), s_obs.ravel())
        pred_corrs = np.array([safe_corr(pred["M"][d].ravel(), pred["S"][d].ravel()) for d in range(pred["M"].shape[0])])
        out[f"{prefix}_M_S_corr_observed"] = obs_corr
        out[f"{prefix}_M_S_corr_pred_mean"] = float(np.nanmean(pred_corrs))
        out[f"{prefix}_M_S_corr_abs_error"] = float(abs(np.nanmean(pred_corrs) - obs_corr))
    return out


# -----------------------------------------------------------------------------
# Data generation: exact Simulation 2 mechanism
# -----------------------------------------------------------------------------
def draw_true_parameters(rng: np.random.Generator, J: int, K: int) -> Dict[str, np.ndarray]:
    log_a_jk = rng.normal(np.log(1.10), 0.20, size=(J, K))
    b_jk = rng.normal(0.25, 0.65, size=(J, K))
    alpha_jk = rng.normal(MU_ALPHA, 0.40, size=(J, K))
    delta_j = rng.normal(MU_DELTA, 0.05, size=J)
    log_lambda_j = rng.normal(np.log(0.75), 0.15, size=J)
    zeta_j = rng.normal(-0.20, 0.08, size=J)
    beta_j = rng.normal(4.00, 0.25, size=J)
    return {
        "log_a_jk": log_a_jk,
        "a_jk": np.exp(log_a_jk),
        "b_jk": b_jk,
        "alpha_jk": alpha_jk,
        "delta_j": delta_j,
        "log_lambda_j": log_lambda_j,
        "lambda_j": np.exp(log_lambda_j),
        "zeta_j": zeta_j,
        "beta_j": beta_j,
        "chi": np.array(CHI_TRUE),
        "sigma_T": np.array(SIGMA_T_TRUE),
        "Omega": OMEGA2.copy(),
    }


def simulate_histories_vectorized(
    rng: np.random.Generator,
    theta: np.ndarray,
    kappa: np.ndarray,
    a_jk: np.ndarray,
    b_jk: np.ndarray,
    delta_j: np.ndarray,
    alpha_jk: np.ndarray,
    lambda_j: np.ndarray,
    zeta_j: np.ndarray,
    Rmax: int,
    return_event_arrays: bool = True,
) -> Dict[str, np.ndarray]:
    """Simulate all initiated fact histories with exact success/continuation hazards."""
    N = theta.shape[0]
    J, K = a_jk.shape
    active = np.ones((N, J, K), dtype=bool)
    R = np.zeros((N, J, K), dtype=np.int16)
    terminal = np.full((N, J, K), 99, dtype=np.int8)

    Y = np.zeros((N, J, K, Rmax), dtype=np.int8) if return_event_arrays else None
    D = np.full((N, J, K, Rmax), -9, dtype=np.int8) if return_event_arrays else None

    base_success = a_jk[None, :, :] * (theta[:, None, None] - b_jk[None, :, :])
    base_cont = alpha_jk[None, :, :] + lambda_j[None, :, None] * kappa[:, None, None]

    for rr in range(Rmax):
        at_risk = active.copy()
        if not np.any(at_risk):
            break
        R[at_risk] += 1

        h = expit_np(base_success + delta_j[None, :, None] * rr)
        success = at_risk & (rng.random(size=(N, J, K)) < h)
        terminal[success] = TERMINAL_SUCCESS
        if Y is not None:
            Y[..., rr][success] = 1

        failed = at_risk & (~success)
        if rr == Rmax - 1:
            terminal[failed] = TERMINAL_CENSORED
            active[:] = False
            # D remains missing at the administrative cap.
            break

        c = expit_np(base_cont + zeta_j[None, :, None] * rr)
        cont = failed & (rng.random(size=(N, J, K)) < c)
        stop = failed & (~cont)
        terminal[stop] = TERMINAL_STOP
        if D is not None:
            D[..., rr][cont] = 1
            D[..., rr][stop] = 0
        active = cont

    if np.any(terminal == 99):
        raise RuntimeError("Internal simulation error: an active fact did not receive a terminal code.")

    Z = (terminal == TERMINAL_SUCCESS).astype(np.int8)
    M = R.sum(axis=2).astype(np.int16)
    S = Z.sum(axis=2).astype(np.int8)
    Q = S.astype(float) / float(K)
    out = {"R": R, "terminal": terminal, "Z": Z, "M": M, "S": S, "Q": Q}
    if return_event_arrays:
        out["Y"] = Y
        out["D"] = D
    return out


def generate_simulation2_data(seed: int, N: int, J: int, K: int, Rmax: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    pars = draw_true_parameters(rng, J, K)
    eta = rng.multivariate_normal(mean=np.zeros(3), cov=OMEGA2, size=N)
    theta, nu, kappa = eta[:, 0], eta[:, 1], eta[:, 2]
    histories = simulate_histories_vectorized(
        rng, theta, kappa,
        pars["a_jk"], pars["b_jk"], pars["delta_j"],
        pars["alpha_jk"], pars["lambda_j"], pars["zeta_j"],
        Rmax=Rmax, return_event_arrays=True,
    )
    M = histories["M"]
    mu_logT = pars["beta_j"][None, :] + CHI_TRUE * np.log1p(M) - nu[:, None]
    logT = mu_logT + SIGMA_T_TRUE * rng.normal(size=(N, J))

    data: Dict[str, np.ndarray] = {
        **histories,
        "logT": logT,
        "theta_true": theta,
        "nu_true": nu,
        "kappa_true": kappa,
        "eta_true": eta,
    }
    data["true"] = pars  # type: ignore[assignment]
    return data


# -----------------------------------------------------------------------------
# Exact vectorized fact-history likelihood used by Models P and C
# -----------------------------------------------------------------------------
def fact_history_loglik(
    R: jnp.ndarray,
    terminal: jnp.ndarray,
    theta: jnp.ndarray,
    cont_trait: jnp.ndarray,
    a_jk: jnp.ndarray,
    b_jk: jnp.ndarray,
    delta_j: jnp.ndarray,
    alpha_jk: jnp.ndarray,
    lambda_j: jnp.ndarray,
    zeta_j: jnp.ndarray,
    Rmax: int,
    competence_driven: bool = False,
) -> jnp.ndarray:
    """
    Returns log L_ijk for every N x J x K fact history.

    competence_driven=False:
        logit c = alpha_jk + lambda_j * kappa_i + zeta_j(r-1)
    competence_driven=True:
        logit c = alpha_jk - lambda_j * theta_i + zeta_j(r-1)
        cont_trait is ignored except for shape compatibility.
    """
    rr = jnp.arange(Rmax, dtype=theta.dtype)
    # Shapes become N x J x K x Rmax.
    lp_h = (
        a_jk[None, :, :, None]
        * (theta[:, None, None, None] - b_jk[None, :, :, None])
        + delta_j[None, :, None, None] * rr[None, None, None, :]
    )
    if competence_driven:
        lp_c = (
            alpha_jk[None, :, :, None]
            - lambda_j[None, :, None, None] * theta[:, None, None, None]
            + zeta_j[None, :, None, None] * rr[None, None, None, :]
        )
    else:
        lp_c = (
            alpha_jk[None, :, :, None]
            + lambda_j[None, :, None, None] * cont_trait[:, None, None, None]
            + zeta_j[None, :, None, None] * rr[None, None, None, :]
        )

    log_h = log_sigmoid(lp_h)
    log_1mh = log_sigmoid(-lp_h)
    log_c = log_sigmoid(lp_c)
    log_1mc = log_sigmoid(-lp_c)

    r_int = jnp.arange(Rmax)[None, None, None, :]
    last = R[..., None] - 1
    pre = r_int < last
    final = r_int == last
    success_final = final & (terminal[..., None] == TERMINAL_SUCCESS)
    stop_final = final & (terminal[..., None] == TERMINAL_STOP)
    cens_final = final & (terminal[..., None] == TERMINAL_CENSORED)

    ll = jnp.where(pre, log_1mh + log_c, 0.0)
    ll = ll + jnp.where(success_final, log_h, 0.0)
    ll = ll + jnp.where(stop_final, log_1mh + log_1mc, 0.0)
    ll = ll + jnp.where(cens_final, log_1mh, 0.0)
    return jnp.sum(ll, axis=-1)


# -----------------------------------------------------------------------------
# NumPyro models
# -----------------------------------------------------------------------------
def model_P(data: Mapping[str, jnp.ndarray], Rmax: int) -> None:
    """Proposed three-trait model, exactly matching Simulation 2."""
    R = data["R"]
    terminal = data["terminal"]
    M = data["M"]
    logT = data["logT"]
    N, J, K = R.shape

    b_jk = numpyro.sample("b_jk", dist.Normal(0.0, 2.0).expand((J, K)).to_event(2))
    log_a_jk = numpyro.sample("log_a_jk", dist.Normal(0.0, 0.70).expand((J, K)).to_event(2))
    a_jk = jnp.exp(log_a_jk)

    delta_j = numpyro.sample("delta_j", dist.Normal(0.0, 0.75).expand((J,)).to_event(1))
    alpha_jk = numpyro.sample("alpha_jk", dist.Normal(0.0, 2.0).expand((J, K)).to_event(2))
    log_lambda_j = numpyro.sample("log_lambda_j", dist.Normal(0.0, 0.70).expand((J,)).to_event(1))
    lambda_j = jnp.exp(log_lambda_j)
    zeta_j = numpyro.sample("zeta_j", dist.Normal(0.0, 0.75).expand((J,)).to_event(1))

    beta_j = numpyro.sample("beta_j", dist.Normal(4.0, 1.5).expand((J,)).to_event(1))
    chi = numpyro.sample("chi", dist.HalfNormal(1.0))
    sigma_T = numpyro.sample("sigma_T", dist.HalfNormal(1.0))

    # LKJ(1) prior directly on a 3x3 correlation matrix via its Cholesky factor.
    L_Omega = numpyro.sample("L_Omega", dist.LKJCholesky(dimension=3, concentration=1.0))
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand((N, 3)).to_event(2))
    eta = jnp.matmul(z, jnp.swapaxes(L_Omega, -1, -2))
    theta = eta[:, 0]
    nu = eta[:, 1]
    kappa = eta[:, 2]

    ll_fact = fact_history_loglik(
        R, terminal, theta, kappa,
        a_jk, b_jk, delta_j, alpha_jk, lambda_j, zeta_j,
        Rmax=Rmax, competence_driven=False,
    )
    numpyro.factor("fact_history_loglik", jnp.sum(ll_fact))

    mu_logT = beta_j[None, :] + chi * jnp.log1p(M) - nu[:, None]
    numpyro.factor("duration_loglik", jnp.sum(dist.Normal(mu_logT, sigma_T).log_prob(logT)))


def model_C(data: Mapping[str, jnp.ndarray], Rmax: int) -> None:
    """Misspecified competence-driven continuation model from Simulation 2."""
    R = data["R"]
    terminal = data["terminal"]
    M = data["M"]
    logT = data["logT"]
    N, J, K = R.shape

    b_jk = numpyro.sample("b_jk", dist.Normal(0.0, 2.0).expand((J, K)).to_event(2))
    log_a_jk = numpyro.sample("log_a_jk", dist.Normal(0.0, 0.70).expand((J, K)).to_event(2))
    a_jk = jnp.exp(log_a_jk)
    delta_j = numpyro.sample("delta_j", dist.Normal(0.0, 0.75).expand((J,)).to_event(1))
    alpha_jk = numpyro.sample("alpha_jk", dist.Normal(0.0, 2.0).expand((J, K)).to_event(2))
    log_lambda_j = numpyro.sample("log_lambda_j", dist.Normal(0.0, 0.70).expand((J,)).to_event(1))
    lambda_j = jnp.exp(log_lambda_j)
    zeta_j = numpyro.sample("zeta_j", dist.Normal(0.0, 0.75).expand((J,)).to_event(1))
    beta_j = numpyro.sample("beta_j", dist.Normal(4.0, 1.5).expand((J,)).to_event(1))
    chi = numpyro.sample("chi", dist.HalfNormal(1.0))
    sigma_T = numpyro.sample("sigma_T", dist.HalfNormal(1.0))

    # Model C has only competence and speed; both remain standardized.
    L_Omega = numpyro.sample("L_Omega", dist.LKJCholesky(dimension=2, concentration=1.0))
    z = numpyro.sample("z", dist.Normal(0.0, 1.0).expand((N, 2)).to_event(2))
    eta = jnp.matmul(z, jnp.swapaxes(L_Omega, -1, -2))
    theta = eta[:, 0]
    nu = eta[:, 1]

    ll_fact = fact_history_loglik(
        R, terminal, theta, theta,
        a_jk, b_jk, delta_j, alpha_jk, lambda_j, zeta_j,
        Rmax=Rmax, competence_driven=True,
    )
    numpyro.factor("fact_history_loglik", jnp.sum(ll_fact))

    mu_logT = beta_j[None, :] + chi * jnp.log1p(M) - nu[:, None]
    numpyro.factor("duration_loglik", jnp.sum(dist.Normal(mu_logT, sigma_T).log_prob(logT)))


def model_Z(data: Mapping[str, jnp.ndarray]) -> None:
    """Final-fact 2PL model from Simulation 2."""
    Z = data["Z"]
    N, J, K = Z.shape
    b_jk = numpyro.sample("b_jk", dist.Normal(0.0, 2.0).expand((J, K)).to_event(2))
    log_a_jk = numpyro.sample("log_a_jk", dist.Normal(0.0, 0.70).expand((J, K)).to_event(2))
    a_jk = jnp.exp(log_a_jk)
    theta = numpyro.sample("theta", dist.Normal(0.0, 1.0).expand((N,)).to_event(1))
    logits = a_jk[None, :, :] * (theta[:, None, None] - b_jk[None, :, :])
    numpyro.factor("final_fact_loglik", jnp.sum(dist.Bernoulli(logits=logits).log_prob(Z)))


# -----------------------------------------------------------------------------
# MCMC helpers and diagnostics
# -----------------------------------------------------------------------------
def choose_chain_method(requested: str, num_chains: int) -> str:
    if requested != "auto":
        return requested
    # With CPU host-device splitting, local_device_count should be >= chains.
    # With a single GPU, vectorized chains avoid silently running sequentially.
    return "parallel" if jax.local_device_count() >= num_chains else "vectorized"


def run_mcmc(
    model,
    data_jax: Mapping[str, jnp.ndarray],
    key: jax.Array,
    model_name: str,
    num_warmup: int,
    num_samples: int,
    num_chains: int,
    target_accept: float,
    chain_method: str,
    Rmax: Optional[int] = None,
    progress_bar: bool = False,
) -> Tuple[MCMC, float]:
    init_strategy = init_to_median(num_samples=15)
    if Rmax is None:
        model_for_mcmc = model
    else:
        # Rmax determines the shape of jnp.arange in the likelihood. Keep it
        # static during JAX tracing rather than passing it as a JIT model arg.
        def model_for_mcmc(data):
            return model(data, Rmax)

    kernel = NUTS(
        model_for_mcmc,
        target_accept_prob=target_accept,
        max_tree_depth=10,
        dense_mass=False,
        init_strategy=init_strategy,
    )
    mcmc = MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method=chain_method,
        progress_bar=progress_bar,
        jit_model_args=True,
    )
    t0 = time.perf_counter()
    mcmc.run(key, data_jax)
    elapsed = time.perf_counter() - t0
    print(f"[{model_name}] MCMC finished in {elapsed/60.0:.2f} min")
    return mcmc, elapsed


def mcmc_diagnostics(mcmc: MCMC, prefix: str) -> Dict[str, float]:
    chain_samples = mcmc.get_samples(group_by_chain=True)
    # Diagnostics include the high-dimensional non-centered z site because it is
    # part of the posterior; this is slower than checking only global parameters
    # but matches the stated convergence requirement.
    summ = numpyro_summary(chain_samples, group_by_chain=True)
    max_rhat = -np.inf
    min_ess = np.inf
    for stats in summ.values():
        rh = np.asarray(stats["r_hat"], dtype=float)
        ne = np.asarray(stats["n_eff"], dtype=float)
        if rh.size:
            max_rhat = max(max_rhat, float(np.nanmax(rh)))
        if ne.size:
            min_ess = min(min_ess, float(np.nanmin(ne)))
    extra = mcmc.get_extra_fields(group_by_chain=True)
    divergences = int(np.asarray(extra.get("diverging", np.array([]))).sum())
    return {
        f"{prefix}_max_rhat": float(max_rhat),
        f"{prefix}_min_ess": float(min_ess),
        f"{prefix}_divergences": float(divergences),
        f"{prefix}_convergence_flag": float((max_rhat >= 1.01) or (divergences > 0)),
    }


def posterior_eta(samples: Mapping[str, np.ndarray]) -> np.ndarray:
    z = np.asarray(samples["z"])
    L = np.asarray(samples["L_Omega"])
    # eta_s,n,d = z_s,n,* @ L_s,d,*^T
    return np.einsum("snd,sed->sne", z, L)


def posterior_omega(samples: Mapping[str, np.ndarray]) -> np.ndarray:
    L = np.asarray(samples["L_Omega"])
    return np.einsum("sik,sjk->sij", L, L)


def to_numpy_samples(mcmc: MCMC) -> Dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=False).items()}


# -----------------------------------------------------------------------------
# Model-specific recovery/evaluation
# -----------------------------------------------------------------------------
def evaluate_model_P(samples: Mapping[str, np.ndarray], data: Mapping[str, np.ndarray]) -> Dict[str, float]:
    true = data["true"]
    eta = posterior_eta(samples)
    theta_s, nu_s, kappa_s = eta[:, :, 0], eta[:, :, 1], eta[:, :, 2]
    out: Dict[str, float] = {}
    out.update(latent_score_metrics(theta_s, data["theta_true"], "P_theta"))
    out.update(latent_score_metrics(nu_s, data["nu_true"], "P_nu"))
    out.update(latent_score_metrics(kappa_s, data["kappa_true"], "P_kappa"))

    # Structural/task parameter recovery.
    mappings = [
        ("b_jk", true["b_jk"]),
        ("log_a_jk", true["log_a_jk"]),
        ("delta_j", true["delta_j"]),
        ("alpha_jk", true["alpha_jk"]),
        ("log_lambda_j", true["log_lambda_j"]),
        ("zeta_j", true["zeta_j"]),
        ("beta_j", true["beta_j"]),
        ("chi", true["chi"]),
        ("sigma_T", true["sigma_T"]),
    ]
    for name, truth in mappings:
        out.update(recovery_metrics(np.asarray(samples[name]), np.asarray(truth), f"P_{name}"))
    # Also report the scientifically interpreted positive-scale parameters,
    # not only their log-parameterizations used for stable sampling.
    out.update(recovery_metrics(np.exp(np.asarray(samples["log_a_jk"])), true["a_jk"], "P_a_jk"))
    out.update(recovery_metrics(np.exp(np.asarray(samples["log_lambda_j"])), true["lambda_j"], "P_lambda_j"))

    omega_s = posterior_omega(samples)
    for (a, b, label) in [(0, 1, "rho_theta_nu"), (0, 2, "rho_theta_kappa"), (1, 2, "rho_nu_kappa")]:
        out.update(recovery_metrics(omega_s[:, a, b], np.array(OMEGA2[a, b]), f"P_{label}"))

    theta_hat = theta_s.mean(axis=0)
    kappa_hat = kappa_s.mean(axis=0)
    out.update(top20_classification(theta_hat, data["theta_true"], "P_high_competence"))
    out.update(profile_recovery(theta_hat, kappa_hat, data["theta_true"], data["kappa_true"]))

    persistent_expert = (data["theta_true"] > 0.5) & (data["kappa_true"] > 0.5)
    out["P_theta_bias_persistent_experts"] = (
        float(np.mean(theta_hat[persistent_expert] - data["theta_true"][persistent_expert]))
        if np.any(persistent_expert) else float("nan")
    )

    M_i = np.asarray(data["M"]).sum(axis=1)
    top_attempt = M_i >= np.quantile(M_i, 0.80)
    out["P_kappa_bias_top20_attempt_volume"] = float(np.mean(kappa_hat[top_attempt] - data["kappa_true"][top_attempt]))
    out["P_theta_error_corr_total_attempts"] = safe_corr(theta_hat - data["theta_true"], M_i)
    return out


def evaluate_model_C(samples: Mapping[str, np.ndarray], data: Mapping[str, np.ndarray]) -> Dict[str, float]:
    eta = posterior_eta(samples)
    theta_s, nu_s = eta[:, :, 0], eta[:, :, 1]
    out: Dict[str, float] = {}
    out.update(latent_score_metrics(theta_s, data["theta_true"], "C_theta"))
    out.update(latent_score_metrics(nu_s, data["nu_true"], "C_nu"))
    theta_hat = theta_s.mean(axis=0)
    out.update(top20_classification(theta_hat, data["theta_true"], "C_high_competence"))
    persistent_expert = (data["theta_true"] > 0.5) & (data["kappa_true"] > 0.5)
    out["C_theta_bias_persistent_experts"] = (
        float(np.mean(theta_hat[persistent_expert] - data["theta_true"][persistent_expert]))
        if np.any(persistent_expert) else float("nan")
    )
    M_i = np.asarray(data["M"]).sum(axis=1)
    out["C_theta_error_corr_total_attempts"] = safe_corr(theta_hat - data["theta_true"], M_i)
    return out


def evaluate_model_Z(samples: Mapping[str, np.ndarray], data: Mapping[str, np.ndarray]) -> Dict[str, float]:
    theta_s = np.asarray(samples["theta"])
    out = latent_score_metrics(theta_s, data["theta_true"], "Z_theta")
    theta_hat = theta_s.mean(axis=0)
    out.update(top20_classification(theta_hat, data["theta_true"], "Z_high_competence"))
    persistent_expert = (data["theta_true"] > 0.5) & (data["kappa_true"] > 0.5)
    out["Z_theta_bias_persistent_experts"] = (
        float(np.mean(theta_hat[persistent_expert] - data["theta_true"][persistent_expert]))
        if np.any(persistent_expert) else float("nan")
    )
    M_i = np.asarray(data["M"]).sum(axis=1)
    out["Z_theta_error_corr_total_attempts"] = safe_corr(theta_hat - data["theta_true"], M_i)
    return out


# -----------------------------------------------------------------------------
# Posterior predictive simulation
# -----------------------------------------------------------------------------
def _posterior_indices(rng: np.random.Generator, n_samples: int, n_draws: int) -> np.ndarray:
    n = min(n_samples, n_draws)
    return rng.choice(n_samples, size=n, replace=False)


def posterior_predictive_P(
    rng: np.random.Generator,
    samples: Mapping[str, np.ndarray],
    Rmax: int,
    n_draws: int,
) -> Dict[str, np.ndarray]:
    eta = posterior_eta(samples)
    ids = _posterior_indices(rng, eta.shape[0], n_draws)
    N = eta.shape[1]
    J, K = samples["b_jk"].shape[1:]
    Md = np.empty((len(ids), N, J), dtype=np.int16)
    Sd = np.empty((len(ids), N, J), dtype=np.int8)
    Qd = np.empty((len(ids), N, J), dtype=float)
    logTd = np.empty((len(ids), N, J), dtype=float)

    for dd, s in enumerate(ids):
        a = np.exp(samples["log_a_jk"][s])
        lam = np.exp(samples["log_lambda_j"][s])
        hsim = simulate_histories_vectorized(
            rng,
            eta[s, :, 0], eta[s, :, 2],
            a, samples["b_jk"][s], samples["delta_j"][s],
            samples["alpha_jk"][s], lam, samples["zeta_j"][s],
            Rmax=Rmax, return_event_arrays=False,
        )
        Md[dd], Sd[dd], Qd[dd] = hsim["M"], hsim["S"], hsim["Q"]
        mu = samples["beta_j"][s][None, :] + samples["chi"][s] * np.log1p(Md[dd]) - eta[s, :, 1][:, None]
        logTd[dd] = mu + samples["sigma_T"][s] * rng.normal(size=(N, J))
    return {"M": Md, "S": Sd, "Q": Qd, "logT": logTd}


def posterior_predictive_C(
    rng: np.random.Generator,
    samples: Mapping[str, np.ndarray],
    Rmax: int,
    n_draws: int,
) -> Dict[str, np.ndarray]:
    eta = posterior_eta(samples)
    ids = _posterior_indices(rng, eta.shape[0], n_draws)
    N = eta.shape[1]
    J, K = samples["b_jk"].shape[1:]
    Md = np.empty((len(ids), N, J), dtype=np.int16)
    Sd = np.empty((len(ids), N, J), dtype=np.int8)
    Qd = np.empty((len(ids), N, J), dtype=float)
    logTd = np.empty((len(ids), N, J), dtype=float)

    for dd, s in enumerate(ids):
        theta = eta[s, :, 0]
        a = np.exp(samples["log_a_jk"][s])
        lam = np.exp(samples["log_lambda_j"][s])
        # Reuse the simulator by passing kappa=-theta, because the simulator uses
        # alpha + lambda*kappa; this gives alpha - lambda*theta exactly.
        hsim = simulate_histories_vectorized(
            rng,
            theta, -theta,
            a, samples["b_jk"][s], samples["delta_j"][s],
            samples["alpha_jk"][s], lam, samples["zeta_j"][s],
            Rmax=Rmax, return_event_arrays=False,
        )
        Md[dd], Sd[dd], Qd[dd] = hsim["M"], hsim["S"], hsim["Q"]
        mu = samples["beta_j"][s][None, :] + samples["chi"][s] * np.log1p(Md[dd]) - eta[s, :, 1][:, None]
        logTd[dd] = mu + samples["sigma_T"][s] * rng.normal(size=(N, J))
    return {"M": Md, "S": Sd, "Q": Qd, "logT": logTd}


def posterior_predictive_Z(
    rng: np.random.Generator,
    samples: Mapping[str, np.ndarray],
    n_draws: int,
) -> Dict[str, np.ndarray]:
    ids = _posterior_indices(rng, samples["theta"].shape[0], n_draws)
    N = samples["theta"].shape[1]
    J, K = samples["b_jk"].shape[1:]
    Sd = np.empty((len(ids), N, J), dtype=np.int8)
    Qd = np.empty((len(ids), N, J), dtype=float)
    for dd, s in enumerate(ids):
        theta = samples["theta"][s]
        a = np.exp(samples["log_a_jk"][s])
        b = samples["b_jk"][s]
        p = expit_np(a[None, :, :] * (theta[:, None, None] - b[None, :, :]))
        Z = (rng.random(size=(N, J, K)) < p).astype(np.int8)
        Sd[dd] = Z.sum(axis=2)
        Qd[dd] = Sd[dd] / float(K)
    return {"S": Sd, "Q": Qd}


def duration_predictive_metrics(pred: Mapping[str, np.ndarray], data: Mapping[str, np.ndarray], prefix: str) -> Dict[str, float]:
    if "logT" not in pred:
        return {}
    draws = np.asarray(pred["logT"])
    obs = np.asarray(data["logT"])
    mean = draws.mean(axis=0)
    lo, hi = quantile_ci(draws, axis=0, level=0.95)
    return {
        f"{prefix}_logT_rmse": rmse(mean, obs),
        f"{prefix}_logT_mae": mae(mean, obs),
        f"{prefix}_logT_predictive_coverage95": float(np.mean((obs >= lo) & (obs <= hi))),
    }


# -----------------------------------------------------------------------------
# Eventual completion probability after q initial failures
# -----------------------------------------------------------------------------
def eventual_completion_probability_np(
    theta: np.ndarray,
    kappa: np.ndarray,
    a_jk: np.ndarray,
    b_jk: np.ndarray,
    delta_j: np.ndarray,
    alpha_jk: np.ndarray,
    lambda_j: np.ndarray,
    zeta_j: np.ndarray,
    Rmax: int,
    q_failures: int,
    competence_driven: bool = False,
) -> float:
    """
    Population-average P(eventual fact success | the fact has reached the risk
    set after q initial failures).  Reaching that risk set means that the first
    q attempts failed and the player continued after each failure.

    The averaging is correctly weighted by the model-implied probability of
    reaching the q-failure risk set; it is therefore not an unweighted average
    over persons who would rarely survive q failures. The horizon is truncated
    at the administrative cap Rmax, exactly as in the simulation DGP.
    """
    if not (0 <= q_failures < Rmax):
        raise ValueError("q_failures must be between 0 and Rmax-1")
    N = len(theta)
    J, K = a_jk.shape

    # Probability that each person-task-fact reaches attempt q+1 after exactly
    # q failed-and-continued attempts.
    reach = np.ones((N, J, K), dtype=float)
    for rr in range(q_failures):
        h = expit_np(
            a_jk[None, :, :] * (theta[:, None, None] - b_jk[None, :, :])
            + delta_j[None, :, None] * rr
        )
        if competence_driven:
            c = expit_np(
                alpha_jk[None, :, :]
                - lambda_j[None, :, None] * theta[:, None, None]
                + zeta_j[None, :, None] * rr
            )
        else:
            c = expit_np(
                alpha_jk[None, :, :]
                + lambda_j[None, :, None] * kappa[:, None, None]
                + zeta_j[None, :, None] * rr
            )
        reach *= (1.0 - h) * c

    # Conditional eventual-success probability from attempt q+1 onward for each
    # latent person-task-fact combination.
    surv = np.ones((N, J, K), dtype=float)
    p_success = np.zeros_like(surv)
    for rr in range(q_failures, Rmax):
        h = expit_np(
            a_jk[None, :, :] * (theta[:, None, None] - b_jk[None, :, :])
            + delta_j[None, :, None] * rr
        )
        p_success += surv * h
        if rr == Rmax - 1:
            break
        if competence_driven:
            c = expit_np(
                alpha_jk[None, :, :]
                - lambda_j[None, :, None] * theta[:, None, None]
                + zeta_j[None, :, None] * rr
            )
        else:
            c = expit_np(
                alpha_jk[None, :, :]
                + lambda_j[None, :, None] * kappa[:, None, None]
                + zeta_j[None, :, None] * rr
            )
        surv *= (1.0 - h) * c

    denom = float(np.sum(reach))
    if denom <= EPS:
        return float("nan")
    return float(np.sum(reach * p_success) / denom)


def evaluate_eventual_probabilities_P(samples: Mapping[str, np.ndarray], data: Mapping[str, np.ndarray], n_draws: int, rng: np.random.Generator) -> Dict[str, float]:
    eta = posterior_eta(samples)
    ids = _posterior_indices(rng, eta.shape[0], n_draws)
    true = data["true"]
    out: Dict[str, float] = {}
    for q in (1, 2, 3):
        # Use the actual configured administrative cap, stored by the padded Y array.
        Rmax = data["Y"].shape[-1] if "Y" in data else int(np.max(data["R"]))
        true_p = eventual_completion_probability_np(
            data["theta_true"], data["kappa_true"],
            true["a_jk"], true["b_jk"], true["delta_j"], true["alpha_jk"],
            true["lambda_j"], true["zeta_j"],
            Rmax=Rmax, q_failures=q, competence_driven=False,
        )
        vals = []
        for s in ids:
            vals.append(eventual_completion_probability_np(
                eta[s, :, 0], eta[s, :, 2],
                np.exp(samples["log_a_jk"][s]), samples["b_jk"][s], samples["delta_j"][s],
                samples["alpha_jk"][s], np.exp(samples["log_lambda_j"][s]), samples["zeta_j"][s],
                Rmax=Rmax, q_failures=q, competence_driven=False,
            ))
        out[f"P_eventual_after_{q}_fail_true"] = true_p
        out[f"P_eventual_after_{q}_fail_post_mean"] = float(np.mean(vals))
        out[f"P_eventual_after_{q}_fail_abs_error"] = float(abs(np.mean(vals) - true_p))
    return out


def evaluate_eventual_probabilities_C(samples: Mapping[str, np.ndarray], data: Mapping[str, np.ndarray], n_draws: int, rng: np.random.Generator) -> Dict[str, float]:
    eta = posterior_eta(samples)
    ids = _posterior_indices(rng, eta.shape[0], n_draws)
    true = data["true"]
    Rmax = data["Y"].shape[-1] if "Y" in data else int(np.max(data["R"]))
    out: Dict[str, float] = {}
    for q in (1, 2, 3):
        true_p = eventual_completion_probability_np(
            data["theta_true"], data["kappa_true"],
            true["a_jk"], true["b_jk"], true["delta_j"], true["alpha_jk"],
            true["lambda_j"], true["zeta_j"], Rmax, q, False,
        )
        vals = []
        for s in ids:
            theta = eta[s, :, 0]
            vals.append(eventual_completion_probability_np(
                theta, -theta,
                np.exp(samples["log_a_jk"][s]), samples["b_jk"][s], samples["delta_j"][s],
                samples["alpha_jk"][s], np.exp(samples["log_lambda_j"][s]), samples["zeta_j"][s],
                Rmax, q, True,
            ))
        out[f"C_eventual_after_{q}_fail_true"] = true_p
        out[f"C_eventual_after_{q}_fail_post_mean"] = float(np.mean(vals))
        out[f"C_eventual_after_{q}_fail_abs_error"] = float(abs(np.mean(vals) - true_p))
    return out


# -----------------------------------------------------------------------------
# One complete Monte Carlo replication
# -----------------------------------------------------------------------------
def prepare_jax_data(data: Mapping[str, np.ndarray]) -> Dict[str, jnp.ndarray]:
    return {
        "R": jnp.asarray(data["R"], dtype=jnp.int16),
        "terminal": jnp.asarray(data["terminal"], dtype=jnp.int8),
        "M": jnp.asarray(data["M"], dtype=jnp.float32),
        "logT": jnp.asarray(data["logT"]),
        "Z": jnp.asarray(data["Z"], dtype=jnp.float32),
    }


def run_one_replication(
    rep: int,
    base_seed: int,
    N: int,
    J: int,
    K: int,
    Rmax: int,
    num_warmup: int,
    num_samples: int,
    num_chains: int,
    target_accept: float,
    ppc_draws: int,
    chain_method: str,
    models: Sequence[str],
    progress_bar: bool,
) -> Dict[str, float]:
    seed = base_seed + 10007 * rep
    print("\n" + "=" * 80)
    print(f"Simulation 2 replication {rep + 1}; data seed={seed}")
    print("=" * 80)
    data = generate_simulation2_data(seed, N=N, J=J, K=K, Rmax=Rmax)
    data_jax = prepare_jax_data(data)

    metrics: Dict[str, float] = {
        "replication": float(rep + 1),
        "seed": float(seed),
        "N": float(N), "J": float(J), "K": float(K), "Rmax": float(Rmax),
        "observed_mean_attempts_per_task": float(np.mean(data["M"])),
        "observed_mean_completed_facts": float(np.mean(data["S"])),
        "observed_mean_Q": float(np.mean(data["Q"])),
        "observed_success_fact_rate": float(np.mean(data["Z"])),
    }

    fitted: Dict[str, Dict[str, np.ndarray]] = {}
    model_times: Dict[str, float] = {}

    keys = random.split(random.PRNGKey(seed + 99991), 3)
    model_to_key = {"P": keys[0], "C": keys[1], "Z": keys[2]}

    if "P" in models:
        mcmcP, elapsed = run_mcmc(
            model_P, data_jax, model_to_key["P"], "P",
            num_warmup, num_samples, num_chains, target_accept,
            chain_method, Rmax=Rmax, progress_bar=progress_bar,
        )
        model_times["P"] = elapsed
        metrics.update(mcmc_diagnostics(mcmcP, "P"))
        postP = to_numpy_samples(mcmcP)
        fitted["P"] = postP
        metrics.update(evaluate_model_P(postP, data))

    if "C" in models:
        mcmcC, elapsed = run_mcmc(
            model_C, data_jax, model_to_key["C"], "C",
            num_warmup, num_samples, num_chains, target_accept,
            chain_method, Rmax=Rmax, progress_bar=progress_bar,
        )
        model_times["C"] = elapsed
        metrics.update(mcmc_diagnostics(mcmcC, "C"))
        postC = to_numpy_samples(mcmcC)
        fitted["C"] = postC
        metrics.update(evaluate_model_C(postC, data))

    if "Z" in models:
        mcmcZ, elapsed = run_mcmc(
            model_Z, data_jax, model_to_key["Z"], "Z",
            num_warmup, num_samples, num_chains, target_accept,
            chain_method, Rmax=None, progress_bar=progress_bar,
        )
        model_times["Z"] = elapsed
        metrics.update(mcmc_diagnostics(mcmcZ, "Z"))
        postZ = to_numpy_samples(mcmcZ)
        fitted["Z"] = postZ
        metrics.update(evaluate_model_Z(postZ, data))

    # Direct model contrasts central to Simulation 2.
    if "P" in fitted:
        etaP = posterior_eta(fitted["P"])
        thetaP = etaP[:, :, 0].mean(axis=0)
        if "C" in fitted:
            etaC = posterior_eta(fitted["C"])
            thetaC = etaC[:, :, 0].mean(axis=0)
            metrics["C_vs_P_theta_spearman"] = spearman_corr(thetaC, thetaP)
            metrics["C_vs_P_mean_abs_percentile_rank_shift"] = percentile_rank_shift(thetaC, thetaP)
        if "Z" in fitted:
            thetaZ = fitted["Z"]["theta"].mean(axis=0)
            metrics["Z_vs_P_theta_spearman"] = spearman_corr(thetaZ, thetaP)
            metrics["Z_vs_P_mean_abs_percentile_rank_shift"] = percentile_rank_shift(thetaZ, thetaP)

    # Posterior predictive checks use a subset of retained draws only; posterior
    # estimation itself always uses all requested draws.
    ppc_rng = np.random.default_rng(seed + 777771)
    if "P" in fitted:
        predP = posterior_predictive_P(ppc_rng, fitted["P"], Rmax, ppc_draws)
        metrics.update(posterior_predictive_metrics(predP, data, "P_ppc"))
        metrics.update(duration_predictive_metrics(predP, data, "P_ppc"))
        metrics.update(evaluate_eventual_probabilities_P(fitted["P"], data, min(ppc_draws, 30), ppc_rng))
        # Posterior-predictive recovery of the ability--persistence compensation
        # pattern: persistent strugglers can complete more facts than equally
        # low-competence, low-persistence strugglers.
        prof_true = profile_code(data["theta_true"], data["kappa_true"])
        idx_ps, idx_lps = prof_true == 3, prof_true == 4
        if np.any(idx_ps) and np.any(idx_lps):
            q_person_draw = predP["Q"].mean(axis=2)  # draw x person
            diff_draw = q_person_draw[:, idx_ps].mean(axis=1) - q_person_draw[:, idx_lps].mean(axis=1)
            metrics["P_ppc_Q_compensation_difference_mean"] = float(np.mean(diff_draw))
            metrics["P_ppc_Q_compensation_difference_sd"] = float(np.std(diff_draw, ddof=1)) if len(diff_draw) > 1 else 0.0
    if "C" in fitted:
        predC = posterior_predictive_C(ppc_rng, fitted["C"], Rmax, ppc_draws)
        metrics.update(posterior_predictive_metrics(predC, data, "C_ppc"))
        metrics.update(duration_predictive_metrics(predC, data, "C_ppc"))
        metrics.update(evaluate_eventual_probabilities_C(fitted["C"], data, min(ppc_draws, 30), ppc_rng))
    if "Z" in fitted:
        predZ = posterior_predictive_Z(ppc_rng, fitted["Z"], ppc_draws)
        metrics.update(posterior_predictive_metrics(predZ, data, "Z_ppc"))

    for m, sec in model_times.items():
        metrics[f"{m}_runtime_seconds"] = float(sec)

    # Substantive ability-persistence compensation contrast in the generated data.
    true_profile = profile_code(data["theta_true"], data["kappa_true"])
    ps = true_profile == 3
    ls = true_profile == 4
    q_person = np.asarray(data["Q"]).mean(axis=1)
    metrics["true_Q_persistent_strugglers"] = float(np.mean(q_person[ps])) if np.any(ps) else float("nan")
    metrics["true_Q_low_persistence_strugglers"] = float(np.mean(q_person[ls])) if np.any(ls) else float("nan")
    metrics["true_Q_compensation_difference_PS_minus_LPS"] = (
        float(np.mean(q_person[ps]) - np.mean(q_person[ls])) if np.any(ps) and np.any(ls) else float("nan")
    )

    return metrics


# -----------------------------------------------------------------------------
# CSV/checkpoint handling
# -----------------------------------------------------------------------------
def append_row_csv(path: Path, row: Mapping[str, float]) -> None:
    """Append a row while allowing columns to expand across later replications."""
    rows: List[Dict[str, str]] = []
    fieldnames: List[str] = []
    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            rows = [dict(r) for r in reader]
    for k in row.keys():
        if k not in fieldnames:
            fieldnames.append(k)
    rows.append({k: ("" if (isinstance(v, float) and np.isnan(v)) else str(v)) for k, v in row.items()})
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_numeric_csv(path: Path) -> List[Dict[str, float]]:
    if not path.exists():
        return []
    out: List[Dict[str, float]] = []
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d: Dict[str, float] = {}
            for k, v in row.items():
                if v is None or v == "":
                    d[k] = float("nan")
                else:
                    try:
                        d[k] = float(v)
                    except ValueError:
                        d[k] = float("nan")
            out.append(d)
    return out


def write_summary_csv(per_rep_path: Path, summary_path: Path) -> None:
    rows = read_numeric_csv(per_rep_path)
    if not rows:
        return
    keys = sorted(set().union(*(r.keys() for r in rows)))
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "n", "mean", "sd", "median", "min", "max"])
        writer.writeheader()
        for k in keys:
            if k in {"replication", "seed"}:
                continue
            vals = np.array([r.get(k, np.nan) for r in rows], dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                continue
            writer.writerow({
                "metric": k,
                "n": int(vals.size),
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
                "median": float(np.median(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
            })


# -----------------------------------------------------------------------------
# Command line
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fully Bayesian NumPyro code for Simulation 2.")
    p.add_argument("--replications", type=int, default=PAPER_REPLICATIONS,
                   help=f"Monte Carlo replications; paper design={PAPER_REPLICATIONS}.")
    p.add_argument("--start-rep", type=int, default=0,
                   help="0-based first replication index; useful for resuming/batching.")
    p.add_argument("--seed", type=int, default=20260819)
    p.add_argument("--num-warmup", type=int, default=PAPER_WARMUP)
    p.add_argument("--num-samples", type=int, default=PAPER_SAMPLES)
    p.add_argument("--num-chains", type=int, default=PAPER_CHAINS)
    p.add_argument("--target-accept", type=float, default=PAPER_TARGET_ACCEPT)
    p.add_argument("--ppc-draws", type=int, default=PAPER_PPC_DRAWS)
    p.add_argument("--models", nargs="+", choices=["P", "C", "Z"], default=["P", "C", "Z"])
    p.add_argument("--chain-method", choices=["auto", "parallel", "vectorized", "sequential"], default="auto")
    p.add_argument("--output-dir", type=str, default="simulation2_results")
    p.add_argument("--progress-bar", action="store_true")
    p.add_argument("--x64", action="store_true",
                   help="Enable JAX 64-bit mode; slower but useful as a numerical sensitivity check.")
    p.add_argument("--smoke-test", action="store_true",
                   help="Fast code-flow test only; changes sample size/MCMC and MUST NOT be reported as the paper simulation.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.x64:
        jax.config.update("jax_enable_x64", True)

    # Allows two CPU chains to run on separate host devices. On accelerators,
    # this does not fabricate extra GPU/TPU devices; auto mode can vectorize.
    numpyro.set_host_device_count(max(args.num_chains, 1))

    N, J, K, Rmax = PAPER_N, PAPER_J, PAPER_K, PAPER_RMAX
    reps = args.replications
    warmup = args.num_warmup
    samples = args.num_samples
    chains = args.num_chains
    ppc_draws = args.ppc_draws

    if args.smoke_test:
        warnings.warn(
            "--smoke-test changes the manuscript design and is for installation/code checking only.",
            RuntimeWarning,
        )
        N, J, K, Rmax = 120, 4, 3, 5
        reps = 1
        warmup = 150
        samples = 150
        chains = 1
        ppc_draws = 10

    chain_method = choose_chain_method(args.chain_method, chains)
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    per_rep = outdir / "per_replication_metrics.csv"
    summary_path = outdir / "summary_metrics.csv"
    config_path = outdir / "config.json"

    config = {
        "paper_design": {
            "N": PAPER_N, "J": PAPER_J, "K": PAPER_K, "Rmax": PAPER_RMAX,
            "replications": PAPER_REPLICATIONS,
            "chains": PAPER_CHAINS, "warmup": PAPER_WARMUP,
            "samples_per_chain": PAPER_SAMPLES,
            "target_accept_prob": PAPER_TARGET_ACCEPT,
            "mu_alpha": MU_ALPHA, "mu_delta": MU_DELTA,
            "chi": CHI_TRUE, "sigma_T": SIGMA_T_TRUE,
            "Omega2": OMEGA2.tolist(),
        },
        "actual_run": {
            "N": N, "J": J, "K": K, "Rmax": Rmax,
            "replications": reps, "start_rep": args.start_rep,
            "chains": chains, "warmup": warmup, "samples_per_chain": samples,
            "target_accept_prob": args.target_accept,
            "ppc_draws": ppc_draws, "models": args.models,
            "chain_method": chain_method, "x64": bool(args.x64),
            "smoke_test": bool(args.smoke_test), "seed": args.seed,
            "jax_version": getattr(jax, "__version__", "unknown"),
            "numpyro_version": getattr(numpyro, "__version__", "unknown"),
            "jax_backend": jax.default_backend(),
            "jax_local_device_count": int(jax.local_device_count()),
        },
    }
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(json.dumps(config["actual_run"], indent=2))
    print("True Omega2 eigenvalues:", np.linalg.eigvalsh(OMEGA2))
    if np.min(np.linalg.eigvalsh(OMEGA2)) <= 0:
        raise RuntimeError("OMEGA2 is not positive definite.")

    total_t0 = time.perf_counter()
    for rep in range(args.start_rep, args.start_rep + reps):
        try:
            row = run_one_replication(
                rep=rep,
                base_seed=args.seed,
                N=N, J=J, K=K, Rmax=Rmax,
                num_warmup=warmup, num_samples=samples, num_chains=chains,
                target_accept=args.target_accept, ppc_draws=ppc_draws,
                chain_method=chain_method, models=args.models,
                progress_bar=args.progress_bar,
            )
            append_row_csv(per_rep, row)
            write_summary_csv(per_rep, summary_path)
            print(f"Replication {rep + 1} checkpoint written to {per_rep}")
        except KeyboardInterrupt:
            print("Interrupted by user. Completed replications remain checkpointed.")
            raise
        except Exception as exc:
            # Do not silently discard a failed replication. Record the failure and continue.
            warnings.warn(f"Replication {rep + 1} failed: {exc!r}")
            append_row_csv(per_rep, {
                "replication": float(rep + 1),
                "seed": float(args.seed + 10007 * rep),
                "replication_failed": 1.0,
            })
            write_summary_csv(per_rep, summary_path)

    elapsed = time.perf_counter() - total_t0
    print("\nFinished.")
    print(f"Total wall time: {elapsed/3600.0:.2f} hours")
    print(f"Per-replication metrics: {per_rep.resolve()}")
    print(f"Monte Carlo summary:     {summary_path.resolve()}")
    print(f"Configuration:           {config_path.resolve()}")


if __name__ == "__main__":
    main()
