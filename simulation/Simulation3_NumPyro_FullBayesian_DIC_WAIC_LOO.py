#!/usr/bin/env python
# -*- coding: utf-8 -*-
# 统一层级：任务 j → 事实单元 k → 作答尝试 r（以 manuscript 的设置为准）。
# task/task_key/J 对应任务；item/target_id/fact 对应任务内的评分事实单元。
# fact_id 是提交的证据内容；T_ij 为任务总用时，M_ij 为任务内各事实单元的尝试总量。
"""
Simulation 3: Mechanism-Sensitive Model Evaluation with DIC, WAIC, and PSIS-LOO
Bayesian Attempt--Fact--Task Argumentation Process Model
========================================================

This script implements Simulation 3 exactly as specified in the manuscript:

Default run configuration
------------
N = 1000 players (the manuscript design used N = 600)
J = 10 tasks
K_j = 4 facts per task
R_max = 8 attempts per fact
100 Monte Carlo replications per scenario
2 MCMC chains
1,000 warm-up iterations + 1,000 retained posterior draws per chain
target_accept_prob = 0.90

Scenarios
---------
3A: Full attempt--fact--task mechanism
3B: No attempt-number dynamics: delta_j = zeta_j = 0
3C: Competence-driven continuation: no independent kappa_i^E
3D: No duration--volume effect: chi = 0

Candidate models
----------------
P: Proposed full model
A: No-attempt-dynamics model
C: Competence-driven continuation model
U: Unadjusted-duration model

Observed data used
------------------
Ordered success/failure attempts Y_ijkr, continuation after failure D_ijkr,
fact histories R_ijk, attempt volume M_ij, derived Z_ijk/S_ij/Q_ij,
and task log-duration log(T_ij^A). No unavailable outcome is introduced.

Important implementation choices
--------------------------------
1. Repeated attempts are NOT treated as independent units for WAIC/LOO.
   Pointwise log-likelihood is aggregated at player--task (i,j) blocks.
2. The deterministic summaries Z, S, and Q are NOT added again to the
   likelihood, avoiding double counting.
3. DIC is the conditional DIC from the manuscript and is secondary.
4. LKJ(1) + non-centered z_i implements the standardized latent correlation
   structure with marginal latent means 0 and variances 1.
5. All priors are the same proper weakly informative priors in the manuscript.
6. The full paper design is computationally substantial:
   4 scenarios x 100 replications x 4 candidate models = 1,600 NUTS fits.
   The code is optimized by vectorized likelihoods, JAX JIT, model reuse,
   blockwise information-criterion computation, checkpointing, and resume.
   Use --smoke only to verify installation/code flow; do not report smoke results.

Recommended packages
--------------------
jax, numpyro, numpy, scipy, pandas, arviz OR arviz-stats

Example
-------
# Exact paper design:
python simulation3_numpyro.py --output results_sim3

# One exact-size replication to validate before the full run:
python simulation3_numpyro.py --replications 1 --scenarios 3A --output test_3A

# Fast installation/code smoke test only:
python simulation3_numpyro.py --smoke --output smoke_test
"""

import os
# Avoid grabbing all GPU memory. This must be set before importing JAX.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import gc
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import wasserstein_distance

import jax
import jax.numpy as jnp
from jax import random
from jax.nn import log_sigmoid

import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import summary as numpyro_summary
from numpyro.infer import MCMC, NUTS
from numpyro.infer.initialization import init_to_median


# ============================================================================
# 0. Configuration
# ============================================================================

MODEL_NAMES = ("P", "A", "C", "U")
SCENARIOS = ("3A", "3B", "3C", "3D")
TRUE_MODEL = {"3A": "P", "3B": "A", "3C": "C", "3D": "U"}

# Exact values from Simulation 3.
N_PAPER = 600
N_DEFAULT = 1000
J_PAPER = 10
K_PAPER = 4
RMAX_PAPER = 8
REPLICATIONS_PAPER = 100
WARMUP_PAPER = 1000
SAMPLES_PAPER = 1000
CHAINS_PAPER = 2
TARGET_ACCEPT_PAPER = 0.90

MU_ALPHA = 0.20
MU_DELTA = 0.20
CHI_FULL = 0.40
SIGMA_T_TRUE = 0.35

OMEGA_3 = np.array(
    [[1.00, 0.35, 0.10],
     [0.35, 1.00, -0.30],
     [0.10, -0.30, 1.00]],
    dtype=np.float64,
)
OMEGA_3C = np.array([[1.00, 0.35],
                     [0.35, 1.00]], dtype=np.float64)

# Common generating distributions from Section 1.1.
GEN_LOG_A_MEAN = math.log(1.10)
GEN_LOG_A_SD = 0.20
GEN_B_MEAN = 0.25
GEN_B_SD = 0.65
GEN_LOG_LAMBDA_MEAN = math.log(0.75)
GEN_LOG_LAMBDA_SD = 0.15
GEN_ZETA_MEAN = -0.20
GEN_ZETA_SD = 0.08
GEN_BETA_MEAN = 4.00
GEN_BETA_SD = 0.25
GEN_ALPHA_SD = 0.40
GEN_DELTA_SD = 0.05

# Exact weakly informative priors from Section 1.2.
PRIOR_B_SD = 2.0
PRIOR_LOG_A_SD = 0.70
PRIOR_DELTA_SD = 0.75
PRIOR_ALPHA_SD = 2.0
PRIOR_LOG_LAMBDA_SD = 0.70
PRIOR_ZETA_SD = 0.75
PRIOR_BETA_MEAN = 4.0
PRIOR_BETA_SD = 1.5
PRIOR_CHI_SD = 1.0
PRIOR_SIGMA_T_SD = 1.0
LKJ_CONCENTRATION = 1.0

# Criteria/evaluation settings. These do not change the statistical model.
PSIS_BLOCK_CHUNK = 256
LOGLIK_DRAW_CHUNK = 16
PPC_DRAWS_DEFAULT = 100

# Numerical constants.
EPS = 1.0e-12


# ============================================================================
# 1. Utilities
# ============================================================================

def set_precision(use_x64: bool = True):
    """Enable float64 for stable simulation/parameter recovery when requested."""
    jax.config.update("jax_enable_x64", bool(use_x64))


def sigmoid_np(x):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def bernoulli_logpmf_np(y, logits):
    """Stable Bernoulli log PMF using logits."""
    y = np.asarray(y)
    return np.where(
        y > 0.5,
        -np.logaddexp(0.0, -logits),
        -np.logaddexp(0.0, logits),
    )


def normal_logpdf_np(x, mu, sigma):
    z = (x - mu) / sigma
    return -0.5 * z * z - np.log(sigma) - 0.5 * np.log(2.0 * np.pi)


def rmse(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(np.sqrt(np.mean((x - y) ** 2)))


def mae(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(np.mean(np.abs(x - y)))


def safe_corr(x, y):
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    if x.size < 3 or np.std(x) < EPS or np.std(y) < EPS:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def append_csv(path: Path, rows):
    """Append list[dict] to CSV, preserving a checkpoint after each fit."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    header = not path.exists()
    df.to_csv(path, mode="a", index=False, header=header)


def completed_keys(criteria_path: Path):
    """Return {(scenario, rep, model)} already completed."""
    if not criteria_path.exists():
        return set()
    df = pd.read_csv(criteria_path)
    needed = {"scenario", "replication", "model"}
    if not needed.issubset(df.columns):
        return set()
    return set(zip(df["scenario"].astype(str),
                   df["replication"].astype(int),
                   df["model"].astype(str)))


def finite_min_eigenvalue(matrix):
    return float(np.min(np.linalg.eigvalsh(np.asarray(matrix, dtype=np.float64))))


def choose_draw_indices(n_draws, max_draws):
    if n_draws <= max_draws:
        return np.arange(n_draws, dtype=int)
    return np.linspace(0, n_draws - 1, max_draws, dtype=int)


# ============================================================================
# 2. Data generation: exact Simulation 3 DGP
# ============================================================================

def generate_common_task_parameters(rng, J, K, scenario):
    """Generate task/fact parameters exactly from the manuscript distributions."""
    log_a_jk = rng.normal(GEN_LOG_A_MEAN, GEN_LOG_A_SD, size=(J, K))
    a_jk = np.exp(log_a_jk)
    b_jk = rng.normal(GEN_B_MEAN, GEN_B_SD, size=(J, K))
    log_lambda_j = rng.normal(GEN_LOG_LAMBDA_MEAN, GEN_LOG_LAMBDA_SD, size=J)
    lambda_j = np.exp(log_lambda_j)
    alpha_jk = rng.normal(MU_ALPHA, GEN_ALPHA_SD, size=(J, K))
    beta_j = rng.normal(GEN_BETA_MEAN, GEN_BETA_SD, size=J)

    if scenario == "3B":
        delta_j = np.zeros(J, dtype=np.float64)
        zeta_j = np.zeros(J, dtype=np.float64)
    else:
        delta_j = rng.normal(MU_DELTA, GEN_DELTA_SD, size=J)
        zeta_j = rng.normal(GEN_ZETA_MEAN, GEN_ZETA_SD, size=J)

    chi = 0.0 if scenario == "3D" else CHI_FULL

    return {
        "log_a_jk": log_a_jk,
        "a_jk": a_jk,
        "b_jk": b_jk,
        "log_lambda_j": log_lambda_j,
        "lambda_j": lambda_j,
        "alpha_jk": alpha_jk,
        "delta_j": delta_j,
        "zeta_j": zeta_j,
        "beta_j": beta_j,
        "chi": float(chi),
        "sigma_T": float(SIGMA_T_TRUE),
    }


def generate_latent_traits(rng, N, scenario):
    """
    Generate standardized latent traits.
    Scenario 3C has only theta_i^A and nu_i^A.
    Other scenarios have theta_i^A, nu_i^A, kappa_i^E.
    """
    if scenario == "3C":
        L = np.linalg.cholesky(OMEGA_3C)
        z = rng.normal(size=(N, 2))
        eta = z @ L.T
        return {
            "theta_A": eta[:, 0],
            "nu_A": eta[:, 1],
            "kappa_E": None,
            "Omega": OMEGA_3C.copy(),
        }

    L = np.linalg.cholesky(OMEGA_3)
    z = rng.normal(size=(N, 3))
    eta = z @ L.T
    return {
        "theta_A": eta[:, 0],
        "nu_A": eta[:, 1],
        "kappa_E": eta[:, 2],
        "Omega": OMEGA_3.copy(),
    }


def generate_attempt_histories(rng, N, J, K, Rmax, scenario, truth):
    """
    Generate Y_ijkr and D_ijkr sequentially.

    risk_attempt[i,j,k,r] = 1 iff attempt r is observed / at risk.
    risk_continue[i,j,k,r] = 1 iff a failure occurred and continuation
                              is observed (r < Rmax).
    A failure at r=Rmax is administrative right-censoring; no continuation
    outcome is generated there.
    """
    theta_A = truth["theta_A"]
    kappa_E = truth["kappa_E"]
    a_jk = truth["a_jk"]
    b_jk = truth["b_jk"]
    delta_j = truth["delta_j"]
    alpha_jk = truth["alpha_jk"]
    lambda_j = truth["lambda_j"]
    zeta_j = truth["zeta_j"]

    Y = np.zeros((N, J, K, Rmax), dtype=np.int8)
    D = np.zeros((N, J, K, Rmax), dtype=np.int8)
    risk_attempt = np.zeros((N, J, K, Rmax), dtype=bool)
    risk_continue = np.zeros((N, J, K, Rmax), dtype=bool)

    alive = np.ones((N, J, K), dtype=bool)

    for r in range(Rmax):
        risk_attempt[..., r] = alive

        success_logit = (
            a_jk[None, :, :] *
            (theta_A[:, None, None] - b_jk[None, :, :]) +
            delta_j[None, :, None] * float(r)
        )
        p_success = sigmoid_np(success_logit)
        y_r = rng.binomial(1, p_success).astype(np.int8)
        y_r = np.where(alive, y_r, 0).astype(np.int8)
        Y[..., r] = y_r

        failed = alive & (y_r == 0)

        if r < Rmax - 1:
            risk_continue[..., r] = failed
            if scenario == "3C":
                cont_logit = (
                    alpha_jk[None, :, :] -
                    lambda_j[None, :, None] * theta_A[:, None, None] +
                    zeta_j[None, :, None] * float(r)
                )
            else:
                cont_logit = (
                    alpha_jk[None, :, :] +
                    lambda_j[None, :, None] * kappa_E[:, None, None] +
                    zeta_j[None, :, None] * float(r)
                )
            p_continue = sigmoid_np(cont_logit)
            d_r = rng.binomial(1, p_continue).astype(np.int8)
            d_r = np.where(failed, d_r, 0).astype(np.int8)
            D[..., r] = d_r
            alive = failed & (d_r == 1)
        else:
            # Administrative right-censoring after a last-attempt failure.
            alive = np.zeros_like(alive)

    R_ijk = risk_attempt.sum(axis=-1).astype(np.int16)
    Z_ijk = (Y.sum(axis=-1) > 0).astype(np.int8)
    M_ij = R_ijk.sum(axis=-1).astype(np.int16)
    S_ij = Z_ijk.sum(axis=-1).astype(np.int8)
    Q_ij = S_ij.astype(np.float64) / float(K)

    return {
        "Y": Y,
        "D": D,
        "risk_attempt": risk_attempt,
        "risk_continue": risk_continue,
        "R_ijk": R_ijk,
        "Z_ijk": Z_ijk,
        "M_ij": M_ij,
        "S_ij": S_ij,
        "Q_ij": Q_ij,
    }


def generate_dataset(seed, scenario, N=N_DEFAULT, J=J_PAPER,
                     K=K_PAPER, Rmax=RMAX_PAPER):
    """Generate one full Monte Carlo dataset for one Simulation-3 scenario."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")

    rng = np.random.default_rng(seed)
    task = generate_common_task_parameters(rng, J, K, scenario)
    latent = generate_latent_traits(rng, N, scenario)

    truth = {**task, **latent}
    attempts = generate_attempt_histories(rng, N, J, K, Rmax, scenario, truth)

    M_ij = attempts["M_ij"].astype(np.float64)
    mu_logT = (
        task["beta_j"][None, :] +
        task["chi"] * np.log1p(M_ij) -
        latent["nu_A"][:, None]
    )
    logT_ij = rng.normal(mu_logT, task["sigma_T"])
    T_ij = np.exp(logT_ij)

    data = {
        "Y": attempts["Y"],
        "D": attempts["D"],
        "risk_attempt": attempts["risk_attempt"],
        "risk_continue": attempts["risk_continue"],
        "R_ijk": attempts["R_ijk"],
        "Z_ijk": attempts["Z_ijk"],
        "M_ij": attempts["M_ij"],
        "S_ij": attempts["S_ij"],
        "Q_ij": attempts["Q_ij"],
        "logT_ij": logT_ij,
        "T_ij": T_ij,
        "N": N, "J": J, "K": K, "Rmax": Rmax,
    }
    return data, truth


# ============================================================================
# 3. NumPyro candidate models
# ============================================================================

def make_numpyro_model(model_name):
    """
    Static model factory so each candidate is separately JIT-compiled.

    P: full 3-trait, free delta/zeta/chi.
    A: full 3-trait, delta=zeta=0, free chi.
    C: 2-trait theta/nu, continuation = alpha - lambda*theta + zeta*r.
    U: full 3-trait, free delta/zeta, chi=0.
    """
    if model_name not in MODEL_NAMES:
        raise ValueError(model_name)

    latent_dim = 2 if model_name == "C" else 3
    free_dynamics = model_name != "A"
    free_chi = model_name != "U"

    def model(data):
        Y = data["Y"]
        D = data["D"]
        risk_attempt = data["risk_attempt"]
        risk_continue = data["risk_continue"]
        M_ij = data["M_ij"]
        logT_ij = data["logT_ij"]

        N, J, K, Rmax = Y.shape
        r_index = jnp.arange(Rmax, dtype=logT_ij.dtype)

        # Weakly informative priors exactly as in the manuscript.
        log_a_jk = numpyro.sample(
            "log_a_jk",
            dist.Normal(0.0, PRIOR_LOG_A_SD).expand((J, K)).to_event(2),
        )
        b_jk = numpyro.sample(
            "b_jk",
            dist.Normal(0.0, PRIOR_B_SD).expand((J, K)).to_event(2),
        )
        alpha_jk = numpyro.sample(
            "alpha_jk",
            dist.Normal(0.0, PRIOR_ALPHA_SD).expand((J, K)).to_event(2),
        )
        log_lambda_j = numpyro.sample(
            "log_lambda_j",
            dist.Normal(0.0, PRIOR_LOG_LAMBDA_SD).expand((J,)).to_event(1),
        )
        beta_j = numpyro.sample(
            "beta_j",
            dist.Normal(PRIOR_BETA_MEAN, PRIOR_BETA_SD).expand((J,)).to_event(1),
        )

        if free_dynamics:
            delta_j = numpyro.sample(
                "delta_j",
                dist.Normal(0.0, PRIOR_DELTA_SD).expand((J,)).to_event(1),
            )
            zeta_j = numpyro.sample(
                "zeta_j",
                dist.Normal(0.0, PRIOR_ZETA_SD).expand((J,)).to_event(1),
            )
        else:
            delta_j = jnp.zeros((J,), dtype=logT_ij.dtype)
            zeta_j = jnp.zeros((J,), dtype=logT_ij.dtype)

        if free_chi:
            chi = numpyro.sample("chi", dist.HalfNormal(PRIOR_CHI_SD))
        else:
            chi = jnp.asarray(0.0, dtype=logT_ij.dtype)

        sigma_T = numpyro.sample("sigma_T", dist.HalfNormal(PRIOR_SIGMA_T_SD))

        # Standardized latent structure:
        # Omega ~ LKJ(1), z_i ~ N(0,I), eta_i = L_Omega z_i.
        L_Omega = numpyro.sample(
            "L_Omega",
            dist.LKJCholesky(latent_dim, concentration=LKJ_CONCENTRATION),
        )
        z_i = numpyro.sample(
            "z_i",
            dist.Normal(0.0, 1.0).expand((N, latent_dim)).to_event(2),
        )
        eta_i = jnp.matmul(z_i, jnp.swapaxes(L_Omega, -1, -2))
        theta_A = eta_i[:, 0]
        nu_A = eta_i[:, 1]
        if latent_dim == 3:
            kappa_E = eta_i[:, 2]

        a_jk = jnp.exp(log_a_jk)
        lambda_j = jnp.exp(log_lambda_j)

        # Success hazard.
        success_logits = (
            a_jk[None, :, :, None] *
            (theta_A[:, None, None, None] - b_jk[None, :, :, None]) +
            delta_j[None, :, None, None] * r_index[None, None, None, :]
        )
        ll_success = (
            Y * log_sigmoid(success_logits) +
            (1.0 - Y) * log_sigmoid(-success_logits)
        )
        ll_success = jnp.where(risk_attempt, ll_success, 0.0)

        # Continuation hazard, observed only after a non-final failure.
        if model_name == "C":
            continue_logits = (
                alpha_jk[None, :, :, None] -
                lambda_j[None, :, None, None] *
                theta_A[:, None, None, None] +
                zeta_j[None, :, None, None] * r_index[None, None, None, :]
            )
        else:
            continue_logits = (
                alpha_jk[None, :, :, None] +
                lambda_j[None, :, None, None] *
                kappa_E[:, None, None, None] +
                zeta_j[None, :, None, None] * r_index[None, None, None, :]
            )

        ll_continue = (
            D * log_sigmoid(continue_logits) +
            (1.0 - D) * log_sigmoid(-continue_logits)
        )
        ll_continue = jnp.where(risk_continue, ll_continue, 0.0)

        # Task duration conditional on observed attempt volume.
        mu_logT = (
            beta_j[None, :] +
            chi * jnp.log1p(M_ij) -
            nu_A[:, None]
        )
        ll_time = dist.Normal(mu_logT, sigma_T).log_prob(logT_ij)

        # Scalar factors are much faster than thousands of individual sample sites.
        numpyro.factor("attempt_history_ll", jnp.sum(ll_success) + jnp.sum(ll_continue))
        numpyro.factor("duration_ll", jnp.sum(ll_time))

    return model


def to_jax_data(data, dtype=jnp.float64):
    """Only arrays entering the likelihood are transferred to JAX."""
    return {
        "Y": jnp.asarray(data["Y"], dtype=dtype),
        "D": jnp.asarray(data["D"], dtype=dtype),
        "risk_attempt": jnp.asarray(data["risk_attempt"], dtype=bool),
        "risk_continue": jnp.asarray(data["risk_continue"], dtype=bool),
        "M_ij": jnp.asarray(data["M_ij"], dtype=dtype),
        "logT_ij": jnp.asarray(data["logT_ij"], dtype=dtype),
    }


def build_mcmc_engine(model_name, warmup, samples, chains, target_accept,
                      chain_method="vectorized", progress_bar=False):
    model = make_numpyro_model(model_name)
    kernel = NUTS(
        model,
        target_accept_prob=target_accept,
        dense_mass=False,
        init_strategy=init_to_median(num_samples=15),
    )
    return MCMC(
        kernel,
        num_warmup=warmup,
        num_samples=samples,
        num_chains=chains,
        chain_method=chain_method,
        progress_bar=progress_bar,
        jit_model_args=True,
    )


# ============================================================================
# 4. Posterior decoding and diagnostics
# ============================================================================

def decode_posterior_samples(samples_flat, model_name):
    """
    Transform unconstrained/log-scale posterior samples into the symbols used
    in the manuscript. First dimension is posterior draw.
    """
    L = np.asarray(samples_flat["L_Omega"])
    z = np.asarray(samples_flat["z_i"])
    eta = np.einsum("snd,sde->sne", z, np.swapaxes(L, 1, 2))

    out = {
        "theta_A": eta[:, :, 0],
        "nu_A": eta[:, :, 1],
        "a_jk": np.exp(np.asarray(samples_flat["log_a_jk"])),
        "b_jk": np.asarray(samples_flat["b_jk"]),
        "alpha_jk": np.asarray(samples_flat["alpha_jk"]),
        "lambda_j": np.exp(np.asarray(samples_flat["log_lambda_j"])),
        "beta_j": np.asarray(samples_flat["beta_j"]),
        "sigma_T": np.asarray(samples_flat["sigma_T"]),
        "L_Omega": L,
    }

    if model_name == "C":
        out["kappa_E"] = None
    else:
        out["kappa_E"] = eta[:, :, 2]

    n_draws = L.shape[0]
    J = out["beta_j"].shape[1]

    if model_name == "A":
        out["delta_j"] = np.zeros((n_draws, J), dtype=np.float64)
        out["zeta_j"] = np.zeros((n_draws, J), dtype=np.float64)
    else:
        out["delta_j"] = np.asarray(samples_flat["delta_j"])
        out["zeta_j"] = np.asarray(samples_flat["zeta_j"])

    if model_name == "U":
        out["chi"] = np.zeros((n_draws,), dtype=np.float64)
    else:
        out["chi"] = np.asarray(samples_flat["chi"])

    Omega = np.einsum("sij,skj->sik", L, L)
    out["Omega"] = Omega
    return out


def mcmc_diagnostics(mcmc):
    chain_samples = mcmc.get_samples(group_by_chain=True)
    try:
        summ = numpyro_summary(chain_samples, group_by_chain=True)
        max_rhat = -np.inf
        min_ess = np.inf
        for _, val in summ.items():
            if "r_hat" in val:
                arr = np.asarray(val["r_hat"], dtype=np.float64)
                if np.any(np.isfinite(arr)):
                    max_rhat = max(max_rhat, float(np.nanmax(arr)))
            if "n_eff" in val:
                arr = np.asarray(val["n_eff"], dtype=np.float64)
                if np.any(np.isfinite(arr)):
                    min_ess = min(min_ess, float(np.nanmin(arr)))
        if not np.isfinite(max_rhat):
            max_rhat = np.nan
        if not np.isfinite(min_ess):
            min_ess = np.nan
    except Exception as exc:
        warnings.warn(f"Could not compute full R-hat/ESS summary: {exc}")
        max_rhat, min_ess = np.nan, np.nan

    try:
        extra = mcmc.get_extra_fields(group_by_chain=True)
        divergences = int(np.asarray(extra.get("diverging", 0)).sum())
    except Exception:
        divergences = -1

    return {
        "max_rhat": max_rhat,
        "min_ess": min_ess,
        "divergences": divergences,
    }


# ============================================================================
# 5. Player--task block log-likelihood
# ============================================================================

def block_loglikelihood(decoded, data, model_name, draw_chunk=LOGLIK_DRAW_CHUNK):
    """
    Return ll[s, i, j], where each point is an entire player--task block.

    This exactly follows the manuscript:
        ell_ij = sum_k ell_ijk + log p(T_ij | M_ij, nu_i, Psi)
    and does NOT add Z/S/Q again.
    """
    Y = data["Y"].astype(np.float64)
    D = data["D"].astype(np.float64)
    risk_a = data["risk_attempt"]
    risk_c = data["risk_continue"]
    logT = data["logT_ij"].astype(np.float64)
    M = data["M_ij"].astype(np.float64)

    N, J, K, Rmax = Y.shape
    r = np.arange(Rmax, dtype=np.float64)
    S = decoded["theta_A"].shape[0]
    result = np.empty((S, N, J), dtype=np.float64)

    for start in range(0, S, draw_chunk):
        stop = min(S, start + draw_chunk)
        sl = slice(start, stop)

        theta = decoded["theta_A"][sl]                # B,N
        nu = decoded["nu_A"][sl]                      # B,N
        a = decoded["a_jk"][sl]                       # B,J,K
        b = decoded["b_jk"][sl]                       # B,J,K
        delta = decoded["delta_j"][sl]                # B,J
        alpha = decoded["alpha_jk"][sl]               # B,J,K
        lamb = decoded["lambda_j"][sl]                # B,J
        zeta = decoded["zeta_j"][sl]                  # B,J
        beta = decoded["beta_j"][sl]                  # B,J
        chi = decoded["chi"][sl]                      # B
        sigma = decoded["sigma_T"][sl]                # B

        success_logits = (
            a[:, None, :, :, None] *
            (theta[:, :, None, None, None] - b[:, None, :, :, None]) +
            delta[:, None, :, None, None] * r[None, None, None, None, :]
        )
        ll_y = bernoulli_logpmf_np(
            Y[None, ...], success_logits
        )
        ll_y = np.where(risk_a[None, ...], ll_y, 0.0)

        if model_name == "C":
            continue_logits = (
                alpha[:, None, :, :, None] -
                lamb[:, None, :, None, None] *
                theta[:, :, None, None, None] +
                zeta[:, None, :, None, None] * r[None, None, None, None, :]
            )
        else:
            kappa = decoded["kappa_E"][sl]
            continue_logits = (
                alpha[:, None, :, :, None] +
                lamb[:, None, :, None, None] *
                kappa[:, :, None, None, None] +
                zeta[:, None, :, None, None] * r[None, None, None, None, :]
            )
        ll_d = bernoulli_logpmf_np(
            D[None, ...], continue_logits
        )
        ll_d = np.where(risk_c[None, ...], ll_d, 0.0)

        ll_history = ll_y.sum(axis=(3, 4)) + ll_d.sum(axis=(3, 4))  # B,N,J

        muT = (
            beta[:, None, :] +
            chi[:, None, None] * np.log1p(M)[None, :, :] -
            nu[:, :, None]
        )
        ll_time = normal_logpdf_np(
            logT[None, :, :], muT, sigma[:, None, None]
        )
        result[sl] = ll_history + ll_time

    return result


def posterior_mean_decoded(decoded):
    """Posterior mean on likelihood-relevant, interpretable parameter scales."""
    out = {}
    for key, value in decoded.items():
        if key in ("L_Omega", "Omega"):
            continue
        if value is None:
            out[key] = None
        else:
            out[key] = np.mean(value, axis=0, keepdims=True)
    return out


# ============================================================================
# 6. DIC, WAIC, PSIS-LOO
# ============================================================================

def psislw_compat(log_weights, r_eff=1.0):
    """
    Compatibility wrapper:
    - modern split ArviZ: arviz_stats.base.array.array_stats.psislw(..., r_eff=)
    - classic ArviZ: arviz.psislw(..., reff=)
    Returns normalized smoothed log weights and Pareto-k.
    """
    try:
        from arviz_stats.base.array import array_stats
        lw, k = array_stats.psislw(
            np.asarray(log_weights, dtype=np.float64),
            r_eff=float(r_eff),
            axis=-1,
        )
        return np.asarray(lw), np.asarray(k)
    except Exception:
        import arviz as az
        if not hasattr(az, "psislw"):
            raise RuntimeError(
                "PSIS backend unavailable. Install either modern 'arviz-stats' "
                "or a classic ArviZ version exposing arviz.psislw."
            )
        lw, k = az.psislw(
            np.asarray(log_weights, dtype=np.float64),
            reff=float(r_eff),
        )
        return np.asarray(lw), np.asarray(k)


def information_criteria(ll_block, ll_at_posterior_mean, r_eff=1.0,
                         psis_chunk=PSIS_BLOCK_CHUNK):
    """
    ll_block shape: [posterior_draw, player, task].
    DIC is conditional DIC; WAIC and PSIS-LOO use player--task blocks.
    """
    S = ll_block.shape[0]
    ll = ll_block.reshape(S, -1)

    # Conditional DIC.
    dev_draw = -2.0 * ll.sum(axis=1)
    D_bar = float(np.mean(dev_draw))
    D_hat = float(-2.0 * np.sum(ll_at_posterior_mean))
    p_D = D_bar - D_hat
    DIC = D_bar + p_D

    # WAIC.
    lppd_i = logsumexp(ll, axis=0) - math.log(S)
    vars_i = np.var(ll, axis=0, ddof=1)
    lppd = float(np.sum(lppd_i))
    p_WAIC = float(np.sum(vars_i))
    WAIC = float(-2.0 * (lppd - p_WAIC))

    # PSIS-LOO. Process observations in blocks to limit peak RAM.
    n_obs = ll.shape[1]
    elpd_loo = 0.0
    pareto_k = np.empty(n_obs, dtype=np.float64)

    for start in range(0, n_obs, psis_chunk):
        stop = min(n_obs, start + psis_chunk)
        ll_chunk = ll[:, start:stop].T  # obs x draws
        raw_log_weights = -ll_chunk
        smooth_lw, k = psislw_compat(raw_log_weights, r_eff=r_eff)
        # psislw returns log weights normalized along posterior draws.
        loo_i = logsumexp(ll_chunk + smooth_lw, axis=-1)
        elpd_loo += float(np.sum(loo_i))
        pareto_k[start:stop] = np.asarray(k)

    LOOIC = float(-2.0 * elpd_loo)

    return {
        "D_bar": D_bar,
        "D_hat": D_hat,
        "p_D": float(p_D),
        "DIC": float(DIC),
        "lppd": lppd,
        "p_WAIC": p_WAIC,
        "WAIC": WAIC,
        "elpd_LOO": float(elpd_loo),
        "LOOIC": LOOIC,
        "pareto_k_max": float(np.max(pareto_k)),
        "pareto_k_prop_gt_0_7": float(np.mean(pareto_k > 0.7)),
        "pareto_k_prop_gt_1_0": float(np.mean(pareto_k > 1.0)),
    }


# ============================================================================
# 7. Parameter-recovery metrics
# ============================================================================

def recovery_row(draws, true_value, parameter, scenario, replication, model,
                 include_corr=False):
    """Aggregate bias/RMSE/coverage over all scalar elements of a parameter."""
    draws = np.asarray(draws, dtype=np.float64)
    true_value = np.asarray(true_value, dtype=np.float64)
    post_mean = np.mean(draws, axis=0)
    lo = np.quantile(draws, 0.025, axis=0)
    hi = np.quantile(draws, 0.975, axis=0)
    diff = post_mean - true_value

    row = {
        "scenario": scenario,
        "replication": replication,
        "model": model,
        "parameter": parameter,
        "bias": float(np.mean(diff)),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "mae": float(np.mean(np.abs(diff))),
        "coverage95": float(np.mean((lo <= true_value) & (true_value <= hi))),
        "mean_interval_width": float(np.mean(hi - lo)),
        "n_elements": int(np.size(true_value)),
    }
    if include_corr:
        row["score_correlation"] = safe_corr(post_mean, true_value)
    else:
        row["score_correlation"] = np.nan
    return row


def fixed_recovery_row(value, true_value, parameter, scenario, replication, model):
    diff = np.asarray(value) - np.asarray(true_value)
    return {
        "scenario": scenario,
        "replication": replication,
        "model": model,
        "parameter": parameter,
        "bias": float(np.mean(diff)),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "mae": float(np.mean(np.abs(diff))),
        "coverage95": np.nan,
        "mean_interval_width": 0.0,
        "n_elements": int(np.size(true_value)),
        "score_correlation": np.nan,
    }


def parameter_recovery(decoded, truth, scenario, replication, model):
    rows = []
    # Common parameters.
    rows.append(recovery_row(decoded["a_jk"], truth["a_jk"], "a_jk",
                             scenario, replication, model))
    rows.append(recovery_row(decoded["b_jk"], truth["b_jk"], "b_jk",
                             scenario, replication, model))
    rows.append(recovery_row(decoded["alpha_jk"], truth["alpha_jk"], "alpha_jk",
                             scenario, replication, model))
    rows.append(recovery_row(decoded["lambda_j"], truth["lambda_j"], "lambda_j",
                             scenario, replication, model))
    rows.append(recovery_row(decoded["beta_j"], truth["beta_j"], "beta_j",
                             scenario, replication, model))
    rows.append(recovery_row(decoded["sigma_T"], truth["sigma_T"], "sigma_T",
                             scenario, replication, model))

    # Dynamics.
    if model == "A":
        rows.append(fixed_recovery_row(
            np.zeros_like(truth["delta_j"]), truth["delta_j"], "delta_j",
            scenario, replication, model))
        rows.append(fixed_recovery_row(
            np.zeros_like(truth["zeta_j"]), truth["zeta_j"], "zeta_j",
            scenario, replication, model))
    else:
        rows.append(recovery_row(decoded["delta_j"], truth["delta_j"], "delta_j",
                                 scenario, replication, model))
        rows.append(recovery_row(decoded["zeta_j"], truth["zeta_j"], "zeta_j",
                                 scenario, replication, model))

    # Duration-volume mechanism.
    if model == "U":
        rows.append(fixed_recovery_row(
            0.0, truth["chi"], "chi", scenario, replication, model))
    else:
        rows.append(recovery_row(decoded["chi"], truth["chi"], "chi",
                                 scenario, replication, model))

    # Person scores that exist in the DGP.
    rows.append(recovery_row(decoded["theta_A"], truth["theta_A"], "theta_i^A",
                             scenario, replication, model, include_corr=True))
    rows.append(recovery_row(decoded["nu_A"], truth["nu_A"], "nu_i^A",
                             scenario, replication, model, include_corr=True))
    if truth["kappa_E"] is not None and decoded["kappa_E"] is not None:
        rows.append(recovery_row(decoded["kappa_E"], truth["kappa_E"], "kappa_i^E",
                                 scenario, replication, model, include_corr=True))

    # Latent correlations.
    Omega_draw = decoded["Omega"]
    rows.append(recovery_row(Omega_draw[:, 0, 1], truth["Omega"][0, 1],
                             "rho_theta_nu", scenario, replication, model))
    if truth["Omega"].shape[0] == 3 and Omega_draw.shape[1] == 3:
        rows.append(recovery_row(Omega_draw[:, 0, 2], truth["Omega"][0, 2],
                                 "rho_theta_kappa", scenario, replication, model))
        rows.append(recovery_row(Omega_draw[:, 1, 2], truth["Omega"][1, 2],
                                 "rho_nu_kappa", scenario, replication, model))

    return rows


# ============================================================================
# 8. Simulation-2-style substantive diagnostics inside Simulation 3A/3B/3D
# ============================================================================

def classification_metrics(true_positive, predicted_positive):
    true_positive = np.asarray(true_positive, dtype=bool)
    predicted_positive = np.asarray(predicted_positive, dtype=bool)
    tp = np.sum(true_positive & predicted_positive)
    tn = np.sum((~true_positive) & (~predicted_positive))
    fp = np.sum((~true_positive) & predicted_positive)
    fn = np.sum(true_positive & (~predicted_positive))
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    acc = (tp + tn) / max(true_positive.size, 1)
    return float(sens), float(spec), float(acc)


def behavioral_diagnostics(decoded, truth, data, scenario, replication, model):
    """
    These diagnostics do not alter Simulation 3.
    They additionally verify the Simulation-2 substantive purpose whenever
    a true persistence trait exists: persistent experts should not be
    mechanically penalized on competence.
    """
    rows = []
    theta_true = truth["theta_A"]
    theta_hat = decoded["theta_A"].mean(axis=0)
    kappa_true = truth["kappa_E"]

    # High-competence classification: true top 20% vs posterior-mean top 20%.
    tcut = np.quantile(theta_true, 0.80)
    hcut = np.quantile(theta_hat, 0.80)
    sens, spec, acc = classification_metrics(theta_true >= tcut, theta_hat >= hcut)
    rows.append({
        "scenario": scenario, "replication": replication, "model": model,
        "diagnostic": "high_competence_top20",
        "value1": sens, "value2": spec, "value3": acc,
        "description": "sensitivity,specificity,accuracy",
    })

    if kappa_true is None:
        return rows

    persistent_expert = (theta_true > 0.5) & (kappa_true > 0.5)
    efficient_expert = (theta_true > 0.5) & (kappa_true < -0.5)
    persistent_struggler = (theta_true < -0.5) & (kappa_true > 0.5)
    lowpersist_struggler = (theta_true < -0.5) & (kappa_true < -0.5)

    for label, mask in [
        ("persistent_expert_theta_bias", persistent_expert),
        ("efficient_expert_theta_bias", efficient_expert),
        ("persistent_struggler_theta_bias", persistent_struggler),
        ("lowpersist_struggler_theta_bias", lowpersist_struggler),
    ]:
        value = float(np.mean(theta_hat[mask] - theta_true[mask])) if np.any(mask) else np.nan
        rows.append({
            "scenario": scenario, "replication": replication, "model": model,
            "diagnostic": label,
            "value1": value, "value2": float(np.sum(mask)), "value3": np.nan,
            "description": "conditional theta bias, group n",
        })

    # High-attempt-volume conditional bias in persistence.
    if decoded["kappa_E"] is not None:
        kappa_hat = decoded["kappa_E"].mean(axis=0)
        M_i = data["M_ij"].mean(axis=1)
        high_M = M_i >= np.quantile(M_i, 0.80)
        rows.append({
            "scenario": scenario, "replication": replication, "model": model,
            "diagnostic": "kappa_bias_high_attempt_quintile",
            "value1": float(np.mean(kappa_hat[high_M] - kappa_true[high_M])),
            "value2": float(np.sum(high_M)), "value3": np.nan,
            "description": "conditional kappa bias, group n",
        })

        # Four behavioral-region recovery using the same thresholds as Simulation 2.
        pred_regions = {
            "efficient_expert": (theta_hat > 0.5) & (kappa_hat < -0.5),
            "persistent_expert": (theta_hat > 0.5) & (kappa_hat > 0.5),
            "persistent_struggler": (theta_hat < -0.5) & (kappa_hat > 0.5),
            "lowpersist_struggler": (theta_hat < -0.5) & (kappa_hat < -0.5),
        }
        true_regions = {
            "efficient_expert": efficient_expert,
            "persistent_expert": persistent_expert,
            "persistent_struggler": persistent_struggler,
            "lowpersist_struggler": lowpersist_struggler,
        }
        for name in true_regions:
            mask = true_regions[name]
            recovery = (
                float(np.mean(pred_regions[name][mask])) if np.any(mask) else np.nan
            )
            rows.append({
                "scenario": scenario, "replication": replication, "model": model,
                "diagnostic": f"profile_recovery_{name}",
                "value1": recovery, "value2": float(np.sum(mask)), "value3": np.nan,
                "description": "recovery among true profile members, group n",
            })
    return rows


# ============================================================================
# 9. Posterior predictive checks from the observed process variables
# ============================================================================

def calibration_ece(prob, outcome, n_bins=10):
    prob = np.asarray(prob).ravel()
    outcome = np.asarray(outcome).ravel()
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ids = np.minimum(np.digitize(prob, bins[1:-1], right=False), n_bins - 1)
    ece = 0.0
    n = len(prob)
    for b in range(n_bins):
        m = ids == b
        if np.any(m):
            ece += (np.sum(m) / n) * abs(np.mean(prob[m]) - np.mean(outcome[m]))
    return float(ece)


def posterior_predictive_metrics(decoded, data, model_name, scenario,
                                 replication, max_draws=PPC_DRAWS_DEFAULT,
                                 seed=0):
    """
    Efficient analytic/semi-analytic PPC.

    For each posterior draw, success/continuation hazards yield exact:
      P(eventual fact completion), E(R_ijk), PMF(R_ijk).
    This avoids expensive nested simulation while still checking the same
    observed/deterministically reconstructed quantities.
    """
    S_all = decoded["theta_A"].shape[0]
    idx = choose_draw_indices(S_all, max_draws)

    N, J, K, Rmax = data["Y"].shape
    rvals = np.arange(Rmax, dtype=np.float64)

    pZ_sum = np.zeros((N, J, K), dtype=np.float64)
    ER_sum = np.zeros((N, J, K), dtype=np.float64)
    pmf_R_sum = np.zeros(Rmax, dtype=np.float64)
    pred_success_num = np.zeros(Rmax, dtype=np.float64)
    pred_success_den = np.zeros(Rmax, dtype=np.float64)

    muT_draws = np.empty((len(idx), N, J), dtype=np.float64)
    sigma_draws = np.empty(len(idx), dtype=np.float64)
    # Pooled posterior-predictive first/second moments of M_ij.
    # Conditional on a draw/person/task, the K fact histories are independent,
    # so Var(M_ij) is the sum of the K Var(R_ijk).
    M_pp_mean_accum = 0.0
    M_pp_second_accum = 0.0
    M_pp_count = 0

    for q, s in enumerate(idx):
        theta = decoded["theta_A"][s]
        nu = decoded["nu_A"][s]
        a = decoded["a_jk"][s]
        b = decoded["b_jk"][s]
        delta = decoded["delta_j"][s]
        alpha = decoded["alpha_jk"][s]
        lamb = decoded["lambda_j"][s]
        zeta = decoded["zeta_j"][s]
        beta = decoded["beta_j"][s]
        chi = float(decoded["chi"][s])
        sigma = float(decoded["sigma_T"][s])

        success_logits = (
            a[None, :, :, None] *
            (theta[:, None, None, None] - b[None, :, :, None]) +
            delta[None, :, None, None] * rvals[None, None, None, :]
        )
        h = sigmoid_np(success_logits)

        if model_name == "C":
            cont_logits = (
                alpha[None, :, :, None] -
                lamb[None, :, None, None] * theta[:, None, None, None] +
                zeta[None, :, None, None] * rvals[None, None, None, :]
            )
        else:
            kappa = decoded["kappa_E"][s]
            cont_logits = (
                alpha[None, :, :, None] +
                lamb[None, :, None, None] * kappa[:, None, None, None] +
                zeta[None, :, None, None] * rvals[None, None, None, :]
            )
        c = sigmoid_np(cont_logits)

        reach = np.ones((N, J, K), dtype=np.float64)
        pZ = np.zeros((N, J, K), dtype=np.float64)
        ER = np.zeros((N, J, K), dtype=np.float64)
        pmf_R = np.zeros((N, J, K, Rmax), dtype=np.float64)

        for r in range(Rmax):
            ER += reach
            p_success = reach * h[..., r]
            pZ += p_success

            pred_success_num[r] += np.sum(p_success)
            pred_success_den[r] += np.sum(reach)

            if r < Rmax - 1:
                p_stop = reach * (1.0 - h[..., r]) * (1.0 - c[..., r])
                pmf_R[..., r] = p_success + p_stop
                reach = reach * (1.0 - h[..., r]) * c[..., r]
            else:
                # Anyone reaching Rmax has R=Rmax, whether success or censored failure.
                pmf_R[..., r] = reach

        pZ_sum += pZ
        ER_sum += ER
        pmf_R_sum += pmf_R.mean(axis=(0, 1, 2))

        # Exact first two predictive moments of task-level attempt volume M.
        support_R = np.arange(1, Rmax + 1, dtype=np.float64)
        ER2 = np.sum(
            pmf_R * (support_R[None, None, None, :] ** 2), axis=-1
        )
        VarR = np.maximum(ER2 - ER ** 2, 0.0)
        mean_M_draw = ER.sum(axis=2)
        var_M_draw = VarR.sum(axis=2)
        M_pp_mean_accum += float(np.sum(mean_M_draw))
        M_pp_second_accum += float(np.sum(var_M_draw + mean_M_draw ** 2))
        M_pp_count += mean_M_draw.size

        muT_draws[q] = (
            beta[None, :] +
            chi * np.log1p(data["M_ij"].astype(np.float64)) -
            nu[:, None]
        )
        sigma_draws[q] = sigma

    d = float(len(idx))
    pZ_hat = pZ_sum / d
    ER_hat = ER_sum / d
    pmf_R_hat = pmf_R_sum / d
    pmf_R_hat = pmf_R_hat / np.sum(pmf_R_hat)

    S_hat = pZ_hat.sum(axis=2)
    Q_hat = S_hat / float(K)
    M_hat = ER_hat.sum(axis=2)

    # Observed R distribution.
    obs_R = data["R_ijk"].ravel()
    support = np.arange(1, Rmax + 1, dtype=np.float64)
    obs_counts = np.array([(obs_R == v).sum() for v in support], dtype=np.float64)
    obs_weights = obs_counts / np.sum(obs_counts)
    R_wdist = wasserstein_distance(
        support, support, u_weights=obs_weights, v_weights=pmf_R_hat
    )

    # Attempt-specific success rates.
    obs_rate = np.zeros(Rmax, dtype=np.float64)
    pred_rate = np.zeros(Rmax, dtype=np.float64)
    for r in range(Rmax):
        denom = np.sum(data["risk_attempt"][..., r])
        obs_rate[r] = (
            np.sum(data["Y"][..., r] * data["risk_attempt"][..., r]) / denom
            if denom > 0 else np.nan
        )
        pred_rate[r] = (
            pred_success_num[r] / pred_success_den[r]
            if pred_success_den[r] > 0 else np.nan
        )
    success_rate_mae = float(np.nanmean(np.abs(obs_rate - pred_rate)))
    success_rate_maxae = float(np.nanmax(np.abs(obs_rate - pred_rate)))

    # Duration predictive checks.
    muT_mean = muT_draws.mean(axis=0)
    duration_rmse = rmse(muT_mean, data["logT_ij"])
    rng = np.random.default_rng(seed)
    pred_logT = (
        muT_draws +
        sigma_draws[:, None, None] *
        rng.normal(size=muT_draws.shape)
    )
    loT = np.quantile(pred_logT, 0.025, axis=0)
    hiT = np.quantile(pred_logT, 0.975, axis=0)
    duration_cov = float(np.mean(
        (loT <= data["logT_ij"]) & (data["logT_ij"] <= hiT)
    ))

    rows = [{
        "scenario": scenario,
        "replication": replication,
        "model": model_name,
        "S_rmse": rmse(S_hat, data["S_ij"]),
        "S_mae": mae(S_hat, data["S_ij"]),
        "Q_rmse": rmse(Q_hat, data["Q_ij"]),
        "Q_mae": mae(Q_hat, data["Q_ij"]),
        "Q_calibration_ECE": calibration_ece(pZ_hat, data["Z_ijk"], n_bins=10),
        "M_rmse": rmse(M_hat, data["M_ij"]),
        "M_mae": mae(M_hat, data["M_ij"]),
        "M_mean_error": float(
            (M_pp_mean_accum / max(M_pp_count, 1)) - np.mean(data["M_ij"])
        ),
        "M_sd_error": float(
            np.sqrt(max(
                M_pp_second_accum / max(M_pp_count, 1) -
                (M_pp_mean_accum / max(M_pp_count, 1)) ** 2,
                0.0,
            )) - np.std(data["M_ij"])
        ),
        "R_wasserstein": float(R_wdist),
        "attempt_success_rate_MAE": success_rate_mae,
        "attempt_success_rate_maxAE": success_rate_maxae,
        "log_duration_RMSE": duration_rmse,
        "log_duration_coverage95": duration_cov,
    }]

    # Add R PMF and attempt-specific rate details as compact JSON strings.
    rows[0]["pred_R_pmf"] = json.dumps(pmf_R_hat.tolist())
    rows[0]["obs_R_pmf"] = json.dumps(obs_weights.tolist())
    rows[0]["pred_success_rate_by_attempt"] = json.dumps(pred_rate.tolist())
    rows[0]["obs_success_rate_by_attempt"] = json.dumps(obs_rate.tolist())
    return rows


# ============================================================================
# 10. One model fit
# ============================================================================

def fit_one_model(mcmc_engine, model_name, data, truth, scenario, replication,
                  rng_key, ppc_draws, psis_reff=1.0, show_summary=False):
    jdata = to_jax_data(data, dtype=jnp.float64)

    start = time.time()
    mcmc_engine.run(
        rng_key,
        jdata,
        extra_fields=("diverging",),
    )
    elapsed = time.time() - start

    diagnostics = mcmc_diagnostics(mcmc_engine)
    samples_flat = mcmc_engine.get_samples(group_by_chain=False)
    decoded = decode_posterior_samples(samples_flat, model_name)

    # Pointwise player--task log likelihood.
    ll_block = block_loglikelihood(decoded, data, model_name)

    # Conditional DIC at posterior mean of likelihood-relevant parameters.
    mean_decoded = posterior_mean_decoded(decoded)
    ll_mean = block_loglikelihood(
        mean_decoded, data, model_name, draw_chunk=1
    )[0]

    criteria = information_criteria(
        ll_block, ll_mean, r_eff=psis_reff
    )
    criteria.update({
        "scenario": scenario,
        "replication": replication,
        "model": model_name,
        "true_model": TRUE_MODEL[scenario],
        "elapsed_seconds": float(elapsed),
        **diagnostics,
    })

    recovery = parameter_recovery(
        decoded, truth, scenario, replication, model_name
    )
    behavioral = behavioral_diagnostics(
        decoded, truth, data, scenario, replication, model_name
    )
    ppc = posterior_predictive_metrics(
        decoded, data, model_name, scenario, replication,
        max_draws=ppc_draws,
        seed=10_000_000 + replication * 101 + ord(model_name),
    )

    if show_summary:
        mcmc_engine.print_summary(exclude_deterministic=False)

    # Free large objects before the next fit.
    del ll_block, decoded, samples_flat
    gc.collect()

    return criteria, recovery, behavioral, ppc


# ============================================================================
# 11. Post-process model-selection deltas and selection frequencies
# ============================================================================

def postprocess_selection(criteria_path: Path, output_dir: Path):
    if not criteria_path.exists():
        return
    df = pd.read_csv(criteria_path)

    # Keep the most recent row if a user intentionally reran the same fit.
    df = df.drop_duplicates(
        subset=["scenario", "replication", "model"], keep="last"
    ).copy()

    df["delta_DIC"] = np.nan
    df["delta_WAIC"] = np.nan
    df["delta_LOOIC"] = np.nan

    for (sc, rep), idx in df.groupby(["scenario", "replication"]).groups.items():
        g = df.loc[idx]
        df.loc[idx, "delta_DIC"] = g["DIC"] - g["DIC"].min()
        df.loc[idx, "delta_WAIC"] = g["WAIC"] - g["WAIC"].min()
        df.loc[idx, "delta_LOOIC"] = g["LOOIC"] - g["LOOIC"].min()

    df.to_csv(output_dir / "criteria_with_deltas.csv", index=False)

    selection_rows = []
    for scenario, gsc in df.groupby("scenario"):
        for crit in ["DIC", "WAIC", "LOOIC"]:
            counts = {m: 0 for m in MODEL_NAMES}
            n_complete = 0
            correct = 0
            for rep, g in gsc.groupby("replication"):
                # Only compare a replication if all requested four models exist.
                if set(g["model"]) != set(MODEL_NAMES):
                    continue
                best_row = g.loc[g[crit].idxmin()]
                best = str(best_row["model"])
                counts[best] += 1
                n_complete += 1
                if best == TRUE_MODEL[scenario]:
                    correct += 1

            for model in MODEL_NAMES:
                selection_rows.append({
                    "scenario": scenario,
                    "criterion": crit,
                    "selected_model": model,
                    "n_selected": counts[model],
                    "selection_frequency": (
                        counts[model] / n_complete if n_complete > 0 else np.nan
                    ),
                    "n_complete_replications": n_complete,
                    "true_model": TRUE_MODEL[scenario],
                    "correct_selection_rate": (
                        correct / n_complete if n_complete > 0 else np.nan
                    ),
                })

    pd.DataFrame(selection_rows).to_csv(
        output_dir / "selection_summary.csv", index=False
    )


# ============================================================================
# 12. Main Monte Carlo driver
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="NumPyro implementation of Simulation 3 (DIC/WAIC/PSIS-LOO)."
    )
    p.add_argument("--output", type=str, default="simulation3_results")
    p.add_argument("--seed", type=int, default=20260819)
    p.add_argument("--scenarios", nargs="+", default=list(SCENARIOS),
                   choices=list(SCENARIOS))
    p.add_argument("--models", nargs="+", default=list(MODEL_NAMES),
                   choices=list(MODEL_NAMES))
    p.add_argument("--replications", type=int, default=REPLICATIONS_PAPER)
    p.add_argument("--warmup", type=int, default=WARMUP_PAPER)
    p.add_argument("--samples", type=int, default=SAMPLES_PAPER)
    p.add_argument("--chains", type=int, default=CHAINS_PAPER)
    p.add_argument("--target-accept", type=float, default=TARGET_ACCEPT_PAPER)
    p.add_argument("--ppc-draws", type=int, default=PPC_DRAWS_DEFAULT)
    p.add_argument("--chain-method", type=str, default="vectorized",
                   choices=["sequential", "parallel", "vectorized"])
    p.add_argument("--progress-bar", action="store_true")
    p.add_argument("--show-summary", action="store_true")
    p.add_argument("--float32", action="store_true",
                   help="Use float32 for speed; paper runs should prefer default float64.")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--save-truth", action="store_true")
    p.add_argument("--smoke", action="store_true",
                   help="Small code-flow test only; NOT part of the paper.")
    return p.parse_args()


def save_truth_npz(path: Path, truth, data):
    save = {}
    for k, v in truth.items():
        if v is not None:
            save[f"truth_{k}"] = np.asarray(v)
    for k in ["R_ijk", "Z_ijk", "M_ij", "S_ij", "Q_ij", "logT_ij"]:
        save[f"data_{k}"] = np.asarray(data[k])
    np.savez_compressed(path, **save)


def main():
    args = parse_args()

    if args.smoke:
        # Code-flow/installation test only. Never use these results in the paper.
        N, J, K, Rmax = 60, 4, 2, 4
        replications = 1
        warmup, samples, chains = 100, 100, 1
        scenarios = args.scenarios[:1]
        models = args.models[:2]
        ppc_draws = 25
        print("SMOKE TEST: small dimensions/draw counts; results are NOT scientific.")
    else:
        N, J, K, Rmax = N_DEFAULT, J_PAPER, K_PAPER, RMAX_PAPER
        replications = args.replications
        warmup, samples, chains = args.warmup, args.samples, args.chains
        scenarios = args.scenarios
        models = args.models
        ppc_draws = args.ppc_draws

        if N != N_PAPER:
            print(
                "WARNING: default N=1000 differs from the manuscript "
                "design (N=600)."
            )

    set_precision(use_x64=not args.float32)
    numpyro.enable_validation(False)

    outdir = Path(args.output)
    outdir.mkdir(parents=True, exist_ok=True)

    criteria_path = outdir / "criteria.csv"
    recovery_path = outdir / "parameter_recovery.csv"
    behavior_path = outdir / "behavioral_diagnostics.csv"
    ppc_path = outdir / "posterior_predictive.csv"

    completed = set() if args.no_resume else completed_keys(criteria_path)

    # Record design/configuration.
    config = vars(args).copy()
    config.update({
        "effective_N": N, "effective_J": J, "effective_K": K,
        "effective_Rmax": Rmax, "effective_replications": replications,
        "effective_warmup": warmup, "effective_samples": samples,
        "effective_chains": chains,
        "Omega3_min_eigenvalue": finite_min_eigenvalue(OMEGA_3),
        "Omega3C_min_eigenvalue": finite_min_eigenvalue(OMEGA_3C),
        "jax_version": getattr(jax, "__version__", "unknown"),
        "numpyro_version": getattr(numpyro, "__version__", "unknown"),
        "local_device_count": int(jax.local_device_count()),
    })
    with open(outdir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    print("Simulation 3 configuration:")
    print(json.dumps(config, indent=2))
    print(f"Omega_3 minimum eigenvalue = {finite_min_eigenvalue(OMEGA_3):.4f}")
    print(f"Omega_3C minimum eigenvalue = {finite_min_eigenvalue(OMEGA_3C):.4f}")

    # Build each MCMC engine once. Reusing it avoids Python/JAX setup overhead.
    engines = {
        m: build_mcmc_engine(
            m, warmup=warmup, samples=samples, chains=chains,
            target_accept=args.target_accept,
            chain_method=args.chain_method,
            progress_bar=args.progress_bar,
        )
        for m in models
    }

    total_start = time.time()

    for sc_index, scenario in enumerate(scenarios):
        print(f"\n===== Scenario {scenario} (true model {TRUE_MODEL[scenario]}) =====")

        for rep in range(replications):
            # One deterministic, non-overlapping seed per scenario/replication.
            data_seed = (
                int(args.seed)
                + 1_000_000 * sc_index
                + 10_000 * rep
                + 137
            )
            data, truth = generate_dataset(
                data_seed, scenario, N=N, J=J, K=K, Rmax=Rmax
            )

            if args.save_truth:
                save_truth_npz(
                    outdir / f"truth_{scenario}_rep{rep:03d}.npz",
                    truth, data
                )

            print(
                f"Scenario {scenario}, rep {rep+1}/{replications}: "
                f"mean M={np.mean(data['M_ij']):.2f}, "
                f"mean S={np.mean(data['S_ij']):.2f}, "
                f"mean Q={np.mean(data['Q_ij']):.3f}"
            )

            for m_index, model_name in enumerate(models):
                key_tuple = (scenario, rep, model_name)
                if key_tuple in completed:
                    print(f"  Model {model_name}: already completed; skipping.")
                    continue

                # Independent MCMC key.
                key_seed = (
                    int(args.seed)
                    + 100_000_000
                    + 1_000_000 * sc_index
                    + 10_000 * rep
                    + 101 * m_index
                )
                rng_key = random.PRNGKey(key_seed)

                print(f"  Fitting Model {model_name} ...", flush=True)
                try:
                    criteria, recovery, behavior, ppc = fit_one_model(
                        engines[model_name], model_name,
                        data, truth, scenario, rep, rng_key,
                        ppc_draws=ppc_draws,
                        psis_reff=1.0,
                        show_summary=args.show_summary,
                    )
                except Exception as exc:
                    # Save failure so long runs can be diagnosed and resumed.
                    fail = {
                        "scenario": scenario,
                        "replication": rep,
                        "model": model_name,
                        "error": repr(exc),
                    }
                    append_csv(outdir / "failures.csv", [fail])
                    print(f"  ERROR Model {model_name}: {exc}")
                    # Do not mark it completed.
                    continue

                append_csv(criteria_path, [criteria])
                append_csv(recovery_path, recovery)
                append_csv(behavior_path, behavior)
                append_csv(ppc_path, ppc)

                completed.add(key_tuple)

                print(
                    f"    DIC={criteria['DIC']:.1f}, "
                    f"WAIC={criteria['WAIC']:.1f}, "
                    f"LOOIC={criteria['LOOIC']:.1f}, "
                    f"kmax={criteria['pareto_k_max']:.3f}, "
                    f"Rhat_max={criteria['max_rhat']:.3f}, "
                    f"div={criteria['divergences']}, "
                    f"time={criteria['elapsed_seconds']:.1f}s"
                )

            # Update selection summary after every complete replication.
            postprocess_selection(criteria_path, outdir)

    postprocess_selection(criteria_path, outdir)

    elapsed_total = time.time() - total_start
    print(f"\nFinished requested run in {elapsed_total/3600.0:.2f} hours.")
    print(f"Results directory: {outdir.resolve()}")
    print("Primary files:")
    print("  criteria_with_deltas.csv")
    print("  selection_summary.csv")
    print("  parameter_recovery.csv")
    print("  behavioral_diagnostics.csv")
    print("  posterior_predictive.csv")
    print("  run_config.json")


if __name__ == "__main__":
    main()
