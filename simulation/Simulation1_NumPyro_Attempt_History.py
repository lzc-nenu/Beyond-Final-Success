#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 统一层级：任务 j → 事实单元 k → 作答尝试 r（以 manuscript 的设置为准）。
# task/task_key/J 对应任务；item/target_id/fact 对应任务内的评分事实单元。
# fact_id 是提交的证据内容；T_ij 为任务总用时，M_ij 为任务内各事实单元的尝试总量。
"""
Simulation 1 for the Bayesian Attempt--Fact--Task Argumentation Process Model
=============================================================================

Purpose
-------
This script implements Simulation 1 exactly as specified in the manuscript:
"Why Repeated Attempts Should Not Be Treated as Independent Items."

The default run configuration is:
    N = 1000 players (the manuscript design used N = 600)
    J = 10 tasks (the manuscript design used J = 8)
    K_j = 4 facts per task
    R_max = 8 attempts per fact
    2 x 2 conditions:
        mu_alpha in {-0.60, 0.30}
        mu_delta in {0.00, 0.25}
    chi = 0.40
    100 Monte Carlo replications per condition
    2 NUTS chains, 1000 warm-up + 1000 retained draws per chain
    target_accept_prob = 0.90

Three estimators are fitted:
    Model P: proposed joint attempt-history model
    Model N: naive all-attempt 2PL
    Model F: first-attempt 2PL

The code implements the manuscript's generating distributions, priors,
identification constraints, person/item recovery metrics, conditional-bias
checks, and posterior-predictive checks for attempt-specific success rates,
R_ijk, S_ij, and Q_ij.

IMPORTANT
---------
1. The default command-line settings use N = 1000 and J = 10; N_PAPER and
   J_PAPER preserve the manuscript's published settings for traceability.
2. --smoke-test is ONLY a software check; its output must never be reported as
   a simulation result.
3. For wall-clock efficiency, the four conditions can be run as four separate
   jobs using --condition. Every job writes one JSON file per replication and
   can safely resume after interruption.
4. NumPyro is not bundled with this script. Install NumPyro/JAX in the target
   environment before running.

Example publication runs (four independent jobs):
    python Simulation1_NumPyro_Attempt_History.txt --condition lowA_d0
    python Simulation1_NumPyro_Attempt_History.txt --condition lowA_d25
    python Simulation1_NumPyro_Attempt_History.txt --condition highA_d0
    python Simulation1_NumPyro_Attempt_History.txt --condition highA_d25

Software check:
    python Simulation1_NumPyro_Attempt_History.txt --smoke-test --condition lowA_d0
"""

# -----------------------------------------------------------------------------
# 0. Imports and JAX device setup
# -----------------------------------------------------------------------------
import os

# Give CPU runs two logical devices so two chains can run in parallel when
# possible. This must be set before JAX initializes its backend.
_xla = os.environ.get("XLA_FLAGS", "")
if "--xla_force_host_platform_device_count" not in _xla:
    os.environ["XLA_FLAGS"] = (_xla + " --xla_force_host_platform_device_count=2").strip()

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Dict, Tuple, Any, List

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

try:
    import jax
    import jax.numpy as jnp
    from jax import random
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS
    from numpyro.infer.initialization import init_to_median
    from numpyro.diagnostics import summary as npyro_summary
except Exception as exc:
    raise ImportError(
        "This script requires JAX and NumPyro. Install a compatible NumPyro/JAX "
        "stack in the target environment before running. Original error: " + repr(exc)
    ) from exc

# Float64 is numerically safer for HMC in a latent-variable model. It can be
# switched off from the command line for a faster preliminary run.

# -----------------------------------------------------------------------------
# 1. Fixed manuscript design and generating distributions
# -----------------------------------------------------------------------------
OMEGA_1 = np.array(
    [[1.00, 0.35, 0.00],
     [0.35, 1.00, -0.10],
     [0.00, -0.10, 1.00]],
    dtype=float,
)

CONDITIONS = {
    "lowA_d0":    {"mu_alpha": -0.60, "mu_delta": 0.00},
    "lowA_d25":   {"mu_alpha": -0.60, "mu_delta": 0.25},
    "highA_d0":   {"mu_alpha":  0.30, "mu_delta": 0.00},
    "highA_d25":  {"mu_alpha":  0.30, "mu_delta": 0.25},
}

# Preserve the manuscript setting separately from the executable default.
N_PAPER = 600
N_DEFAULT = 1000
J_PAPER = 8
J_DEFAULT = 10

# Common generating values in the manuscript.
GEN = {
    "log_a_mean": math.log(1.10),
    "log_a_sd": 0.20,
    "b_mean": 0.25,
    "b_sd": 0.65,
    "log_lambda_mean": math.log(0.75),
    "log_lambda_sd": 0.15,
    "zeta_mean": -0.20,
    "zeta_sd": 0.08,
    "beta_mean": 4.00,
    "beta_sd": 0.25,
    "alpha_sd": 0.40,
    "delta_sd": 0.05,
    "sigma_T": 0.35,
    "chi": 0.40,
}

# Weakly informative proper priors exactly matching the manuscript.
PRIOR = {
    "b_sd": 2.0,
    "log_a_sd": 0.70,
    "delta_sd": 0.75,
    "alpha_sd": 2.0,
    "log_lambda_sd": 0.70,
    "zeta_sd": 0.75,
    "beta_mean": 4.0,
    "beta_sd": 1.5,
    "chi_scale": 1.0,
    "sigma_T_scale": 1.0,
    "lkj_concentration": 1.0,
}


def check_identification_constants() -> None:
    """Fail early if the fixed generating correlation matrix is invalid."""
    eig = np.linalg.eigvalsh(OMEGA_1)
    if not np.allclose(np.diag(OMEGA_1), 1.0):
        raise ValueError("OMEGA_1 must have unit diagonal.")
    if eig.min() <= 0:
        raise ValueError("OMEGA_1 must be positive definite.")
    # Manuscript reports approximately 0.636; tolerance allows rounding.
    print(f"OMEGA_1 minimum eigenvalue = {eig.min():.6f}")


# -----------------------------------------------------------------------------
# 2. Data generation
# -----------------------------------------------------------------------------
def generate_simulation1_data(
    seed: int,
    mu_alpha: float,
    mu_delta: float,
    N: int = N_DEFAULT,
    J: int = J_DEFAULT,
    K: int = 4,
    R_max: int = 8,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """
    Generate one Simulation-1 data set.

    Attempt histories are generated with a fixed-size padded representation.
    risk[i,j,k,r] marks that attempt r is actually observed. d_mask marks a
    failed nonterminal attempt for which continuation D is observed. A failure
    at r=R_max is administratively right-censored, exactly as in the manuscript.
    """
    rng = np.random.default_rng(seed)

    # Person traits: (theta_i^A, nu_i^A, kappa_i^E), standardized with unit
    # marginal variances and OMEGA_1 correlation structure.
    eta = rng.multivariate_normal(np.zeros(3), OMEGA_1, size=N)
    theta_A = eta[:, 0]
    nu_A = eta[:, 1]
    kappa_E = eta[:, 2]

    # Task/fact parameters.
    log_a_jk = rng.normal(GEN["log_a_mean"], GEN["log_a_sd"], size=(J, K))
    a_jk = np.exp(log_a_jk)  # a_jk > 0 by construction
    b_jk = rng.normal(GEN["b_mean"], GEN["b_sd"], size=(J, K))

    log_lambda_j = rng.normal(
        GEN["log_lambda_mean"], GEN["log_lambda_sd"], size=J
    )
    lambda_j = np.exp(log_lambda_j)  # lambda_j > 0 by construction
    zeta_j = rng.normal(GEN["zeta_mean"], GEN["zeta_sd"], size=J)
    beta_j = rng.normal(GEN["beta_mean"], GEN["beta_sd"], size=J)
    alpha_jk = rng.normal(mu_alpha, GEN["alpha_sd"], size=(J, K))
    delta_j = rng.normal(mu_delta, GEN["delta_sd"], size=J)
    chi = GEN["chi"]
    sigma_T = GEN["sigma_T"]

    # Padded attempt arrays. r=0 corresponds to manuscript attempt r=1.
    Y = np.zeros((N, J, K, R_max), dtype=np.int8)
    D = np.zeros((N, J, K, R_max), dtype=np.int8)
    risk = np.zeros((N, J, K, R_max), dtype=bool)
    d_mask = np.zeros((N, J, K, R_max), dtype=bool)
    active = np.ones((N, J, K), dtype=bool)

    theta_b = theta_A[:, None, None]
    kappa_b = kappa_E[:, None, None]

    for r0 in range(R_max):
        risk[..., r0] = active

        success_logit = (
            a_jk[None, :, :] * (theta_b - b_jk[None, :, :])
            + delta_j[None, :, None] * float(r0)
        )
        h = expit(success_logit)
        success = (rng.random((N, J, K)) < h) & active
        Y[..., r0] = success.astype(np.int8)

        failed = active & (~success)
        if r0 < R_max - 1:
            continuation_logit = (
                alpha_jk[None, :, :]
                + lambda_j[None, :, None] * kappa_b
                + zeta_j[None, :, None] * float(r0)
            )
            c = expit(continuation_logit)
            continue_attempting = (rng.random((N, J, K)) < c) & failed
            d_mask[..., r0] = failed
            D[..., r0] = continue_attempting.astype(np.int8)
            active = continue_attempting
        else:
            # A failure at the cap is administratively right-censored. There is
            # no D observation at the cap and no voluntary-stop likelihood term.
            active[:] = False

    R_ijk = risk.sum(axis=-1).astype(np.int16)
    Z_ijk = (Y.sum(axis=-1) > 0).astype(np.int8)
    S_ij = Z_ijk.sum(axis=-1).astype(np.int16)
    Q_ij = S_ij.astype(float) / float(K)
    M_ij = R_ijk.sum(axis=-1).astype(np.int16)

    # Duration model conditional on attempt volume.
    mean_logT = (
        beta_j[None, :]
        + chi * np.log1p(M_ij.astype(float))
        - nu_A[:, None]
    )
    logT = rng.normal(mean_logT, sigma_T)
    T_A = np.exp(logT)

    data = {
        "Y": Y,
        "D": D,
        "risk": risk,
        "d_mask": d_mask,
        "R_ijk": R_ijk,
        "Z_ijk": Z_ijk,
        "S_ij": S_ij,
        "Q_ij": Q_ij,
        "M_ij": M_ij,
        "logT": logT,
        "T_A": T_A,
    }
    truth = {
        "theta_A": theta_A,
        "nu_A": nu_A,
        "kappa_E": kappa_E,
        "eta": eta,
        "Omega": OMEGA_1.copy(),
        "a_jk": a_jk,
        "log_a_jk": log_a_jk,
        "b_jk": b_jk,
        "lambda_j": lambda_j,
        "log_lambda_j": log_lambda_j,
        "zeta_j": zeta_j,
        "beta_j": beta_j,
        "alpha_jk": alpha_jk,
        "delta_j": delta_j,
        "chi": np.array(chi),
        "sigma_T": np.array(sigma_T),
        "mu_alpha": np.array(mu_alpha),
        "mu_delta": np.array(mu_delta),
    }
    return data, truth


# -----------------------------------------------------------------------------
# 3. NumPyro models
# -----------------------------------------------------------------------------
def _masked_bernoulli_factor(name: str, logits, obs, mask) -> None:
    """Numerically stable masked Bernoulli log-likelihood."""
    ll = dist.Bernoulli(logits=logits).log_prob(obs)
    numpyro.factor(name, jnp.sum(jnp.where(mask, ll, 0.0)))


def model_P(data: Dict[str, jnp.ndarray]) -> None:
    """Model P: proposed joint attempt-history model."""
    Y = data["Y"]
    D = data["D"]
    risk = data["risk"]
    d_mask = data["d_mask"]
    logT = data["logT"]
    M_ij = data["M_ij"]
    N, J, K, R_max = Y.shape

    # Identification: latent means fixed at 0 and marginal variances fixed at 1.
    # L_Omega is a Cholesky factor of a correlation matrix (not a covariance
    # matrix with free marginal SDs), hence diag(Omega)=1 by construction.
    L_Omega = numpyro.sample(
        "L_Omega",
        dist.LKJCholesky(3, concentration=PRIOR["lkj_concentration"]),
    )
    z = numpyro.sample(
        "z",
        dist.Normal(0.0, 1.0).expand((N, 3)).to_event(2),
    )
    eta = jnp.einsum("ab,nb->na", L_Omega, z)
    theta_A = eta[:, 0]
    nu_A = eta[:, 1]
    kappa_E = eta[:, 2]

    # Priors exactly as stated in the simulation manuscript.
    b_jk = numpyro.sample(
        "b_jk", dist.Normal(0.0, PRIOR["b_sd"]).expand((J, K)).to_event(2)
    )
    log_a_jk = numpyro.sample(
        "log_a_jk",
        dist.Normal(0.0, PRIOR["log_a_sd"]).expand((J, K)).to_event(2),
    )
    a_jk = jnp.exp(log_a_jk)  # a_jk > 0 identifies orientation

    delta_j = numpyro.sample(
        "delta_j", dist.Normal(0.0, PRIOR["delta_sd"]).expand((J,)).to_event(1)
    )
    alpha_jk = numpyro.sample(
        "alpha_jk",
        dist.Normal(0.0, PRIOR["alpha_sd"]).expand((J, K)).to_event(2),
    )
    log_lambda_j = numpyro.sample(
        "log_lambda_j",
        dist.Normal(0.0, PRIOR["log_lambda_sd"]).expand((J,)).to_event(1),
    )
    lambda_j = jnp.exp(log_lambda_j)  # lambda_j > 0 identifies orientation
    zeta_j = numpyro.sample(
        "zeta_j", dist.Normal(0.0, PRIOR["zeta_sd"]).expand((J,)).to_event(1)
    )

    beta_j = numpyro.sample(
        "beta_j",
        dist.Normal(PRIOR["beta_mean"], PRIOR["beta_sd"]).expand((J,)).to_event(1),
    )
    chi = numpyro.sample("chi", dist.HalfNormal(PRIOR["chi_scale"]))
    sigma_T = numpyro.sample("sigma_T", dist.HalfNormal(PRIOR["sigma_T_scale"]))

    r0 = jnp.arange(R_max, dtype=logT.dtype)[None, None, None, :]
    success_logits = (
        a_jk[None, :, :, None]
        * (theta_A[:, None, None, None] - b_jk[None, :, :, None])
        + delta_j[None, :, None, None] * r0
    )
    _masked_bernoulli_factor("success_ll", success_logits, Y, risk)

    continuation_logits = (
        alpha_jk[None, :, :, None]
        + lambda_j[None, :, None, None] * kappa_E[:, None, None, None]
        + zeta_j[None, :, None, None] * r0
    )
    _masked_bernoulli_factor("continuation_ll", continuation_logits, D, d_mask)

    mu_logT = (
        beta_j[None, :]
        + chi * jnp.log1p(M_ij)
        - nu_A[:, None]
    )
    numpyro.factor(
        "duration_ll",
        jnp.sum(dist.Normal(mu_logT, sigma_T).log_prob(logT)),
    )


def model_N(data: Dict[str, jnp.ndarray]) -> None:
    """Model N: naive all-attempt 2PL; every observed attempt is an item response."""
    Y = data["Y"]
    risk = data["risk"]
    N, J, K, _ = Y.shape

    theta_A = numpyro.sample(
        "theta_A", dist.Normal(0.0, 1.0).expand((N,)).to_event(1)
    )
    b_jk = numpyro.sample(
        "b_jk", dist.Normal(0.0, PRIOR["b_sd"]).expand((J, K)).to_event(2)
    )
    log_a_jk = numpyro.sample(
        "log_a_jk",
        dist.Normal(0.0, PRIOR["log_a_sd"]).expand((J, K)).to_event(2),
    )
    a_jk = jnp.exp(log_a_jk)
    logits = a_jk[None, :, :, None] * (
        theta_A[:, None, None, None] - b_jk[None, :, :, None]
    )
    _masked_bernoulli_factor("naive_all_attempt_ll", logits, Y, risk)


def model_F(data: Dict[str, jnp.ndarray]) -> None:
    """Model F: first-attempt 2PL; only Y_ijk1 is used."""
    Y1 = data["Y"][..., 0]
    N, J, K = Y1.shape

    theta_A = numpyro.sample(
        "theta_A", dist.Normal(0.0, 1.0).expand((N,)).to_event(1)
    )
    b_jk = numpyro.sample(
        "b_jk", dist.Normal(0.0, PRIOR["b_sd"]).expand((J, K)).to_event(2)
    )
    log_a_jk = numpyro.sample(
        "log_a_jk",
        dist.Normal(0.0, PRIOR["log_a_sd"]).expand((J, K)).to_event(2),
    )
    a_jk = jnp.exp(log_a_jk)
    logits = a_jk[None, :, :] * (theta_A[:, None, None] - b_jk[None, :, :])
    numpyro.factor(
        "first_attempt_ll",
        jnp.sum(dist.Bernoulli(logits=logits).log_prob(Y1)),
    )


# -----------------------------------------------------------------------------
# 4. MCMC utilities
# -----------------------------------------------------------------------------
def to_jax_data(data: Dict[str, np.ndarray], use_x64: bool) -> Dict[str, jnp.ndarray]:
    ftype = jnp.float64 if use_x64 else jnp.float32
    return {
        "Y": jnp.asarray(data["Y"], dtype=ftype),
        "D": jnp.asarray(data["D"], dtype=ftype),
        "risk": jnp.asarray(data["risk"], dtype=bool),
        "d_mask": jnp.asarray(data["d_mask"], dtype=bool),
        "logT": jnp.asarray(data["logT"], dtype=ftype),
        "M_ij": jnp.asarray(data["M_ij"], dtype=ftype),
    }


def choose_chain_method(requested: str, num_chains: int) -> str:
    """Resolve the MCMC chain execution strategy.

    ``vectorized`` is the default because NumPyro's ``jit_model_args=True`` can
    then reuse compiled code when the same MCMC object is run on same-shaped new
    Monte Carlo data sets. ``parallel`` remains available when the user prefers
    one chain per device. The statistical design is unchanged by this choice.
    """
    if requested in {"vectorized", "parallel", "sequential"}:
        return requested
    # Auto: prioritize compilation reuse for a many-replication simulation.
    return "vectorized" if num_chains > 1 else "sequential"


def make_mcmc(
    model_fn,
    num_warmup: int,
    num_samples: int,
    num_chains: int,
    target_accept_prob: float,
    max_tree_depth: int,
    progress_bar: bool,
    chain_method: str,
) -> MCMC:
    """Construct one reusable MCMC object for same-shaped replications."""
    kernel = NUTS(
        model_fn,
        init_strategy=init_to_median(num_samples=10),
        target_accept_prob=target_accept_prob,
        max_tree_depth=max_tree_depth,
        dense_mass=False,
    )
    return MCMC(
        kernel,
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method=chain_method,
        progress_bar=progress_bar,
        jit_model_args=True,
    )


def run_mcmc(mcmc: MCMC, rng_key, data_jax: Dict[str, jnp.ndarray]) -> MCMC:
    """Run/re-run a reusable MCMC object on a new same-shaped data set."""
    mcmc.run(rng_key, data_jax, extra_fields=("diverging",))
    return mcmc


def mcmc_diagnostics(mcmc: MCMC) -> Dict[str, float]:
    """Return conservative convergence diagnostics over all sampled sites."""
    samples_chain = mcmc.get_samples(group_by_chain=True)
    smry = npyro_summary(samples_chain, prob=0.95, group_by_chain=True)

    rhats: List[float] = []
    esses: List[float] = []
    for info in smry.values():
        rhat = np.asarray(info["r_hat"], dtype=float).ravel()
        ess = np.asarray(info["n_eff"], dtype=float).ravel()
        rhats.extend(rhat[np.isfinite(rhat)].tolist())
        esses.extend(ess[np.isfinite(ess)].tolist())

    extra = mcmc.get_extra_fields(group_by_chain=True)
    divergences = int(np.asarray(extra.get("diverging", 0)).sum())
    return {
        "max_rhat": float(np.max(rhats)) if rhats else float("nan"),
        "min_ess": float(np.min(esses)) if esses else float("nan"),
        "divergences": divergences,
        "flag_rhat_ge_1p01": float(bool(rhats) and np.max(rhats) >= 1.01),
        "flag_ess_lt_100": float(bool(esses) and np.min(esses) < 100.0),
        "flag_any_divergence": float(divergences > 0),
    }


# -----------------------------------------------------------------------------
# 5. Posterior extraction
# -----------------------------------------------------------------------------
def flatten_samples(mcmc: MCMC) -> Dict[str, np.ndarray]:
    return {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=False).items()}


def extract_P(samples: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    L = samples["L_Omega"]                       # [S,3,3]
    z = samples["z"]                             # [S,N,3]
    eta = np.einsum("sab,snb->sna", L, z)       # [S,N,3]
    Omega = L @ np.swapaxes(L, -1, -2)
    return {
        "theta_A": eta[:, :, 0],
        "nu_A": eta[:, :, 1],
        "kappa_E": eta[:, :, 2],
        "Omega": Omega,
        "a_jk": np.exp(samples["log_a_jk"]),
        "b_jk": samples["b_jk"],
        "delta_j": samples["delta_j"],
        "alpha_jk": samples["alpha_jk"],
        "lambda_j": np.exp(samples["log_lambda_j"]),
        "zeta_j": samples["zeta_j"],
        "beta_j": samples["beta_j"],
        "chi": samples["chi"],
        "sigma_T": samples["sigma_T"],
    }


def extract_2pl(samples: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {
        "theta_A": samples["theta_A"],
        "a_jk": np.exp(samples["log_a_jk"]),
        "b_jk": samples["b_jk"],
    }


# -----------------------------------------------------------------------------
# 6. Evaluation metrics
# -----------------------------------------------------------------------------
def posterior_stats(draws: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(draws, axis=0)
    sd = np.std(draws, axis=0, ddof=1)
    lo = np.quantile(draws, 0.025, axis=0)
    hi = np.quantile(draws, 0.975, axis=0)
    return mean, sd, lo, hi


def safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size < 3 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size < 3:
        return float("nan")
    val = spearmanr(x, y).statistic
    return float(val) if np.isfinite(val) else float("nan")


def scalar_recovery(draws: np.ndarray, truth: np.ndarray, prefix: str) -> Dict[str, float]:
    """Bias/RMSE/MAE/coverage for scalar or array-valued parameters."""
    true = np.asarray(truth, dtype=float)
    mean, _, lo, hi = posterior_stats(np.asarray(draws, dtype=float))
    err = mean - true
    return {
        f"{prefix}_bias": float(np.mean(err)),
        f"{prefix}_rmse": float(np.sqrt(np.mean(err ** 2))),
        f"{prefix}_mae": float(np.mean(np.abs(err))),
        f"{prefix}_coverage95": float(np.mean((lo <= true) & (true <= hi))),
    }


def theta_recovery(
    theta_draws: np.ndarray,
    theta_true: np.ndarray,
    kappa_true: np.ndarray,
    M_person: np.ndarray,
    prefix: str = "theta",
) -> Dict[str, float]:
    mean, sd, lo, hi = posterior_stats(theta_draws)
    err = mean - theta_true
    qk_lo, qk_hi = np.quantile(kappa_true, [0.20, 0.80])
    qm_lo, qm_hi = np.quantile(M_person, [0.20, 0.80])
    k_lo = kappa_true <= qk_lo
    k_hi = kappa_true >= qk_hi
    m_lo = M_person <= qm_lo
    m_hi = M_person >= qm_hi

    return {
        f"{prefix}_bias": float(np.mean(err)),
        f"{prefix}_rmse": float(np.sqrt(np.mean(err ** 2))),
        f"{prefix}_mae": float(np.mean(np.abs(err))),
        f"{prefix}_pearson": safe_pearson(mean, theta_true),
        f"{prefix}_spearman": safe_spearman(mean, theta_true),
        f"{prefix}_coverage95": float(np.mean((lo <= theta_true) & (theta_true <= hi))),
        f"{prefix}_mean_interval_width95": float(np.mean(hi - lo)),
        # Calibration diagnostic in the manuscript: empirical error SD relative
        # to mean posterior SD. A value near 1 is desirable.
        f"{prefix}_empiricalSD_over_meanPostSD": float(np.std(err, ddof=1) / np.mean(sd)),
        f"{prefix}_bias_kappa_bottom20": float(np.mean(err[k_lo])),
        f"{prefix}_bias_kappa_top20": float(np.mean(err[k_hi])),
        f"{prefix}_bias_M_bottom20": float(np.mean(err[m_lo])),
        f"{prefix}_bias_M_top20": float(np.mean(err[m_hi])),
        f"{prefix}_corr_error_M": safe_pearson(err, M_person),
        f"{prefix}_mean_post_sd": float(np.mean(sd)),
        f"{prefix}_error_mean": float(np.mean(err)),
        f"{prefix}_error_sq_mean": float(np.mean(err ** 2)),
    }


def latent_trait_recovery(draws: np.ndarray, truth: np.ndarray, prefix: str) -> Dict[str, float]:
    mean, _, lo, hi = posterior_stats(draws)
    err = mean - truth
    return {
        f"{prefix}_bias": float(np.mean(err)),
        f"{prefix}_rmse": float(np.sqrt(np.mean(err ** 2))),
        f"{prefix}_mae": float(np.mean(np.abs(err))),
        f"{prefix}_pearson": safe_pearson(mean, truth),
        f"{prefix}_spearman": safe_spearman(mean, truth),
        f"{prefix}_coverage95": float(np.mean((lo <= truth) & (truth <= hi))),
    }


def correlation_recovery(omega_draws: np.ndarray, omega_true: np.ndarray) -> Dict[str, float]:
    out: Dict[str, float] = {}
    pairs = {(0, 1): "rho_theta_nu", (0, 2): "rho_theta_kappa", (1, 2): "rho_nu_kappa"}
    for (a, b), name in pairs.items():
        out.update(scalar_recovery(omega_draws[:, a, b], np.array(omega_true[a, b]), name))
    return out


# -----------------------------------------------------------------------------
# 7. Efficient posterior-predictive checks for Model P
# -----------------------------------------------------------------------------
def ppc_model_P(
    post: Dict[str, np.ndarray],
    data: Dict[str, np.ndarray],
    max_draws: int = 200,
) -> Dict[str, Any]:
    """
    Posterior-predictive summaries without generating large 5-D replicated arrays.

    For each retained posterior draw, the recursion computes exact model-implied
    probabilities of reaching attempt r, success by R_max, and R_ijk. This is much
    faster and lower-memory than simulating every posterior predictive click.
    """
    S_total = post["theta_A"].shape[0]
    if S_total <= max_draws:
        idx = np.arange(S_total)
    else:
        idx = np.linspace(0, S_total - 1, max_draws, dtype=int)

    Y = data["Y"]
    risk_obs = data["risk"]
    R_obs = data["R_ijk"]
    S_obs = data["S_ij"].astype(float)
    Q_obs = data["Q_ij"].astype(float)
    N, J, K, R_max = Y.shape

    sum_S = np.zeros((N, J), dtype=float)
    sum_Q = np.zeros((N, J), dtype=float)
    sum_ER = np.zeros((N, J, K), dtype=float)
    sum_pmf_R = np.zeros(R_max, dtype=float)
    sum_attempt_pred = np.zeros(R_max, dtype=float)

    # Observed success rate conditional on actually reaching each attempt.
    obs_attempt_rate = np.full(R_max, np.nan)
    for r0 in range(R_max):
        denom = risk_obs[..., r0].sum()
        if denom > 0:
            obs_attempt_rate[r0] = Y[..., r0].sum() / denom

    for s in idx:
        theta = post["theta_A"][s]
        kappa = post["kappa_E"][s]
        a = post["a_jk"][s]
        b = post["b_jk"][s]
        delta = post["delta_j"][s]
        alpha = post["alpha_jk"][s]
        lam = post["lambda_j"][s]
        zeta = post["zeta_j"][s]

        survival = np.ones((N, J, K), dtype=float)  # probability attempt r is reached
        p_success_eventual = np.zeros((N, J, K), dtype=float)
        ER = np.zeros((N, J, K), dtype=float)
        pmf_R = np.zeros(R_max, dtype=float)

        for r0 in range(R_max):
            h = expit(
                a[None, :, :] * (theta[:, None, None] - b[None, :, :])
                + delta[None, :, None] * float(r0)
            )
            ER += survival
            p_success_eventual += survival * h

            # Fitted success rate on the observed risk set at attempt r.
            obs_mask = risk_obs[..., r0]
            if obs_mask.any():
                sum_attempt_pred[r0] += float(np.mean(h[obs_mask]))

            if r0 < R_max - 1:
                c = expit(
                    alpha[None, :, :]
                    + lam[None, :, None] * kappa[:, None, None]
                    + zeta[None, :, None] * float(r0)
                )
                terminate_here = survival * (1.0 - (1.0 - h) * c)
                pmf_R[r0] = float(np.mean(terminate_here))
                survival = survival * (1.0 - h) * c
            else:
                # At R_max, all remaining histories terminate by success or
                # administrative censoring, so P(R=R_max)=survival.
                pmf_R[r0] = float(np.mean(survival))

        pred_S = p_success_eventual.sum(axis=-1)
        pred_Q = pred_S / float(K)
        sum_S += pred_S
        sum_Q += pred_Q
        sum_ER += ER
        sum_pmf_R += pmf_R

    nd = float(len(idx))
    pred_S = sum_S / nd
    pred_Q = sum_Q / nd
    pred_ER = sum_ER / nd
    pred_pmf_R = sum_pmf_R / nd
    pred_attempt_rate = sum_attempt_pred / nd

    obs_counts = np.bincount(R_obs.ravel(), minlength=R_max + 1)[1:R_max + 1].astype(float)
    obs_pmf_R = obs_counts / obs_counts.sum()

    valid = np.isfinite(obs_attempt_rate)
    return {
        "ppc_S_rmse": float(np.sqrt(np.mean((pred_S - S_obs) ** 2))),
        "ppc_S_mae": float(np.mean(np.abs(pred_S - S_obs))),
        "ppc_Q_rmse": float(np.sqrt(np.mean((pred_Q - Q_obs) ** 2))),
        "ppc_Q_mae": float(np.mean(np.abs(pred_Q - Q_obs))),
        "ppc_R_mean_obs": float(np.mean(R_obs)),
        "ppc_R_mean_pred": float(np.mean(pred_ER)),
        "ppc_R_mean_error": float(np.mean(pred_ER) - np.mean(R_obs)),
        "ppc_R_pmf_L1": float(np.sum(np.abs(pred_pmf_R - obs_pmf_R))),
        "ppc_attempt_success_rate_rmse": float(
            np.sqrt(np.mean((pred_attempt_rate[valid] - obs_attempt_rate[valid]) ** 2))
        ),
        # Lists are retained in replication JSON for diagnostics but excluded from
        # scalar Monte Carlo aggregation.
        "ppc_attempt_rate_observed": obs_attempt_rate.tolist(),
        "ppc_attempt_rate_predicted": pred_attempt_rate.tolist(),
        "ppc_R_pmf_observed": obs_pmf_R.tolist(),
        "ppc_R_pmf_predicted": pred_pmf_R.tolist(),
    }


# -----------------------------------------------------------------------------
# 8. One replication
# -----------------------------------------------------------------------------
def evaluate_replication(
    mcmc_P: MCMC,
    mcmc_N: MCMC,
    mcmc_F: MCMC,
    data: Dict[str, np.ndarray],
    truth: Dict[str, np.ndarray],
    ppc_draws: int,
) -> Dict[str, Any]:
    M_person = data["M_ij"].sum(axis=1).astype(float)

    # Proposed model.
    samples_P = flatten_samples(mcmc_P)
    post_P = extract_P(samples_P)
    met_P: Dict[str, Any] = {}
    met_P.update(theta_recovery(post_P["theta_A"], truth["theta_A"], truth["kappa_E"], M_person))
    met_P.update(latent_trait_recovery(post_P["nu_A"], truth["nu_A"], "nu"))
    met_P.update(latent_trait_recovery(post_P["kappa_E"], truth["kappa_E"], "kappa"))
    met_P.update(scalar_recovery(post_P["a_jk"], truth["a_jk"], "a"))
    met_P.update(scalar_recovery(post_P["b_jk"], truth["b_jk"], "b"))
    met_P.update(scalar_recovery(post_P["delta_j"], truth["delta_j"], "delta"))
    met_P.update(scalar_recovery(post_P["lambda_j"], truth["lambda_j"], "lambda"))
    met_P.update(scalar_recovery(post_P["zeta_j"], truth["zeta_j"], "zeta"))
    met_P.update(scalar_recovery(post_P["alpha_jk"], truth["alpha_jk"], "alpha"))
    met_P.update(scalar_recovery(post_P["beta_j"], truth["beta_j"], "beta"))
    met_P.update(scalar_recovery(post_P["chi"], truth["chi"], "chi"))
    met_P.update(scalar_recovery(post_P["sigma_T"], truth["sigma_T"], "sigmaT"))
    met_P.update(correlation_recovery(post_P["Omega"], truth["Omega"]))
    met_P.update(ppc_model_P(post_P, data, max_draws=ppc_draws))
    met_P.update({f"diag_{k}": v for k, v in mcmc_diagnostics(mcmc_P).items()})

    # Naive model.
    samples_N = flatten_samples(mcmc_N)
    post_N = extract_2pl(samples_N)
    met_N: Dict[str, Any] = {}
    met_N.update(theta_recovery(post_N["theta_A"], truth["theta_A"], truth["kappa_E"], M_person))
    met_N.update(scalar_recovery(post_N["a_jk"], truth["a_jk"], "a"))
    met_N.update(scalar_recovery(post_N["b_jk"], truth["b_jk"], "b"))
    met_N.update({f"diag_{k}": v for k, v in mcmc_diagnostics(mcmc_N).items()})

    # First-attempt model.
    samples_F = flatten_samples(mcmc_F)
    post_F = extract_2pl(samples_F)
    met_F: Dict[str, Any] = {}
    met_F.update(theta_recovery(post_F["theta_A"], truth["theta_A"], truth["kappa_E"], M_person))
    met_F.update(scalar_recovery(post_F["a_jk"], truth["a_jk"], "a"))
    met_F.update(scalar_recovery(post_F["b_jk"], truth["b_jk"], "b"))
    met_F.update({f"diag_{k}": v for k, v in mcmc_diagnostics(mcmc_F).items()})

    # Direct mechanism contrasts. Positive values below are defined so that the
    # hypothesized Simulation-1 advantage of Model P is easy to inspect.
    contrasts = {
        "N_minus_P_theta_rmse": met_N["theta_rmse"] - met_P["theta_rmse"],
        "P_minus_N_theta_coverage95": met_P["theta_coverage95"] - met_N["theta_coverage95"],
        # Expected > 0 if N is spuriously narrower than P.
        "P_minus_N_interval_width95": met_P["theta_mean_interval_width95"] - met_N["theta_mean_interval_width95"],
        "F_minus_P_theta_rmse": met_F["theta_rmse"] - met_P["theta_rmse"],
        # Expected > 0 if first-attempt model loses precision.
        "F_minus_P_interval_width95": met_F["theta_mean_interval_width95"] - met_P["theta_mean_interval_width95"],
        "N_minus_P_abs_bias_kappa_top20": abs(met_N["theta_bias_kappa_top20"]) - abs(met_P["theta_bias_kappa_top20"]),
        "N_minus_P_abs_bias_M_top20": abs(met_N["theta_bias_M_top20"]) - abs(met_P["theta_bias_M_top20"]),
        "N_minus_P_abs_corr_error_M": abs(met_N["theta_corr_error_M"]) - abs(met_P["theta_corr_error_M"]),
    }

    return {"P": met_P, "N": met_N, "F": met_F, "contrasts": contrasts}


# -----------------------------------------------------------------------------
# 9. JSON/CSV aggregation and resumability
# -----------------------------------------------------------------------------
def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return x if np.isfinite(x) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def is_scalar_number(x: Any) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and np.isfinite(float(x))


def aggregate_condition(rep_files: List[Path], condition: str, out_dir: Path) -> None:
    rows = []
    contrast_rows = []
    for fp in rep_files:
        with fp.open("r", encoding="utf-8") as f:
            rec = json.load(f)
        rep = rec["replication"]
        for model in ("P", "N", "F"):
            row = {"condition": condition, "replication": rep, "model": model}
            for k, v in rec["metrics"][model].items():
                if isinstance(v, (int, float)) and v is not None and np.isfinite(v):
                    row[k] = float(v)
            rows.append(row)
        crow = {"condition": condition, "replication": rep}
        for k, v in rec["metrics"]["contrasts"].items():
            if isinstance(v, (int, float)) and v is not None and np.isfinite(v):
                crow[k] = float(v)
        contrast_rows.append(crow)

    if not rows:
        return

    raw = pd.DataFrame(rows)
    raw.to_csv(out_dir / f"{condition}_replication_metrics.csv", index=False)

    numeric = [c for c in raw.columns if c not in {"condition", "replication", "model"}]
    summary_rows = []
    for model, g in raw.groupby("model", sort=False):
        rec = {"condition": condition, "model": model, "n_replications": len(g)}
        for c in numeric:
            vals = pd.to_numeric(g[c], errors="coerce").dropna()
            if len(vals):
                rec[c + "_mean"] = vals.mean()
                rec[c + "_sd"] = vals.std(ddof=1) if len(vals) > 1 else np.nan
        # Pooled Monte Carlo calibration ratio requested in Simulation 1. Because
        # new persons are generated in every replication, pool the person-level
        # estimation-error moments across replications rather than matching person
        # IDs across data sets.
        needed = {"theta_error_mean", "theta_error_sq_mean", "theta_mean_post_sd"}
        if needed.issubset(g.columns):
            e1 = pd.to_numeric(g["theta_error_mean"], errors="coerce").mean()
            e2 = pd.to_numeric(g["theta_error_sq_mean"], errors="coerce").mean()
            psd = pd.to_numeric(g["theta_mean_post_sd"], errors="coerce").mean()
            emp_sd = math.sqrt(max(float(e2 - e1 * e1), 0.0))
            rec["theta_empiricalSD_pooled"] = emp_sd
            rec["theta_empiricalSD_pooled_over_meanPostSD"] = emp_sd / psd if psd > 0 else np.nan
        summary_rows.append(rec)
    pd.DataFrame(summary_rows).to_csv(out_dir / f"{condition}_model_summary.csv", index=False)

    cdf = pd.DataFrame(contrast_rows)
    cdf.to_csv(out_dir / f"{condition}_replication_contrasts.csv", index=False)
    csum = {"condition": condition, "n_replications": len(cdf)}
    for c in cdf.columns:
        if c in {"condition", "replication"}:
            continue
        vals = pd.to_numeric(cdf[c], errors="coerce").dropna()
        if len(vals):
            csum[c + "_mean"] = vals.mean()
            csum[c + "_sd"] = vals.std(ddof=1) if len(vals) > 1 else np.nan
            csum[c + "_prop_gt_0"] = float(np.mean(vals > 0))
    pd.DataFrame([csum]).to_csv(out_dir / f"{condition}_contrast_summary.csv", index=False)


def aggregate_all_conditions(root: Path) -> None:
    model_files = list(root.glob("*/**/*_model_summary.csv"))
    contrast_files = list(root.glob("*/**/*_contrast_summary.csv"))
    if model_files:
        pd.concat([pd.read_csv(f) for f in model_files], ignore_index=True).to_csv(
            root / "ALL_conditions_model_summary.csv", index=False
        )
    if contrast_files:
        pd.concat([pd.read_csv(f) for f in contrast_files], ignore_index=True).to_csv(
            root / "ALL_conditions_contrast_summary.csv", index=False
        )


# -----------------------------------------------------------------------------
# 10. Main Monte Carlo driver
# -----------------------------------------------------------------------------
def run_condition(
    condition: str,
    args: argparse.Namespace,
    N: int,
    J: int,
    K: int,
    R_max: int,
    replications: int,
    warmup: int,
    samples: int,
) -> None:
    settings = CONDITIONS[condition]
    mu_alpha = settings["mu_alpha"]
    mu_delta = settings["mu_delta"]

    out_dir = Path(args.output_dir) / condition
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 88)
    print(f"Condition: {condition} | mu_alpha={mu_alpha:+.2f}, mu_delta={mu_delta:+.2f}")
    print(f"N={N}, J={J}, K={K}, R_max={R_max}, replications={replications}")
    print(f"MCMC: chains={args.chains}, warmup={warmup}, samples={samples}, target_accept={args.target_accept}")
    print(f"JAX devices: {jax.devices()} | chain_method={choose_chain_method(args.chain_method, args.chains)}")
    print("=" * 88)

    # Reuse the same MCMC objects across replications. With vectorized/sequential
    # chains and jit_model_args=True, same-shaped new data can reuse compiled
    # potential-energy code, substantially reducing Monte Carlo wall time.
    cm = choose_chain_method(args.chain_method, args.chains)
    mcmc_P = make_mcmc(model_P, warmup, samples, args.chains, args.target_accept, args.max_tree_depth, args.progress_bar, cm)
    mcmc_N = make_mcmc(model_N, warmup, samples, args.chains, args.target_accept, args.max_tree_depth, args.progress_bar, cm)
    mcmc_F = make_mcmc(model_F, warmup, samples, args.chains, args.target_accept, args.max_tree_depth, args.progress_bar, cm)

    for rep in range(1, replications + 1):
        rep_file = out_dir / f"rep_{rep:03d}.json"
        if rep_file.exists() and not args.overwrite:
            print(f"[{condition} rep {rep:03d}] existing result found; skipping.")
            continue

        # Deterministic and widely separated random seeds.
        cond_idx = list(CONDITIONS).index(condition)
        seed_data = args.seed + cond_idx * 1_000_000 + rep * 10_000
        seed_mcmc = seed_data + 777

        print(f"[{condition} rep {rep:03d}] generating data ...", flush=True)
        data, truth = generate_simulation1_data(
            seed=seed_data,
            mu_alpha=mu_alpha,
            mu_delta=mu_delta,
            N=N,
            J=J,
            K=K,
            R_max=R_max,
        )
        data_jax = to_jax_data(data, args.x64)

        # Summary of generated process; useful for verifying that the manipulated
        # conditions actually change repeated-attempt exposure as intended.
        gen_summary = {
            "mean_R_ijk": float(data["R_ijk"].mean()),
            "mean_M_ij": float(data["M_ij"].mean()),
            "mean_S_ij": float(data["S_ij"].mean()),
            "mean_Q_ij": float(data["Q_ij"].mean()),
            "prop_R_gt_1": float(np.mean(data["R_ijk"] > 1)),
            "prop_fact_success": float(data["Z_ijk"].mean()),
            "right_censor_rate": float(np.mean((data["R_ijk"] == R_max) & (data["Z_ijk"] == 0))),
        }

        key = random.PRNGKey(seed_mcmc)
        keyP, keyN, keyF = random.split(key, 3)

        t0 = time.time()
        print(f"[{condition} rep {rep:03d}] fitting Model P ...", flush=True)
        run_mcmc(mcmc_P, keyP, data_jax)
        tP = time.time() - t0

        t1 = time.time()
        print(f"[{condition} rep {rep:03d}] fitting Model N ...", flush=True)
        run_mcmc(mcmc_N, keyN, data_jax)
        tN = time.time() - t1

        t2 = time.time()
        print(f"[{condition} rep {rep:03d}] fitting Model F ...", flush=True)
        run_mcmc(mcmc_F, keyF, data_jax)
        tF = time.time() - t2

        print(f"[{condition} rep {rep:03d}] evaluating ...", flush=True)
        metrics = evaluate_replication(mcmc_P, mcmc_N, mcmc_F, data, truth, args.ppc_draws)

        record = {
            "condition": condition,
            "replication": rep,
            "seed_data": seed_data,
            "seed_mcmc": seed_mcmc,
            "design": {"N": N, "J": J, "K": K, "R_max": R_max, "mu_alpha": mu_alpha, "mu_delta": mu_delta, "chi": GEN["chi"]},
            "mcmc": {"chains": args.chains, "warmup": warmup, "samples": samples, "target_accept": args.target_accept, "max_tree_depth": args.max_tree_depth, "x64": args.x64},
            "generated_data_summary": gen_summary,
            "runtime_seconds": {"P": tP, "N": tN, "F": tF, "total": tP + tN + tF},
            "metrics": metrics,
        }
        with rep_file.open("w", encoding="utf-8") as f:
            json.dump(json_safe(record), f, ensure_ascii=False, indent=2)

        print(
            f"[{condition} rep {rep:03d}] done | "
            f"theta RMSE P/N/F = {metrics['P']['theta_rmse']:.3f}/"
            f"{metrics['N']['theta_rmse']:.3f}/{metrics['F']['theta_rmse']:.3f} | "
            f"coverage P/N/F = {metrics['P']['theta_coverage95']:.3f}/"
            f"{metrics['N']['theta_coverage95']:.3f}/{metrics['F']['theta_coverage95']:.3f} | "
            f"runtime = {tP+tN+tF:.1f}s",
            flush=True,
        )

        # Keep reusable MCMC objects and JAX compilation caches; release only the
        # current data reference before the next replication.
        del data_jax
        gc.collect()

        # Rebuild condition-level CSV summaries after every replication so an
        # interrupted run still leaves usable Monte Carlo results.
        rep_files = sorted(out_dir.glob("rep_*.json"))
        aggregate_condition(rep_files, condition, out_dir)

    rep_files = sorted(out_dir.glob("rep_*.json"))
    aggregate_condition(rep_files, condition, out_dir)


# -----------------------------------------------------------------------------
# 11. CLI
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="NumPyro implementation of Simulation 1: repeated attempts are not independent items."
    )
    p.add_argument(
        "--condition",
        choices=["all"] + list(CONDITIONS.keys()),
        default="all",
        help="Run all four 2x2 conditions or one condition (recommended for parallel jobs).",
    )
    p.add_argument("--replications", type=int, default=100)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--chains", type=int, default=2)
    p.add_argument(
        "--chain-method",
        choices=["auto", "vectorized", "parallel", "sequential"],
        default="auto",
        help="Execution strategy for chains. auto uses vectorized for >1 chain to improve JIT reuse across replications.",
    )
    p.add_argument("--target-accept", dest="target_accept", type=float, default=0.90)
    p.add_argument("--max-tree-depth", dest="max_tree_depth", type=int, default=10)
    p.add_argument("--seed", type=int, default=20260819)
    p.add_argument("--ppc-draws", dest="ppc_draws", type=int, default=200)
    p.add_argument("--output-dir", default="simulation1_numpyro_results")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--progress-bar", action="store_true")
    p.add_argument(
        "--x64",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use 64-bit JAX arithmetic (default: true; use --no-x64 for a faster preliminary run).",
    )
    p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Small software-check run only; NEVER report as a simulation result.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    jax.config.update("jax_enable_x64", bool(args.x64))
    numpyro.enable_x64(bool(args.x64))
    check_identification_constants()

    # Default configuration. Smoke-test overrides are intentionally explicit
    # and clearly separated from reportable settings.
    if args.smoke_test:
        N, J, K, R_max = 80, 4, 3, 5
        replications = 1
        warmup = min(args.warmup, 150)
        samples = min(args.samples, 150)
        print("*** SMOKE TEST MODE: results are NOT reportable. ***")
    else:
        N, J, K, R_max = N_DEFAULT, J_DEFAULT, 4, 8
        replications = args.replications
        warmup = args.warmup
        samples = args.samples

    # The executable default intentionally differs from the manuscript in N
    # and J. Report this distinction along with any changed MCMC configuration.
    if not args.smoke_test:
        if (N != N_PAPER or J != J_PAPER or replications != 100 or warmup != 1000
                or samples != 1000 or args.chains != 2):
            print(
                "WARNING: current settings differ from the manuscript design "
                "(N=600; J=8; 100 replications; 2 chains; 1000 warm-up; "
                "1000 retained)."
            )

    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    selected = list(CONDITIONS.keys()) if args.condition == "all" else [args.condition]

    for condition in selected:
        run_condition(
            condition, args, N, J, K, R_max,
            replications=replications,
            warmup=warmup,
            samples=samples,
        )

    aggregate_all_conditions(root)
    print("\nSimulation 1 run complete.")
    print(f"Results written to: {root.resolve()}")
    print("Primary files: ALL_conditions_model_summary.csv and ALL_conditions_contrast_summary.csv")


if __name__ == "__main__":
    main()
