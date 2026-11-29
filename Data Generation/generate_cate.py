"""
generate_cate.py

TRUE potential-outcome means and TRUE CATE for the Monte Carlo study.
Four settings (S1 unchanged from the previous version):

    S1  complex linear (Kunzel et al. SI 2)
          mu1 = x'beta1, mu0 = x'beta0, beta ~ Unif[1, 30]
          tau(x) = x'(beta1 - beta0)

    S2  simple linear effect in X2 (Kunzel et al. SI 1, indicators replaced
        by coefficients)
          mu0(x) = x'beta + 5*x1,   beta ~ Unif[-5, 5]
          tau(x) = 8*x2

    S3  interaction effect (Hahn, Murray & Carvalho, 2020)
          mu0(x) = same baseline as S2
          tau(x) = 1 + 2*x2*x5

    S4  smooth non-linear effect (Nie & Wager, 2021, Setup B)
          mu0(x) = same baseline as S2
          tau(x) = x1 + log(1 + exp(x2))

    For S2-S4:  mu1(x) = mu0(x) + tau(x).

Only the OUTCOME-RELEVANT covariates enter the baseline: X1-X5 and X8-X12.
X6-X7 are treatment-only (outcome coefficient 0). tau uses X1, X2, X5 only,
all of which are confounders in the PS design.

All coefficients are drawn ONCE with fixed seeds and then fixed for every
replication, sample size and covariate structure. S1 draws are identical to
the earlier version (COEFFICIENT_SEED = 42), so earlier S1 results stay valid.

The CATE does not depend on D or the propensity score, so only X is needed.

Usage:
    mu0, mu1 = potential_outcome_means(X, "S2")
    tau = true_cate(X, "S2")
    Y0, Y1 = generate_potential_outcomes(X, "S2", rng=rng)

Random numbers: the only random part is the outcome noise, drawn from the
generator passed in (the one global stream). No seed is reset in the loop.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

RANDOM_SEED = 42          # demo block only

COEFFICIENT_SEED = 42     # S1 coefficients (unchanged from before)
BASELINE_SEED = 43        # S2-S4 shared baseline coefficients (new, separate)

OUTCOME_COVARIATES = [
    "X1", "X2", "X3", "X4", "X5",      # confounders
    "X8", "X9", "X10", "X11", "X12",   # outcome-only
]

SETTINGS = ("S1", "S2", "S3", "S4")

NOISE_SD = 1.0

# S2-S4 constants
BASELINE_X1_EXTRA = 5.0   # S2-S4 baseline: extra 5*x1 (replaces 5*I(x1>0.5))
S2_SLOPE = 8.0            # S2: tau = 8*x2 (replaces 8*I(x2>0.1))
S3_INTERCEPT = 1.0        # S3: tau = 1 + 2*x2*x5
S3_SLOPE = 2.0

OUTPUT_DIR = Path(__file__).resolve().parent
COEFFICIENTS_JSON = OUTPUT_DIR / "cate_coefficients.json"


# ============================================================
# STEP 1: COEFFICIENTS (drawn once, then fixed)
# ============================================================

def draw_s1_coefficients(seed=COEFFICIENT_SEED, covariates=OUTCOME_COVARIATES):
    """beta1, beta0 ~ Unif[1, 30], one value per outcome covariate."""
    rng = np.random.default_rng(seed)
    beta1 = rng.uniform(1, 30, size=len(covariates))
    beta0 = rng.uniform(1, 30, size=len(covariates))
    return {
        "beta1": dict(zip(covariates, map(float, beta1))),
        "beta0": dict(zip(covariates, map(float, beta0))),
    }


def draw_baseline_coefficients(seed=BASELINE_SEED, covariates=OUTCOME_COVARIATES):
    """
    Shared baseline for S2-S4: beta ~ Unif[-5, 5], one per outcome covariate.
    The extra 5*x1 term is added on top (see mu0 below), so the X1
    coefficient used in mu0 is beta_X1 + 5.
    """
    rng = np.random.default_rng(seed)
    beta = rng.uniform(-5, 5, size=len(covariates))
    return {"beta": dict(zip(covariates, map(float, beta)))}


# Fixed for the whole study (drawn at import time, never inside a replication).
S1_COEFFICIENTS = draw_s1_coefficients()
BASELINE_COEFFICIENTS = draw_baseline_coefficients()


# ============================================================
# STEP 2: TRUE CATE FUNCTIONS FOR S2-S4
# ============================================================

def _tau_s2(X):
    return S2_SLOPE * X["X2"].to_numpy()


def _tau_s3(X):
    return S3_INTERCEPT + S3_SLOPE * X["X2"].to_numpy() * X["X5"].to_numpy()


def _tau_s4(X):
    # log(1 + exp(x2)), computed stably.
    return X["X1"].to_numpy() + np.logaddexp(0.0, X["X2"].to_numpy())


_TAU = {"S2": _tau_s2, "S3": _tau_s3, "S4": _tau_s4}


def _baseline_mu0(X):
    """Shared S2-S4 baseline: x'beta + 5*x1."""
    b = BASELINE_COEFFICIENTS["beta"]
    mu0 = sum(b[c] * X[c].to_numpy() for c in b)
    return np.asarray(mu0) + BASELINE_X1_EXTRA * X["X1"].to_numpy()


# ============================================================
# STEP 3: POTENTIAL-OUTCOME MEANS mu0(X), mu1(X)
# ============================================================

def potential_outcome_means(X, setting="S1"):
    """Return (mu0, mu1) as numpy arrays."""
    if setting not in SETTINGS:
        raise ValueError(f"setting must be one of {SETTINGS}, got {setting!r}")

    if setting == "S1":
        b1 = S1_COEFFICIENTS["beta1"]
        b0 = S1_COEFFICIENTS["beta0"]
        mu1 = sum(b1[c] * X[c].to_numpy() for c in b1)
        mu0 = sum(b0[c] * X[c].to_numpy() for c in b0)
        return np.asarray(mu0), np.asarray(mu1)

    mu0 = _baseline_mu0(X)
    mu1 = mu0 + _TAU[setting](X)
    return mu0, mu1


# ============================================================
# STEP 4: TRUE CATE  tau(x) = mu1(x) - mu0(x)
# ============================================================

def true_cate(X, setting="S1"):
    """TRUE CATE. For S2-S4 it is the closed form; for S1 mu1 - mu0."""
    if setting in _TAU:
        return np.asarray(_TAU[setting](X))
    mu0, mu1 = potential_outcome_means(X, setting)
    return mu1 - mu0


# ============================================================
# STEP 5: POTENTIAL OUTCOMES (means + noise)
# ============================================================

def generate_potential_outcomes(X, setting="S1", seed=None, rng=None):
    """
    Y(1) = mu1(X) + eps(1),  Y(0) = mu0(X) + eps(0), eps iid N(0, NOISE_SD^2).
    Returns (Y0, Y1). Pass the ONE global generator as `rng`.
    """
    if seed is not None and rng is not None:
        raise ValueError("Give either `seed` or `rng`, not both.")
    source = rng if rng is not None else seed
    if isinstance(source, bool) or not (
        source is None or isinstance(source, (int, np.integer, np.random.Generator))
    ):
        raise TypeError("seed/rng must be an int, a numpy Generator or None.")
    rng = np.random.default_rng(source)

    mu0, mu1 = potential_outcome_means(X, setting)
    eps1 = rng.normal(0.0, NOISE_SD, size=len(mu1))
    eps0 = rng.normal(0.0, NOISE_SD, size=len(mu0))
    return mu0 + eps0, mu1 + eps1


# ============================================================
# DEMO
# ============================================================

if __name__ == "__main__":

    sys.path.append(str(OUTPUT_DIR))
    from covariates import (
        generate_independent_covariates,
        generate_correlated_covariates,
    )

    SAMPLE_SIZES = [500, 2500, 5000]
    rng = np.random.default_rng(RANDOM_SEED)

    with open(COEFFICIENTS_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "S1": S1_COEFFICIENTS,
            "baseline_S2_S4": BASELINE_COEFFICIENTS,
            "outcome_covariates": OUTCOME_COVARIATES,
            "coefficient_seed": COEFFICIENT_SEED,
            "baseline_seed": BASELINE_SEED,
            "note": (
                "S1: mu1=x'beta1, mu0=x'beta0, beta~Unif[1,30]. "
                "S2-S4: mu0=x'beta+5*x1 (beta~Unif[-5,5]), mu1=mu0+tau. "
                "S2 tau=8*x2; S3 tau=1+2*x2*x5; S4 tau=x1+log(1+exp(x2))."
            ),
        }, f, indent=2)
    print(f"Saved coefficients to: {COEFFICIENTS_JSON}")

    rows = []
    for n in SAMPLE_SIZES:
        covariate_sets = {
            "independent": generate_independent_covariates(n, 12, rng=rng),
            "correlated": generate_correlated_covariates(n, 12, rng=rng)[0],
        }
        for structure, X in covariate_sets.items():
            for setting in SETTINGS:
                tau = true_cate(X, setting)
                mu0, mu1 = potential_outcome_means(X, setting)
                assert np.allclose(mu1 - mu0, tau), "mu1 - mu0 != tau"
                rows.append({
                    "n": n, "covariates": structure, "setting": setting,
                    "mean_tau (ATE)": tau.mean(), "sd_tau": tau.std(),
                    "min_tau": tau.min(), "max_tau": tau.max(),
                    "sd_mu0": mu0.std(),
                })

    print("\nTrue CATE summary (all cells):")
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    X_check = generate_independent_covariates(5000, 12, rng=rng)
    for setting in SETTINGS:
        Y0, Y1 = generate_potential_outcomes(X_check, setting, rng=rng)
        mu0, mu1 = potential_outcome_means(X_check, setting)
        print(f"Noise check {setting}: sd eps1 = {(Y1 - mu1).std():.3f}, "
              f"sd eps0 = {(Y0 - mu0).std():.3f}")

    # --- Report: the fixed equations, identical in every run ---
    def _eq(name, coefs, extra=""):
        terms = " + ".join(f"{coefs[c]:.3f} {c}" for c in OUTCOME_COVARIATES)
        return f"{name}(X) = {terms}{extra}"

    b = BASELINE_COEFFICIENTS["beta"]
    b_s2 = dict(b)
    b_s2["X1"] = b["X1"] + BASELINE_X1_EXTRA   # merge the extra 5*x1

    lines = [
        "FIXED DATA-GENERATING EQUATIONS (same for every replication, n, structure)",
        "=" * 72,
        "S1 (complex linear)",
        _eq("mu_1", S1_COEFFICIENTS["beta1"]),
        _eq("mu_0", S1_COEFFICIENTS["beta0"]),
        "tau(X) = mu_1(X) - mu_0(X)",
        "",
        "S2-S4 share the baseline (the 5*x1 term is merged into the X1 coefficient):",
        _eq("mu_0", b_s2),
        "S2: tau(X) = 8 X2",
        "S3: tau(X) = 1 + 2 X2 X5",
        "S4: tau(X) = X1 + log(1 + exp(X2))",
        "mu_1(X) = mu_0(X) + tau(X)   for S2-S4",
        "=" * 72,
    ]
    text = "\n".join(lines)
    print("\n" + text)
    (OUTPUT_DIR / "cate_equations.txt").write_text(text, encoding="utf-8")
