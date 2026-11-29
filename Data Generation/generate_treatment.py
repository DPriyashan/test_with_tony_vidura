"""
generate_treatment.py

Treatment generation for the Monte Carlo study (data generation only).
Applies the FIXED true logistic propensity-score model to any covariate set
and draws treatment from it. Nothing is estimated here; the working
(estimated) PS models are fitted later, separately.

    e(X) = expit(beta0 + beta1 X1 + ... + beta7 X7
                 + beta12 X1*X2 + beta36 X3*X6)

Coefficients (including beta0) come from ps_coefficients.json, written by
calibrate_ps_coefficients.py. Nothing is estimated here.

Random numbers
--------------
This file creates NO random numbers and NO seeds of its own.
draw_treatment() uses only the generator that the caller passes in. In the
Monte Carlo study this is the single global generator, created once before
the replication loop and never reset.

Usage inside each Monte Carlo replication:
    X = generate_correlated_covariates(n, p, rng=rng)[0]
    e = true_propensity_score(X, "correlated")
    D = draw_treatment(e, rng)
"""

# ============================================================
# IMPORTS
# ============================================================

import json
from pathlib import Path

import numpy as np

# Applies the logistic transformation: expit(eta) = 1 / (1 + exp(-eta)).
from scipy.special import expit


# ============================================================
# LOAD THE FIXED TRUE PS COEFFICIENTS (once, when the file is imported)
# ============================================================

# ps_coefficients.json sits in the same folder as this script and is written
# by calibrate_ps_coefficients.py. It holds two coefficient sets:
#   - "independent": for independent covariates
#   - "correlated" : for correlated covariates
# so treatment assignment uses the set that matches the covariate structure.
_JSON = Path(__file__).resolve().parent / "ps_coefficients.json"
_PARAMS = json.loads(_JSON.read_text(encoding="utf-8"))


# ============================================================
# STEP 1: TRUE PROPENSITY SCORE e(X)
# ============================================================

def true_propensity_score(X, structure):
    """
    Return the true propensity score e(X) as a numpy array.

    X         : DataFrame with columns X1,...,X12
    structure : 'independent' or 'correlated'
    """

    # Step 1a: pick the fixed coefficients for this covariate structure.
    b = _PARAMS[structure]["coefficients"]

    # Step 1b: linear predictor eta (the log-odds of treatment).
    eta = (
        # Intercept (calibrated so the mean propensity score is 0.5).
        b["beta0"]

        # Main effects of the confounders X1-X5
        # (they affect both treatment and outcome).
        + b["X1"] * X["X1"] + b["X2"] * X["X2"] + b["X3"] * X["X3"]
        + b["X4"] * X["X4"] + b["X5"] * X["X5"]

        # Main effects of the treatment-only covariates X6-X7
        # (they affect treatment only, not the outcome).
        + b["X6"] * X["X6"] + b["X7"] * X["X7"]

        # Interaction: confounder x confounder.
        + b["X1_X2"] * X["X1"] * X["X2"]

        # Interaction: confounder x treatment-only.
        + b["X3_X6"] * X["X3"] * X["X6"]
    )

    # Step 1c: logistic transformation, with NO clipping.
    # expit(eta) turns the log-odds into a probability between 0 and 1.
    # These exact values are used to generate treatment, so the treatment
    # mechanism is the pure logistic model.
    return np.asarray(expit(np.asarray(eta)))


# ============================================================
# STEP 2: DRAW TREATMENT D ~ Bernoulli(e)
# ============================================================

def draw_treatment(e, rng):
    """
    Draw binary treatment D ~ Bernoulli(e).

    e   : true propensity scores from true_propensity_score()
    rng : numpy Generator passed in by the caller. Pass the SAME shared
          generator in every replication so its stream keeps moving forward.
          Do not create or reset it here.
    """

    # Each unit is treated (1) with probability e_i, otherwise control (0).
    return rng.binomial(1, e)