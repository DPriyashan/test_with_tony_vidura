
"""
simulation/generate_replicate.py

Generate one Monte Carlo replicate using the new six-step DGP.

Steps
-----
1. Generate covariates X1-X12.
2. Calculate the true propensity score e(X).
3. Assign treatment A ~ Bernoulli(e(X)).
4. Generate both potential outcomes Y0 and Y1.
5. Calculate true CATE: tau(X) = mu1(X) - mu0(X).
6. Generate observed outcome using the switching equation.

Data-generation modules are located in:
    Data Generation/
        covariates.py
        generate_treatment.py
        generate_cate.py
        generate_outcome.py
        ps_coefficients.json

This script does not estimate propensity-score or outcome models.

WHERE TO SAVE IT
----------------
    project_root/simulation/generate_replicate.py

PURPOSE
-------
Creates ONE simulated dataset (one Monte Carlo replicate) with known truth: the
true propensity score, both potential outcomes, the true CATE and the observed
outcome. It is the link between the Data Generation folder and the simulation.

HOW IT CONNECTS TO THE OTHER SCRIPTS
------------------------------------
  Imports    Data Generation/covariates.py          X1-X12 (independent / correlated)
             Data Generation/generate_treatment.py  true PS and treatment draw
             Data Generation/generate_outcome.py    potential outcomes and CATE
             (they read ps_coefficients.json and the setting S1-S4)
  Called by  simulation/run_monte_carlo.py (generate_cell_datasets), once per
             replication, always with the SAME rng (created once, never reseeded).
  Returns    a dictionary: X, e_true, A, mu0, mu1, Y0, Y1, Y, cate_true,
             individual_effect. run_monte_carlo.py uses X, A (treatment),
             Y and cate_true; e_true is returned but not used by run_monte_carlo.py.

WHAT THIS CODE DOES NOT DO
--------------------------
  * It does not estimate a propensity score or any outcome model.
  * It does not set or reset a seed: randomness comes from the rng passed in.
  * It does not depend on the propensity-score scenario: the data are the same
    for S01 ... S09 (only the working PS model changes).

STEPS INSIDE generate_replicate
-------------------------------
  0 check inputs; 1 covariates; 2 true PS; 3 draw treatment A; 4 potential
  outcomes; 5 true CATE = mu1 - mu0; 6 observed Y = A*Y1 + (1-A)*Y0; then final
  checks and return.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS AND IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_GENERATION_DIR = PROJECT_ROOT / "Data Generation"

if not DATA_GENERATION_DIR.is_dir():
    raise FileNotFoundError(
        "Cannot find the data-generation directory:\n"
        f"{DATA_GENERATION_DIR}\n"
        "Check the folder name and project location."
    )

# Ensure Python can import modules from "Data Generation".
if str(DATA_GENERATION_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_GENERATION_DIR))

from covariates import (
    generate_independent_covariates,
    generate_correlated_covariates,
)
from generate_treatment import (
    true_propensity_score,
    draw_treatment,
)
from generate_outcome import generate_outcome


# ============================================================
# VALID OPTIONS
# ============================================================

VALID_SCENARIOS = {"independent", "correlated"}
VALID_SETTINGS = {"S1", "S2", "S3", "S4"}


# ============================================================
# GENERATE ONE REPLICATE
# ============================================================

def generate_replicate(
    scenario,
    n,
    rng,
    setting="S1",
    p=12,
    noise_sd=1.0,
):
    """
    Generate one complete Monte Carlo replicate.

    Parameters
    ----------
    scenario : {"independent", "correlated"}
        Covariate structure.
    n : int
        Number of observations.
    rng : numpy.random.Generator
        The ONE global generator, created once outside all loops, e.g.
        ``rng = np.random.default_rng(2026)``. Covariates, treatment and
        outcome noise are all drawn from it, so each call (replication)
        continues the same stream and gets a different dataset. An int is
        also accepted for stand-alone tests (a new generator is made).
    setting : {"S1", "S2", "S3", "S4"}
        Potential-outcome/CATE specification.
    p : int, default=12
        Number of covariates. The current DGP requires 12.
    noise_sd : float, default=1.0
        Standard deviation of each potential-outcome error.

    Returns
    -------
    dict
        X                  : Covariate DataFrame
        e_true             : True propensity scores
        A                  : Binary treatment assignment
        mu0                : Untreated potential-outcome mean
        mu1                : Treated potential-outcome mean
        Y0                 : Untreated potential outcome
        Y1                 : Treated potential outcome
        Y                  : Observed outcome
        cate_true          : True CATE, mu1 - mu0
        individual_effect  : Realized individual effect, Y1 - Y0
    """

    # --------------------------------------------------------
    # STEP 0: VALIDATE INPUTS
    # --------------------------------------------------------

    if scenario not in VALID_SCENARIOS:
        raise ValueError(
            f"scenario must be one of {sorted(VALID_SCENARIOS)}; "
            f"received {scenario!r}."
        )

    if setting not in VALID_SETTINGS:
        raise ValueError(
            f"setting must be one of {sorted(VALID_SETTINGS)}; "
            f"received {setting!r}."
        )

    if (
        isinstance(n, (bool, np.bool_))
        or not isinstance(n, (int, np.integer))
        or n <= 0
    ):
        raise ValueError("n must be a positive integer.")

    if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool):
        rng = np.random.default_rng(int(rng))

    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng must be a numpy.random.Generator "
            "(np.random.default_rng(seed)) created once outside the loops."
        )

    if p != 12:
        raise ValueError("The current DGP requires p=12.")

    if (
        isinstance(noise_sd, (bool, np.bool_))
        or not np.isscalar(noise_sd)
        or not np.isfinite(noise_sd)
        or noise_sd < 0
    ):
        raise ValueError("noise_sd must be finite and non-negative.")

    n = int(n)
    noise_sd = float(noise_sd)

    # One stream for everything: covariates, then treatment, then noise.
    # No seed is set or reset here.
    treatment_rng = rng
    outcome_rng = rng

    # --------------------------------------------------------
    # STEP 1: GENERATE COVARIATES X1-X12
    # --------------------------------------------------------

    if scenario == "independent":
        X = generate_independent_covariates(
            n=n,
            p=p,
            rng=rng,
        )

    else:
        correlated_result = generate_correlated_covariates(
            n=n,
            p=p,
            rng=rng,
        )

        # Support generators that return either X directly
        # or a tuple whose first element is X.
        if isinstance(correlated_result, tuple):
            X = correlated_result[0]
        else:
            X = correlated_result

    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            "The covariate generator must return a pandas DataFrame."
        )

    expected_columns = [f"X{i}" for i in range(1, p + 1)]

    missing_columns = [
        col for col in expected_columns if col not in X.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Generated covariates are missing: {missing_columns}"
        )

    X = X.loc[:, expected_columns].copy()

    if len(X) != n:
        raise ValueError(
            f"Expected {n} observations but received {len(X)}."
        )

    if not np.all(np.isfinite(X.to_numpy(dtype=float))):
        raise ValueError(
            "Generated covariates contain non-finite values."
        )

    # --------------------------------------------------------
    # STEP 2: COMPUTE TRUE PROPENSITY SCORE e(X)
    # --------------------------------------------------------

    # Uses the fixed logistic PS coefficients from
    # Data Generation/ps_coefficients.json.
    e_true = np.asarray(
        true_propensity_score(X, scenario),
        dtype=float,
    )

    if e_true.shape != (n,):
        raise ValueError(
            f"Expected propensity-score shape ({n},); "
            f"received {e_true.shape}."
        )

    if (
        not np.all(np.isfinite(e_true))
        or np.any(e_true < 0)
        or np.any(e_true > 1)
    ):
        raise ValueError(
            "True propensity scores must be finite and "
            "between zero and one."
        )

    # --------------------------------------------------------
    # STEP 3: ASSIGN BINARY TREATMENT A
    # --------------------------------------------------------

    A = np.asarray(
        draw_treatment(e=e_true, rng=treatment_rng),
        dtype=int,
    )

    if A.shape != (n,) or not np.all((A == 0) | (A == 1)):
        raise ValueError(
            "Treatment assignment must be a binary array of length n."
        )

    # --------------------------------------------------------
    # STEP 4: GENERATE BOTH POTENTIAL OUTCOMES
    # --------------------------------------------------------

    outcome = generate_outcome(
        X=X,
        D=A,
        setting=setting,
        rng=outcome_rng,
        noise_sd=noise_sd,
    )

    required_outcome_keys = {"Y0", "Y1", "mu0", "mu1"}
    missing_keys = required_outcome_keys.difference(outcome)

    if missing_keys:
        raise KeyError(
            f"generate_outcome did not return: {sorted(missing_keys)}"
        )

    Y0 = np.asarray(outcome["Y0"], dtype=float)
    Y1 = np.asarray(outcome["Y1"], dtype=float)
    mu0 = np.asarray(outcome["mu0"], dtype=float)
    mu1 = np.asarray(outcome["mu1"], dtype=float)

    # --------------------------------------------------------
    # STEP 5: COMPUTE TRUE CATE
    # --------------------------------------------------------

    # The true CATE is the difference in conditional means.
    cate_true = mu1 - mu0

    # This realized difference includes the two outcome errors.
    individual_effect = Y1 - Y0

    # --------------------------------------------------------
    # STEP 6: COMPUTE OBSERVED OUTCOME
    # --------------------------------------------------------

    # Switching equation:
    # Y = A*Y1 + (1-A)*Y0
    Y = A * Y1 + (1 - A) * Y0

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    arrays = {
        "mu0": mu0,
        "mu1": mu1,
        "Y0": Y0,
        "Y1": Y1,
        "Y": Y,
        "cate_true": cate_true,
        "individual_effect": individual_effect,
    }

    for name, values in arrays.items():
        if values.shape != (n,):
            raise ValueError(
                f"{name} must have shape ({n},); "
                f"received {values.shape}."
            )

        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"{name} contains non-finite values."
            )

    expected_Y = np.where(A == 1, Y1, Y0)

    if not np.allclose(Y, expected_Y):
        raise RuntimeError(
            "Observed outcome does not satisfy the switching equation."
        )

    # --------------------------------------------------------
    # RETURN COMPLETE REPLICATE
    # --------------------------------------------------------

    return {
        "X": X,
        "e_true": e_true,
        "A": A,
        "mu0": mu0,
        "mu1": mu1,
        "Y0": Y0,
        "Y1": Y1,
        "Y": Y,
        "cate_true": cate_true,
        "individual_effect": individual_effect,
    }


# ============================================================
# BASIC TEST WHEN RUN DIRECTLY
# ============================================================

if __name__ == "__main__":

    print("Testing generate_replicate.py")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Data-generation folder: {DATA_GENERATION_DIR}")

    for scenario in ("independent", "correlated"):
        for setting in ("S1", "S2", "S3", "S4"):

            result = generate_replicate(
                scenario=scenario,
                n=500,
                rng=np.random.default_rng(2026),
                setting=setting,
            )

            X = result["X"]
            A = result["A"]
            Y = result["Y"]
            cate = result["cate_true"]

            print("\n" + "=" * 55)
            print(f"Covariate structure : {scenario}")
            print(f"Outcome setting     : {setting}")
            print(f"Sample size         : {len(X)}")
            print(f"Number treated      : {A.sum()}")
            print(f"Number control      : {(A == 0).sum()}")
            print(
                "Mean true PS        : "
                f"{result['e_true'].mean():.4f}"
            )
            print(f"Mean observed Y     : {Y.mean():.4f}")
            print(f"Mean true CATE      : {cate.mean():.4f}")
            print(f"SD true CATE        : {cate.std():.4f}")
            print("Switching equation  : verified")

    print("\nAll replicate tests completed successfully.")
