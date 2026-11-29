"""
treatment_outcome.py

Combines covariate generation, true propensity-score calculation,
treatment assignment, and outcome generation into one dataset.

Supported configurations:
    Covariate structures: independent, correlated
    CATE settings: S1 (complex linear), S2, S3, S4 (see generate_cate.py)

Random numbers
--------------
This file creates NO seeds of its own. One numpy Generator drives every random
step, one after another: covariates, then treatment, then outcome noise.
Create that generator ONCE, before any loop, and pass it in as `rng`; its
stream keeps moving forward, so every dataset is new and the whole run is
exactly reproducible. (An integer `seed` is accepted only for a stand-alone
single dataset: it builds a new generator from that integer.)
"""

# ============================================================
# 1. IMPORTS AND IMPORT PATH
# ============================================================

from pathlib import Path
import sys

import numpy as np
import pandas as pd

# Make the other project files importable (same folder as this script).
SCRIPT_DIR = Path(__file__).resolve().parent

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


# ============================================================
# 2. IMPORT EXISTING FUNCTIONS
# ============================================================

from covariates import (
    generate_independent_covariates,
    generate_correlated_covariates,
)

from generate_treatment import (
    true_propensity_score,
    draw_treatment,
)

from generate_outcome import generate_outcome

# The CATE settings that exist in generate_cate.py: S1, S2, S3, S4.
from generate_cate import SETTINGS


# ============================================================
# 3. GENERATE ONE COMPLETE DATASET
# ============================================================

def generate_dataset(n, structure, setting="S1", seed=None, rng=None):
    """
    Generate one complete dataset for a Monte Carlo scenario.

    Parameters
    ----------
    n : int
        Sample size, e.g. 500, 2500, or 5000.

    structure : str
        'independent' or 'correlated'.

    setting : str
        One of generate_cate.SETTINGS: 'S1' (complex linear), 'S2', 'S3', 'S4'.

    rng : numpy.random.Generator
        The ONE shared generator, created once outside all loops, e.g.
        rng = np.random.default_rng(42). It is used for the covariates, the
        treatment and the outcome noise in that order. Pass the same object in
        every call so its stream keeps moving forward.

    seed : int, optional
        Only for a stand-alone single dataset. Builds a new generator from the
        integer. Do not use it inside a loop: the same integer would give the
        same dataset every time. Give either `seed` or `rng`, not both.

    Returns
    -------
    pandas.DataFrame
        X1-X12, e_X, CATE_true, D, mu0_X, mu1_X, Y.
    """

    # --------------------------------------------------------
    # Step 0: validate inputs and get the random-number generator
    # --------------------------------------------------------

    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n <= 0:
        raise ValueError("n must be a positive integer.")

    if structure not in ("independent", "correlated"):
        raise ValueError(
            "structure must be 'independent' or 'correlated'."
        )

    # Only the settings defined in generate_cate.py are allowed.
    if setting not in SETTINGS:
        raise ValueError(f"setting must be one of {SETTINGS}, got {setting!r}.")

    # Use the shared Generator as it is (its stream continues). An integer
    # seed builds a new generator; giving both is an error.
    if seed is not None and rng is not None:
        raise ValueError("Give either `seed` or `rng`, not both.")

    source = rng if rng is not None else seed

    if isinstance(source, bool) or not (
        source is None
        or isinstance(source, (int, np.integer, np.random.Generator))
    ):
        raise TypeError("seed/rng must be an int, a numpy Generator or None.")

    rng = np.random.default_rng(source)

    # --------------------------------------------------------
    # Step 1: generate covariates (the structure decides the function)
    # --------------------------------------------------------

    if structure == "independent":
        X = generate_independent_covariates(n=n, p=12, rng=rng)
    else:
        # [0] = the data, [1] = the fixed correlation matrix Sigma.
        X = generate_correlated_covariates(n=n, p=12, rng=rng)[0]

    # Check the covariates are a DataFrame with the expected columns.
    if not isinstance(X, pd.DataFrame):
        raise TypeError(
            "Covariate generation must return a pandas DataFrame."
        )

    expected_covariates = [f"X{i}" for i in range(1, 13)]

    missing = [
        col for col in expected_covariates
        if col not in X.columns
    ]

    if missing:
        raise ValueError(
            f"Missing covariate columns: {missing}"
        )

    X = X[expected_covariates].copy()

    # --------------------------------------------------------
    # Step 2: calculate the TRUE propensity score (no randomness)
    # --------------------------------------------------------

    e = np.asarray(
        true_propensity_score(X, structure),
        dtype=float,
    )

    if len(e) != n:
        raise ValueError("Propensity-score length does not match n.")

    if not np.all(np.isfinite(e)) or np.any((e < 0) | (e > 1)):
        raise ValueError("Invalid propensity-score probabilities.")

    # --------------------------------------------------------
    # Step 3: generate treatment D ~ Bernoulli(e), same generator
    # --------------------------------------------------------

    D = draw_treatment(e, rng)

    D = np.asarray(D, dtype=int)

    if len(D) != n or not np.all(np.isin(D, [0, 1])):
        raise ValueError("Treatment must contain n binary values.")

    # --------------------------------------------------------
    # Step 4: generate outcomes (noise from the same generator)
    # --------------------------------------------------------

    outcome = generate_outcome(
        X=X,
        D=D,
        setting=setting,
        rng=rng,
    )

    # --------------------------------------------------------
    # Step 5: assemble the dataset
    # --------------------------------------------------------

    dataset = X.copy()

    dataset["e_X"] = e                        # true propensity score
    dataset["CATE_true"] = outcome["tau"]     # true CATE
    dataset["D"] = D                          # treatment
    dataset["mu0_X"] = outcome["mu0"]         # E[Y(0) | X]
    dataset["mu1_X"] = outcome["mu1"]         # E[Y(1) | X]
    dataset["Y"] = outcome["Y"]               # observed outcome

    # Confirm the expected number of observations.
    assert len(dataset) == n

    return dataset


# ============================================================
# 4. SIMPLE TEST (runs only when this file is executed directly)
# ============================================================

if __name__ == "__main__":

    # ONE generator, created once and never reset.
    rng = np.random.default_rng(42)

    test_data = generate_dataset(
        n=500,
        structure="independent",
        setting="S1",
        rng=rng,
    )

    print("\nDataset generated successfully.")
    print("Shape:", test_data.shape)
    print("\nFirst five rows:")
    print(test_data.head())
    print("\nColumns:")
    print(test_data.columns.tolist())
    print("\nTreatment proportion:", test_data["D"].mean())
    print("Mean true CATE:", test_data["CATE_true"].mean())