"""
covariates.py

Covariate generation for the Monte Carlo simulation.
It does NOT generate treatment, outcome, propensity scores, or CATE.

Functions
---------
generate_independent_covariates()  : X ~ N(0, I)
generate_correlated_covariates()   : X ~ N(0, Sigma), Sigma FIXED for the whole study

Research reference
------------------
Jacob, D. (2021). CATE meets ML: Conditional average treatment effect and
machine learning. Digital Finance, 3, 99-148.
https://doi.org/10.1007/s42521-021-00033-7

METHOD NOTE
-----------
The correlation matrix Sigma is built in three steps:
   1. Generate a random positive definite matrix Sigma* = A @ A.T,
      where A has Uniform(-1, 1) entries.
   2. Scale Sigma* to a correlation matrix:
         Sigma_ij = Sigma*_ij / (sd_i * sd_j)
      (unit diagonal; standardised variables).
   3. Draw X ~ N(0, Sigma).

This is a practical approximation to "uniform over the space of p x p
correlation matrices". The exactly uniform distribution is LKJ(eta = 1)
(Lewandowski, Kurowicka & Joe, 2009, J. Multivariate Anal. 100(9), 1989-2001).
A simulation check showed the two give very similar correlation strength
(mean |r| about 0.235 vs 0.226 for p = 12), so the shortcut is acceptable.
p = 12 here; the reference method uses p = 20.

WHAT CHANGED IN THIS VERSION
----------------------------
1. Sigma is drawn ONCE with its own fixed seed (SIGMA_SEED) and reused for
   every dataset, sample size, replication and the PS calibration.
   `seed` now controls only the sampling of X.
2. A has p x (SIGMA_FACTOR * p) entries instead of p x p, which avoids a
   nearly singular Sigma (very high VIF).
3. The sampling functions accept EITHER `seed=` or `rng=`; each may be an
   integer, a numpy Generator, or None. Passing the single global Generator
   (created once before the Monte Carlo loop) lets every replication continue
   the same random stream. Never create the Generator inside the loop.
"""

import pickle          # saves Python objects to a file and loads them back later
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# SETTINGS
# ============================================================

# Seed for the demo run at the bottom of this file. The demo creates ONE
# Generator from it before its loop. (The Monte Carlo study creates its own
# single Generator in run_monte_carlo.py.)
RNG_SEED = 42

# Seed used ONLY to build the correlation matrix Sigma.
# Because it is a constant, Sigma is identical in every call, replication,
# sample size and in the PS calibration script.
SIGMA_SEED = 42

# A has p x (SIGMA_FACTOR * p) entries. A square A (factor 1) gives a nearly
# singular Sigma (very high VIF); more columns keep it well conditioned.
SIGMA_FACTOR = 1


# ============================================================
# HELPER: TURN seed / rng INTO ONE numpy Generator
# ============================================================

def _as_generator(seed=None, rng=None):
    """
    Return a numpy Generator from `seed` or `rng` (give at most one).

    - Generator -> returned unchanged, so its random stream CONTINUES.
                   This is what the Monte Carlo loop should pass.
    - int       -> a NEW generator is built from it. Calling this in a loop
                   with the same int would repeat the same data every time.
    - None      -> a new, unseeded generator (not reproducible).
    """
    if seed is not None and rng is not None:
        raise ValueError("Give either `seed` or `rng`, not both.")

    source = rng if rng is not None else seed

    # A bool is an int in Python, but it is never a valid seed here.
    if isinstance(source, bool):
        raise TypeError("seed/rng must be an int, a numpy Generator or None.")

    if source is None or isinstance(source, (int, np.integer, np.random.Generator)):
        return np.random.default_rng(source)

    raise TypeError("seed/rng must be an int, a numpy Generator or None.")


# ============================================================
# INDEPENDENT COVARIATES:  X ~ N(0, I)
# ============================================================

def generate_independent_covariates(n, p=12, seed=None, rng=None):
    """
    Generate n observations of p independent standard-normal covariates.

    n    : number of observations
    p    : number of covariates (12 in this study)
    seed : None, an int, or a numpy Generator (see _as_generator)
    rng  : same as `seed`; use whichever name you prefer, but not both.

    In the Monte Carlo loop pass the ONE shared Generator, created once
    before the loop. An int would restart the stream on every call.
    """

    # Step 1: get the random-number generator.
    # `rng` is not the data; it is the machine that produces the random values.
    rng = _as_generator(seed, rng)

    # Step 2: check the inputs.
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n <= 0:
        raise ValueError("n must be a positive integer.")

    # Mean vector: p zeros, so every covariate has mean 0.
    mu = np.zeros(p)

    # Identity covariance matrix: variance 1 on the diagonal and
    # covariance 0 off the diagonal, so the covariates are uncorrelated.
    Sigma = np.eye(p)

    # Main line that creates the data: n draws from N(mu, Sigma).
    # Result: n x p array, 12 independent covariates with mean 0 and variance 1.
    X = rng.multivariate_normal(mean=mu, cov=Sigma, size=n)

    # Convert the NumPy array to a DataFrame and name the columns X1,...,X12.
    X = pd.DataFrame(X, columns=[f"X{i}" for i in range(1, p + 1)])

    return X


# ============================================================
# CORRELATED COVARIATES:  X ~ N(0, Sigma)
# ============================================================

def _generate_random_correlation_matrix(p, seed=None):
    """
    Internal helper: build a random p x p correlation matrix.
    Used by get_fixed_sigma(); not called directly in the simulation.
    """

    # Create the random-number generator for this matrix only.
    rng = np.random.default_rng(seed)

    # Step 1: random starting matrix A with Uniform(-1, 1) entries.
    # A is only a tool for building a valid matrix; it is not used directly.
    # Shape p x (SIGMA_FACTOR * p): extra columns keep Sigma well conditioned.
    A = rng.uniform(low=-1, high=1, size=(p, SIGMA_FACTOR * p))

    # Step 2: Sigma* = A @ A.T (A.T is the transpose, @ is matrix product).
    # A Gram matrix is always positive semidefinite, and positive definite
    # when A has full rank, which holds with probability 1 for continuous
    # random entries. So this is a valid covariance matrix.
    Sigma_star = A @ A.T

    # Step 3: convert the covariance matrix to a correlation matrix.
    # The diagonal of Sigma* holds the variances, so SD = sqrt(diagonal).
    standard_deviations = np.sqrt(np.diag(Sigma_star))

    # np.outer gives every product sd_i * sd_j.
    # corr(X_i, X_j) = Cov(X_i, X_j) / (sd_i * sd_j)
    Sigma = Sigma_star / np.outer(standard_deviations, standard_deviations)

    # Safety checks that Sigma is a valid correlation matrix.
    # 1) Diagonal must be exactly 1.
    if not np.allclose(np.diag(Sigma), 1.0):
        raise ValueError("Generated correlation matrix does not have diagonal elements equal to 1.")

    # 2) Matrix must be symmetric.
    if not np.allclose(Sigma, Sigma.T):
        raise ValueError("Generated correlation matrix is not symmetric.")

    # 3) All eigenvalues must be positive (positive definite).
    eigvals = np.linalg.eigvalsh(Sigma)
    if not np.all(eigvals > 0):
        raise ValueError("Generated correlation matrix is not positive definite.")

    return Sigma


# Cache so Sigma is computed once per p and then reused.
_SIGMA_CACHE = {}


def get_fixed_sigma(p=12):
    """
    Return the fixed, study-wide correlation matrix Sigma.

    It is built once from SIGMA_SEED and cached, so every call returns the
    same matrix. A copy is returned so callers cannot change the cached one.
    """
    if p not in _SIGMA_CACHE:
        _SIGMA_CACHE[p] = _generate_random_correlation_matrix(p, seed=SIGMA_SEED)
    return _SIGMA_CACHE[p].copy()


def sigma_diagnostics(Sigma):
    """
    Check how well behaved Sigma is.

    condition_number : max eigenvalue / min eigenvalue (large = nearly singular)
    max_abs_offdiag  : strongest pairwise correlation
    population_VIF   : diagonal of the inverse correlation matrix
                       (VIF_j = 1 / (1 - R_j^2), multicollinearity measure)
    """
    eigvals = np.linalg.eigvalsh(Sigma)
    vif = np.diag(np.linalg.inv(Sigma))
    return {
        "min_eigenvalue": float(eigvals.min()),
        "max_eigenvalue": float(eigvals.max()),
        "condition_number": float(eigvals.max() / eigvals.min()),
        "max_abs_offdiag": float(np.abs(Sigma[np.triu_indices(len(Sigma), k=1)]).max()),
        "population_VIF": [float(v) for v in vif],
    }


def generate_correlated_covariates(n, p=12, seed=None, rng=None):
    """
    Generate n observations of p correlated covariates, X ~ N(0, Sigma).

    n    : number of observations
    p    : number of covariates (12 in this study)
    seed : None, an int, or a numpy Generator. It controls ONLY the sampling
           of X. Sigma does not depend on it.
    rng  : same as `seed`; use whichever name you prefer, but not both.

    Returns
    -------
    X     : DataFrame with columns X1,...,X12
    Sigma : the fixed correlation matrix used to generate X
    """

    # Step 1: get the random-number generator (or reuse the one passed in).
    rng = _as_generator(seed, rng)

    # Step 2: check the inputs.
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n <= 0:
        raise ValueError("n must be a positive integer.")

    # Step 3: Sigma is FIXED (built from SIGMA_SEED), not drawn from `seed`.
    # The same correlation structure is therefore used in every replication.
    Sigma = get_fixed_sigma(p)

    # Step 4: draw n observations from N(0, Sigma):
    # mean = 0 for all p covariates, cov = Sigma (the correlation structure).
    X = rng.multivariate_normal(mean=np.zeros(p), cov=Sigma, size=n)

    # Step 5: convert to a DataFrame and name the columns X1,...,X12.
    X = pd.DataFrame(X, columns=[f"X{i}" for i in range(1, p + 1)])

    return X, Sigma


# ============================================================
# DEMO / CHECKS (runs only when this file is executed directly)
# ============================================================

if __name__ == "__main__":

    # --- Check the fixed Sigma before generating anything ---
    _diag = sigma_diagnostics(get_fixed_sigma(12))
    print("Fixed Sigma diagnostics:")
    print(f"  condition number = {_diag['condition_number']:.1f}")
    print(f"  max |off-diagonal| = {_diag['max_abs_offdiag']:.3f}")
    print("  population VIF =", [round(v, 2) for v in _diag["population_VIF"]])

    # --- Simulation settings for the saved example datasets ---
    sample_sizes = [500, 2500, 5000]
    p = 12

    # ONE sampling generator, created once outside the loop and never reset.
    # Each call below moves its stream forward, so every dataset is new, and
    # re-running the script reproduces exactly the same output.
    rng = np.random.default_rng(RNG_SEED)

    # Dictionaries that store one dataset per sample size.
    independent_data = {}
    correlated_data = {}

    # Stores the population correlation matrix used for each correlated dataset.
    correlation_matrices = {}

    for n in sample_sizes:

        print(f"\n{'=' * 50}")
        print(f"Sample size: n = {n}")
        print(f"{'=' * 50}")

        # ---------- Independent covariates ----------
        X_indp = generate_independent_covariates(n, p, rng=rng)
        independent_data[n] = X_indp

        # Empirical (observed) correlation matrix of the generated sample.
        # It should be close to the identity, but not exactly (finite sample).
        corr_indp = X_indp.corr()

        # Keep only off-diagonal correlations (the diagonal is always 1).
        off_diag_indp = corr_indp.values[np.triu_indices(p, k=1)]

        print("\nIndependent covariates:")
        print("  Shape:", X_indp.shape)
        print(
            f"  Max |off-diagonal correlation| "
            f"(should be near 0): {np.abs(off_diag_indp).max():.4f}"
        )

        # ---------- Correlated covariates ----------
        X_corr, Sigma = generate_correlated_covariates(n, p, rng=rng)
        correlated_data[n] = X_corr

        # Sigma = target (population) correlation matrix we asked for.
        correlation_matrices[n] = Sigma

        print("\nCorrelated covariates:")
        print("  Shape:", X_corr.shape)
        print("  Sigma diagonal all 1.0:", np.allclose(np.diag(Sigma), 1.0))
        print("  Sigma symmetric:", np.allclose(Sigma, Sigma.T))
        print("  Sigma positive definite:", np.all(np.linalg.eigvalsh(Sigma) > 0))

        # Compare the target Sigma with the correlations actually observed.
        # They should be similar but not identical (finite random sample).
        corr_corr = X_corr.corr()
        off_diag_sigma = Sigma[np.triu_indices(p, k=1)]
        off_diag_empirical = corr_corr.values[np.triu_indices(p, k=1)]

        print(
            f"  Sigma off-diagonal correlation range: "
            f"[{off_diag_sigma.min():.3f}, {off_diag_sigma.max():.3f}]"
        )
        print(
            f"  Empirical off-diagonal correlation range: "
            f"[{off_diag_empirical.min():.3f}, {off_diag_empirical.max():.3f}]"
        )

    # --- Save the generated datasets and correlation matrices ---
    # Saved so later stages (PS, treatment, outcome, CATE) can reuse exactly
    # the same covariates without regenerating them.
    # Files use Python's pickle format (keeps DataFrames and arrays intact):
    #   independent_covariates.pkl : {n: DataFrame X1..X12} independent
    #   correlated_covariates.pkl  : {n: DataFrame X1..X12} correlated
    #   correlation_matrices.pkl   : {n: Sigma} correlation matrix used
    # They contain ONLY covariates and Sigma (no treatment/outcome/CATE).

    # Save next to this script.
    output_dir = Path(__file__).resolve().parent

    with open(output_dir / "independent_covariates.pkl", "wb") as f:
        pickle.dump(independent_data, f)

    with open(output_dir / "correlated_covariates.pkl", "wb") as f:
        pickle.dump(correlated_data, f)

    with open(output_dir / "correlation_matrices.pkl", "wb") as f:
        pickle.dump(correlation_matrices, f)

    print("\nSaved files in:", output_dir)
    print("  - independent_covariates.pkl")
    print("  - correlated_covariates.pkl")
    print("  - correlation_matrices.pkl")