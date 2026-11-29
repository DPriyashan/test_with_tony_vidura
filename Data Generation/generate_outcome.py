"""
generate_outcome.py

Potential outcomes and observed outcome for the Monte Carlo study.

    Y_i(1) = mu1(X_i) + eps_i(1)
    Y_i(0) = mu0(X_i) + eps_i(0)
    eps_i(1), eps_i(0) ~ iid N(0, 1), independent of X_i and of D_i

    D_i ~ Bernoulli(e(X_i))                (generate_treatment.py)

    Y_i = D_i Y_i(1) + (1 - D_i) Y_i(0)    (observed outcome)

    True CATE: tau(X_i) = mu1(X_i) - mu0(X_i)   (generate_cate.py)

mu0 and mu1 come from generate_cate.py (setting S1, complex linear). The
coefficients behind them are fixed for the whole study.

Random numbers
--------------
This file creates NO seeds. The only random part is the outcome noise, and it
is drawn from the generator passed in as `rng`. In the Monte Carlo study this
is the ONE global generator, created once before the replication loop and
never reset, so every replication gets new noise and the whole run is exactly
reproducible.

Usage inside the Monte Carlo (one generator, created once outside the loops):

    rng = np.random.default_rng(BASE_SEED)          # once, before the loops

    for each replication:
        structure = "correlated"                    # or "independent"

        # Step 1: covariates (only this step depends on the structure).
        if structure == "independent":
            X = generate_independent_covariates(n, 12, rng=rng)
        else:
            X = generate_correlated_covariates(n, 12, rng=rng)[0]   # [0] = data,
                                                                    # [1] = Sigma

        # Step 2: true propensity score e(X), using the fixed coefficients
        # calibrated for this covariate structure (no randomness).
        e = true_propensity_score(X, structure)

        # Step 3: treatment D ~ Bernoulli(e), from the same generator.
        D = draw_treatment(e, rng)

        # Step 4: potential outcomes and observed outcome
        # Y = D*Y1 + (1-D)*Y0, noise from the same generator.
        # "S1" = complex linear outcome model.
        out = generate_outcome(X, D, "S1", rng)

        # What you get back:
        #   out["Y"]   observed outcome -> used to FIT the meta-learners (with X, D)
        #   out["tau"] true CATE        -> used to EVALUATE the estimates (never to fit)
"""

# ============================================================
# IMPORTS
# ============================================================

import numpy as np

# Fixed S1 outcome model (coefficients are fixed for the whole study).
from generate_cate import potential_outcome_means


# ============================================================
# SETTINGS
# ============================================================

# Standard deviation of the outcome noise (Kunzel et al.: N(0, 1)).
NOISE_SD = 1.0


# ============================================================
# OUTCOME GENERATION
# ============================================================

# Default setting is "S1", the only outcome setting in generate_cate.py.
# The old "SI2" / "SI3" labels raise a ValueError there.
def generate_outcome(X, D, setting="S1", rng=None, noise_sd=NOISE_SD):
    """
    Return a dict with the observed outcome and all potential quantities.

    X       : covariate DataFrame
    D       : 0/1 treatment array
    setting : "S1"
    rng     : numpy Generator used ONLY for the noise (required). Pass the
              shared global generator so its stream keeps moving forward.
    """

    # Step 1: check the generator. The noise must come from an explicit
    # generator so every Monte Carlo replication is reproducible. Without this
    # check a missing rng would fail later with an unclear error.
    if rng is None:
        raise ValueError("rng is required: pass the shared np.random.Generator.")

    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng must be a numpy.random.Generator, e.g. np.random.default_rng(seed)."
        )

    # Step 2: noise-free expected outcomes mu0(X), mu1(X) from the fixed S1
    # model (no randomness here).
    mu0, mu1 = potential_outcome_means(X, setting)
    n = len(mu0)

    # Step 3: validate treatment before it is used. A D of the wrong length
    # would silently broadcast or raise a confusing shape error, and values
    # other than 0/1 would make Y = D*Y1 + (1-D)*Y0 meaningless.
    D = np.asarray(D)

    if D.shape != (n,):
        raise ValueError(f"D must have shape ({n},), got {D.shape}.")

    if not np.all(np.isin(D, [0, 1])):
        raise ValueError("D must contain only 0 and 1.")

    # Step 4: draw SEPARATE noise for each potential outcome, so eps(1) and
    # eps(0) are independent. One value per individual.
    eps1 = rng.normal(0.0, noise_sd, size=n)
    eps0 = rng.normal(0.0, noise_sd, size=n)

    # Step 5: potential outcomes = mean + noise.
    y1 = mu1 + eps1
    y0 = mu0 + eps0

    # Step 6: observed outcome. Each individual shows only the potential
    # outcome of the treatment they actually received.
    y = D * y1 + (1 - D) * y0

    # Step 7: return everything. Y is used to FIT the estimators; tau (the
    # true CATE) is used only to EVALUATE them.
    return {
        "Y": y,
        "Y1": y1,
        "Y0": y0,
        "mu0": mu0,
        "mu1": mu1,
        "tau": mu1 - mu0,
    }


# ============================================================
# DEMO / CHECKS (runs only when this file is executed directly)
# ============================================================

if __name__ == "__main__":

    import sys
    from pathlib import Path

    # Make the other project files importable.
    here = Path(__file__).resolve().parent
    sys.path.append(str(here))
    sys.path.append(str(here / "corrected"))

    from covariates import (
        generate_independent_covariates,
        generate_correlated_covariates,
    )
    from generate_treatment import true_propensity_score, draw_treatment

    n, seed = 5000, 42

    # ONE generator for the whole demo, created once and never reset.
    rng = np.random.default_rng(seed)

    for structure in ("independent", "correlated"):

        # Covariates, from the shared generator.
        if structure == "independent":
            X = generate_independent_covariates(n, 12, rng=rng)
        else:
            X = generate_correlated_covariates(n, 12, rng=rng)[0]

        # True propensity score, then treatment from the same generator.
        e = true_propensity_score(X, structure)
        D = draw_treatment(e, rng)

        # Only setting S1 is used in this study.
        for setting in ("S1",):

            # Outcome noise from the same generator.
            out = generate_outcome(X, D, setting, rng)

            print(f"{structure:11s} {setting}: treated share = {D.mean():.3f}, "
                  f"mean Y = {out['Y'].mean():8.3f}, sd Y = {out['Y'].std():7.3f}, "
                  f"mean tau = {out['tau'].mean():6.3f}, "
                  f"noise sd check = {(out['Y1'] - out['mu1']).std():.3f}")