"""
simulation/fit_estimators.py

Fit all four CATE estimators for one Monte Carlo replicate:
    - AIPW                      (uses the supplied scenario propensity scores)
    - X-Learner, R-Learner, DR-Learner, Causal Forest, Double ML
                                (fit their own scenario-specific propensity
                                 model from the scenario's PS terms)

Research design
---------------
Only the propensity-score specification varies across misspecification
scenarios. The outcome / CATE models of every estimator use X1-X5 and
X8-X12 only; the treatment-only covariates X6 and X7 enter the propensity
model only (OUTCOME_FEATURES in _ps_wrapper.py).

This module does not calculate metrics. It returns individual-level CATE
predictions, one array per estimator, in ESTIMATOR_NAMES order.

Interface expected by run_monte_carlo.py:
    fit_all_estimators(X, D, Y, ps_hat, random_state, scenario)
where `scenario` is a key of SCENARIO_DEFINITIONS in
misspecification/build_ps_scenarios.py (e.g. "S02" or "S04_1").

WHERE TO SAVE IT
----------------
    project_root/simulation/fit_estimators.py

NOTE: the first lines of this docstring say "four estimators"; the file now
fits SIX (AIPW, X-, R-, DR-Learner, Causal Forest, Double ML).

PURPOSE
-------
The bridge between the simulation and the estimators. For ONE replicate it
builds every estimator with the same settings, fits it, and returns each
estimator's CATE estimate for every person. It also checks that the scenario
definitions in two files agree, and times each estimator.

HOW INPUTS ARRIVE
-----------------
run_monte_carlo.run_one_replicate passes:
    X             covariates X1-X12 (DataFrame)
    D, Y          treatment (0/1) and observed outcome
    ps_hat        estimated propensity score for the scenario (used by AIPW)
    random_state  the replication's fit seed
    scenario      scenario ID, e.g. "S02"
    forest_params tuned n_estimators / min_samples_leaf / max_features
The true PS and true CATE never come in here.

HOW IT CONNECTS TO THE OTHER SCRIPTS
------------------------------------
  Called by   simulation/run_monte_carlo.py (run_one_replicate)
  Calls       estimators/classical/aipw.py        estimate_aipw
              estimators/causal_ml/x_learner.py, r_learner.py, dr_learner.py,
              causal_forest.py, double_ml.py      the five learner classes
                                                  (each: fit(X, D, Y), predict_cate(X))
  Checks      estimators/causal_ml/_ps_wrapper.py (PS_SCENARIOS, MODEL_CLASS_BY_SCENARIO)
              against misspecification/build_ps_scenarios.py
              (SCENARIO_DEFINITIONS, working_ps_terms); stops if they differ.
  Result goes to   run_monte_carlo.py, then metrics.py (compared with CATE_true).

WHAT THIS CODE DOES NOT DO
--------------------------
  * It does not compute metrics, generate data, or tune hyperparameters.
  * It does not choose the PS scenario or estimate ps_hat (run_monte_carlo.py does).
  * The causal-ML learners do not reuse ps_hat: each fits its own PS model.
  * Confidence intervals are off in the main study (ci_native / ci_bootstrap
    are switched off in run_monte_carlo.py).

FUNCTION MAP
------------
  _scenario_terms      PS terms for a scenario, checked against _ps_wrapper.py
  _prepare_covariates  turns X into a validated DataFrame
  _aipw_cate           runs AIPW and returns its CATE per row
  _bootstrap_interval  optional bootstrap confidence interval (not used by default)
  fit_all_estimators   fits the six estimators, times them, returns the CATEs
"""

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from estimators.classical.aipw import estimate_aipw
from estimators.causal_ml.x_learner import XLearnerEstimator
from estimators.causal_ml.r_learner import RLearnerEstimator
from estimators.causal_ml.dr_learner import DRLearnerEstimator
from estimators.causal_ml.causal_forest import CausalForestEstimator
from estimators.causal_ml.double_ml import DoubleMLEstimator
from estimators.causal_ml._ps_wrapper import (
    PS_SCENARIOS, OUTCOME_FEATURES, MODEL_CLASS_BY_SCENARIO,
)
from misspecification.build_ps_scenarios import (
    SCENARIO_DEFINITIONS,
    working_ps_terms,
)


ESTIMATOR_NAMES = [
    "AIPW",
    "X-Learner",
    "R-Learner",
    "DR-Learner",
    "Causal Forest",
    "Double ML",
]


# ---------------------------------------------------------------------
# Scenario handling
# ---------------------------------------------------------------------

def _scenario_terms(scenario):
    """
    Return (scenario id, ordered PS terms) for a scenario.

    The single source of truth is build_ps_scenarios.py. The copy in
    _ps_wrapper.PS_SCENARIOS is checked against it.
    """
    if scenario not in SCENARIO_DEFINITIONS:
        raise ValueError(
            f"Unknown scenario {scenario!r}. "
            f"Valid scenarios: {list(SCENARIO_DEFINITIONS)}"
        )

    mains, interactions = working_ps_terms(scenario)
    terms = list(mains) + list(interactions)

    registered = PS_SCENARIOS.get(scenario)

    if registered is None or list(registered) != terms:
        raise ValueError(
            f"PS terms for {scenario} differ between build_ps_scenarios.py "
            "and _ps_wrapper.PS_SCENARIOS.\n"
            f"build_ps_scenarios: {terms}\n"
            f"_ps_wrapper:        {registered}"
        )

    expected_class = SCENARIO_DEFINITIONS[scenario]["model_class"]
    registered_class = MODEL_CLASS_BY_SCENARIO.get(scenario, "logit")

    if registered_class != expected_class:
        raise ValueError(
            f"PS model class for {scenario} differs: build_ps_scenarios="
            f"{expected_class!r}, _ps_wrapper={registered_class!r}."
        )

    return scenario, terms


# ---------------------------------------------------------------------
# Covariate preparation
# ---------------------------------------------------------------------

def _prepare_covariates(X):
    """Convert the full covariate matrix to a validated DataFrame."""
    if isinstance(X, pd.DataFrame):
        X_df = X.copy()
    else:
        try:
            X_array = np.asarray(X, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("X must contain numeric values.") from exc

        if X_array.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        X_df = pd.DataFrame(
            X_array,
            columns=[f"X{i}" for i in range(1, X_array.shape[1] + 1)],
        )

    if X_df.shape[0] == 0 or X_df.shape[1] == 0:
        raise ValueError("X must contain observations and covariates.")

    if X_df.columns.duplicated().any():
        raise ValueError("X contains duplicated column names.")

    if not all(isinstance(col, str) for col in X_df.columns):
        raise ValueError("All covariate column names must be strings.")

    try:
        values = X_df.to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("All columns in X must be numeric.") from exc

    if not np.all(np.isfinite(values)):
        raise ValueError("X contains non-finite values.")

    return X_df.reset_index(drop=True)


# ---------------------------------------------------------------------
# AIPW adapter
# ---------------------------------------------------------------------

def _aipw_cate(X_df, D, Y, ps_hat, seed, forest_params=None):
    """
    Run estimate_aipw and return one CATE estimate per row.

    estimate_aipw works on a DataFrame and returns cross-fitted CATE
    predictions in the column "aipw_cate_hat".
    """
    data = X_df.copy()
    data["D"] = D
    data["Y"] = Y
    data["e_hat"] = ps_hat

    results, _ = estimate_aipw(
        data,
        covariate_cols=OUTCOME_FEATURES,
        treatment_col="D",
        outcome_col="Y",
        propensity_col="e_hat",
        random_state=seed,
        n_jobs=1,  # the runner already parallelises across replicates
        **{"n_estimators": 100, **(forest_params or {})},
    )

    return results["aipw_cate_hat"].to_numpy(dtype=float)


# ---------------------------------------------------------------------
# Bootstrap intervals
# ---------------------------------------------------------------------

def _bootstrap_interval(make_learner, X_df, D, Y, n_boot, alpha, seed):
    """
    Percentile-bootstrap interval for each individual CATE.

    Refits a fresh learner on n_boot resamples of the rows and predicts
    on the original X. (EconML's own BootstrapInference cannot be used
    because it calls fit(Y, T, X=...), not this project's fit(X, D, Y).)
    """
    rng = np.random.default_rng(seed)
    n = len(X_df)
    draws = []

    while len(draws) < n_boot:
        idx = rng.integers(0, n, size=n)

        if len(np.unique(D[idx])) < 2:
            continue

        learner = make_learner()
        learner.fit(X_df.iloc[idx].reset_index(drop=True), D[idx], Y[idx])
        draws.append(np.asarray(learner.predict_cate(X_df), dtype=float))

    draws = np.vstack(draws)

    return (
        np.quantile(draws, alpha / 2, axis=0),
        np.quantile(draws, 1 - alpha / 2, axis=0),
    )


# ---------------------------------------------------------------------
# Fit all estimators for one replicate
# ---------------------------------------------------------------------

def fit_all_estimators(
    X,
    D,
    Y,
    ps_hat,
    random_state=None,
    scenario="S01",
    ci_bootstrap=0,
    ci_alpha=0.05,
    ci_native=False,
    forest_params=None,
    timings=None,
):
    """
    Fit AIPW, X-, R-, DR-Learner, Causal Forest and Double ML for one replicate.

    Parameters
    ----------
    X : array-like or pandas.DataFrame
        Full covariate matrix X1-X12.
    D : array-like
        Binary treatment indicator.
    Y : array-like
        Observed outcome.
    ps_hat : array-like
        Propensity scores (full-sample logistic regression) estimated
        under `scenario`.
        Used by AIPW. The three causal-ML learners fit their
        own propensity model from the same scenario terms.
    random_state : int or None
        Random seed for the estimators.
    scenario : str
        Key of SCENARIO_DEFINITIONS (e.g. "S02" or "S04_1").

    ci_bootstrap : int
        0 (default) = no confidence intervals. If > 0, the R- and DR-Learner
        get percentile-bootstrap intervals (that many refits each) for
        their individual CATEs. AIPW and the X-Learner have
        no interval method, so they never get CI metrics. Bootstrapping
        multiplies the run time by roughly ci_bootstrap.
    ci_native : bool
        True = Causal Forest and Double ML also return their own
        (analytic / half-sampling) confidence intervals, which are cheap.
        These are the only two estimators with a built-in interval method.
    forest_params : dict or None
        {"min_samples_leaf": .., "max_features": ..} used by every estimator's
        random forests (the tuned values for this replicate, from
        simulation/tuning.py). None keeps each estimator's own defaults.
    ci_alpha : float
        1 - confidence level (0.05 gives 95% intervals).
    timings : dict or None
        If a dict is given, it is filled with the seconds each estimator
        took ({"AIPW": 1.2, "X-Learner": 3.4, ...}; includes its own
        propensity-model fit). Does not change the returned values.

    Returns
    -------
    dict[str, numpy.ndarray]
        Individual CATE predictions, in ESTIMATOR_NAMES order, when
        ci_bootstrap == 0.
    (dict, dict[str, tuple[ndarray, ndarray]])
        Predictions plus {estimator: (ci_lower, ci_upper)} when
        ci_bootstrap > 0.
    """
    X_df = _prepare_covariates(X)
    n = len(X_df)

    D = np.asarray(D, dtype=float).ravel()
    Y = np.asarray(Y, dtype=float).ravel()
    ps_hat = np.asarray(ps_hat, dtype=float).ravel()

    for name, values in (("D", D), ("Y", Y), ("ps_hat", ps_hat)):
        if len(values) != n:
            raise ValueError(
                f"{name} length ({len(values)}) does not match X rows ({n})."
            )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} contains non-finite values.")

    if not np.all(np.isin(D, [0, 1])):
        raise ValueError("D must contain only 0 and 1.")

    if len(np.unique(D)) != 2:
        raise ValueError("Both treatment groups must be present.")

    if np.any((ps_hat <= 0) | (ps_hat >= 1)):
        raise ValueError("ps_hat must lie strictly between 0 and 1.")

    D = D.astype(int)
    seed = 42 if random_state is None else int(random_state)

    sid, terms = _scenario_terms(scenario)
    feature_names = list(X_df.columns)

    results = {}

    # ---- AIPW: uses the supplied scenario PS --------------------------

    forest_params = dict(forest_params or {})

    _t0 = time.perf_counter()
    results["AIPW"] = _aipw_cate(X_df, D, Y, ps_hat, seed, forest_params)
    if timings is not None:
        timings["AIPW"] = time.perf_counter() - _t0

    # ---- Causal-ML learners: fit their own scenario PS ---------------
    # They receive the full X1-X12; their outcome / CATE models drop
    # X6, X7 internally, and only their PS model can use them.
    learner_args = {
        "terms": terms,
        "scenario": sid,
        "feature_names": feature_names,
        "random_state": seed,
        **forest_params,
    }

    intervals = {}

    for est_name, learner in (
        ("X-Learner", XLearnerEstimator(**learner_args)),
        ("R-Learner", RLearnerEstimator(**learner_args)),
        ("DR-Learner", DRLearnerEstimator(**learner_args)),
        ("Causal Forest", CausalForestEstimator(
            **learner_args, with_inference=ci_native)),
        ("Double ML", DoubleMLEstimator(
            **learner_args, with_inference=ci_native)),
    ):
        _t0 = time.perf_counter()
        learner.fit(X_df, D, Y)

        # Built-in confidence interval (Causal Forest and Double ML only).
        if ci_native and est_name in ("Causal Forest", "Double ML"):
            intervals[est_name] = learner.predict_cate_interval(
                X_df, alpha=ci_alpha
            )

        if ci_bootstrap > 0 and est_name in ("R-Learner", "DR-Learner"):
            intervals[est_name] = _bootstrap_interval(
                lambda: type(learner)(**learner_args),
                X_df, D, Y, ci_bootstrap, ci_alpha, seed,
            )

        results[est_name] = learner.predict_cate(X_df)

        if timings is not None:
            timings[est_name] = time.perf_counter() - _t0

    # ---- Final validation --------------------------------------------
    for est_name in ESTIMATOR_NAMES:
        cate_hat = np.asarray(results[est_name], dtype=float).ravel()

        if len(cate_hat) != n:
            raise ValueError(
                f"{est_name} returned {len(cate_hat)} CATE predictions "
                f"for {n} observations."
            )

        if not np.all(np.isfinite(cate_hat)):
            raise ValueError(
                f"{est_name} returned non-finite CATE predictions."
            )

        results[est_name] = cate_hat

    ordered = {name: results[name] for name in ESTIMATOR_NAMES}

    if ci_bootstrap > 0 or ci_native:
        return ordered, intervals

    return ordered