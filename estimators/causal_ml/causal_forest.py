"""
estimators/causal_ml/causal_forest.py

Causal Forest (EconML CausalForestDML) for CATE estimation.

HOW IT WORKS
------------
1. Two nuisance models are cross-fitted (cv folds):
       outcome model    m(x) = E[Y | X, W]       (OutcomeForest)
       treatment model  e(x) = P(D = 1 | X, W)   (scenario propensity model)
2. Residuals are formed:  Y~ = Y - m(x),  D~ = D - e(x).
3. A causal forest (honest trees) is trained on the residuals. Its splits
   are chosen where the effect of D~ on Y~ differs, and the CATE of a person
   is the effect estimated in the leaves the person falls into.

The propensity score is only a NUISANCE model here: it is subtracted
(D - e(x)), never used as an inverse weight.

COVARIATES
----------
The forest splits on X1-X5 and X8-X12 only. The treatment-only covariates
X6 and X7 are passed as controls W, so they reach the nuisance models only:
    - the propensity model uses the scenario's terms (which may use X6, X7);
    - the outcome model ignores X6 and X7 (OutcomeForest drop_columns).

SEED
----
random_state comes from the replication's fit_seed (drawn from the single
global generator). No seed is set or reset here.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from econml.dml import CausalForestDML

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from estimators.base import CATEEstimator
from estimators.causal_ml._ps_wrapper import (
    MisspecifiedPropensityModel,
    OutcomeForest,
    FEATURE_NAMES,
    OUTCOME_FEATURES,
    TREATMENT_ONLY_FEATURES,
)


class CausalForestEstimator(CATEEstimator):
    """Causal forest with a scenario-specific propensity model."""

    name = "Causal Forest"

    def __init__(
        self,
        terms=None,
        scenario="S01",
        feature_names=None,
        n_estimators=100,
        min_samples_leaf=10,
        max_features=1.0,
        cv=5,
        random_state=42,
        with_inference=False,
    ):
        self.terms = None if terms is None else list(terms)
        self.scenario = scenario
        self.feature_names = (
            list(FEATURE_NAMES)
            if feature_names is None
            else list(feature_names)
        )
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.cv = cv
        self.random_state = random_state
        # True = also compute confidence intervals (needed for coverage).
        self.with_inference = with_inference

        self.model = None
        self.is_fitted_ = False

    # --------------------------------------------------------
    # Model construction
    # --------------------------------------------------------

    def _build_model(self):
        """Create the causal forest and its two nuisance models."""

        n_x = len(OUTCOME_FEATURES)

        # Outcome nuisance model: sees [X, W] but drops the W columns
        # (X6, X7), which sit after the n_x outcome covariates.
        outcome_model = OutcomeForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
            drop_columns=tuple(range(n_x, n_x + len(TREATMENT_ONLY_FEATURES))),
        )

        # Treatment (propensity) nuisance model: EconML stacks [X, W], so the
        # column names are the outcome features followed by X6, X7.
        propensity_model = MisspecifiedPropensityModel(
            terms=self.terms,
            feature_names=OUTCOME_FEATURES + TREATMENT_ONLY_FEATURES,
            scenario=self.scenario,
            random_state=self.random_state,
        )

        # EconML's causal forest builds trees in blocks of 4 (subforest_size),
        # so its tree count must be a multiple of 4: 10 -> 12, 50 -> 52.
        # The outcome nuisance forest above keeps the tuned number exactly.
        n_trees_final = int(4 * np.ceil(int(self.n_estimators) / 4))

        return CausalForestDML(
            model_y=outcome_model,
            model_t=propensity_model,
            discrete_treatment=True,
            n_estimators=n_trees_final,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            cv=self.cv,
            random_state=self.random_state,
            n_jobs=1,
        )

    # --------------------------------------------------------
    # Fit and predict
    # --------------------------------------------------------

    def _check_X(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")
        if list(X.columns) != self.feature_names:
            raise ValueError(
                "X columns must match feature_names in the same order."
            )

    def fit(self, X, D, Y, ps=None):
        """Fit the causal forest. `ps` is ignored (own propensity model)."""

        self._check_X(X)

        D = np.asarray(D).reshape(-1)
        Y = np.asarray(Y, dtype=float).reshape(-1)

        if len(X) != len(D) or len(X) != len(Y):
            raise ValueError("X, D, and Y must have equal numbers of rows.")
        if pd.isna(D).any() or not np.isin(D, [0, 1]).all():
            raise ValueError("D must contain only binary values 0 and 1.")
        if len(np.unique(D)) != 2:
            raise ValueError("Both treatment groups must be present.")
        if not np.isfinite(Y).all():
            raise ValueError("Y contains missing or non-finite values.")

        # Forest covariates X1-X5, X8-X12; controls W = X6, X7.
        X_forest = X[OUTCOME_FEATURES]
        W = X[TREATMENT_ONLY_FEATURES]

        self.model = self._build_model()
        self.model.fit(
            Y, D.astype(int), X=X_forest, W=W,
            inference="auto" if self.with_inference else None,
        )

        self.is_fitted_ = True
        return self

    def predict_cate(self, X):
        """Estimate the CATE for each row of X."""

        if not self.is_fitted_:
            raise RuntimeError("Call fit() before requesting predictions.")
        self._check_X(X)

        estimates = np.asarray(
            self.model.effect(X[OUTCOME_FEATURES]), dtype=float
        ).reshape(-1)

        if not np.isfinite(estimates).all():
            raise ValueError("CATE predictions contain non-finite values.")

        return estimates

    def predict_cate_interval(self, X, alpha=0.05):
        """
        Confidence interval for each person's CATE.

        Needs with_inference=True when the estimator was created.
        Returns (lower, upper), each of shape (n,).
        """

        if not self.is_fitted_:
            raise RuntimeError("Call fit() before requesting intervals.")
        if not self.with_inference:
            raise RuntimeError("Create the estimator with with_inference=True.")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be strictly between 0 and 1.")
        self._check_X(X)

        lower, upper = self.model.effect_interval(
            X[OUTCOME_FEATURES], alpha=alpha
        )

        return (
            np.asarray(lower, dtype=float).reshape(-1),
            np.asarray(upper, dtype=float).reshape(-1),
        )
