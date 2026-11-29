"""
estimators/causal_ml/x_learner.py

X-Learner for Conditional Average Treatment Effect (CATE) estimation.

MODELS
------
1. Outcome models:
   RandomForestRegressor for the control outcome, mu_0(X),
   and the treated outcome, mu_1(X).

2. CATE models:
   RandomForestRegressor for the two imputed treatment-effect
   functions used by the X-Learner.

3. Propensity-score model:
   Scenario-specific Logistic Regression implemented by
   MisspecifiedPropensityModel in _ps_wrapper.py.

COVARIATES
----------
The learner is given the full covariate matrix X1, ..., X12.
The outcome and CATE models use X1-X5 and X8-X12 only: the
treatment-only covariates X6 and X7 are ignored (OutcomeForest).
The propensity model uses the scenario's terms, which may include X6, X7.

PROPENSITY-SCORE TERMS
----------------------
Defined per scenario in _ps_wrapper.PS_SCENARIOS (S01, S02, S03, S04_1,
S04_2, S04_3, S05). S01 uses:
   Main effects: X1, X2, X3, X4, X5, X6, X7
   Interactions: X1_X2, X3_X6

ESTIMATION
----------
The estimator fits the X-Learner using observed X, treatment D,
and outcome Y. True CATE values and true propensity scores are
not used to train the learner.

NOTE
----
This wrapper does not implement five-fold cross-fitting itself.
Confidence intervals are not implemented in this class.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from econml.metalearners import XLearner

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from estimators.base import CATEEstimator
from estimators.causal_ml._ps_wrapper import (
    MisspecifiedPropensityModel,
    OutcomeForest,
    FEATURE_NAMES,
)


class XLearnerEstimator(CATEEstimator):
    """X-Learner with scenario-specific propensity-score estimation."""

    name = "X-Learner"

    def __init__(
        self,
        terms=None,
        scenario="S01",
        feature_names=None,
        n_estimators=100,
        min_samples_leaf=10,
        max_features=1.0,
        random_state=42,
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
        self.random_state = random_state

        self.model = None
        self.is_fitted_ = False
        self.propensity_model_ = None

    def _build_model(self):
        """Construct the outcome, CATE, and propensity models."""

        outcome_model = OutcomeForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )

        cate_model = OutcomeForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )

        propensity_model = MisspecifiedPropensityModel(
            terms=self.terms,
            feature_names=self.feature_names,
            scenario=self.scenario,
            random_state=self.random_state,
        )

        return XLearner(
            models=outcome_model,
            cate_models=cate_model,
            propensity_model=propensity_model,
        ), propensity_model

    def fit(self, X, D, Y, ps=None):
        """
        Fit the X-Learner.

        Parameters
        ----------
        X : pandas.DataFrame
            Full covariate matrix X1,...,X12.
        D : array-like
            Binary treatment indicator (0/1).
        Y : array-like
            Observed outcome.
        ps : optional
            Retained for compatibility with existing experiment
            runners. Not used: this estimator fits its own
            scenario-specific propensity model.
        """

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        if not X.columns.is_unique:
            raise ValueError("X contains duplicate column names.")

        if list(X.columns) != self.feature_names:
            raise ValueError(
                "X columns must match feature_names in the same order."
            )

        X = X.copy()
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

        self.model, self.propensity_model_ = self._build_model()

        # EconML fits the X-Learner and its propensity model.
        self.model.fit(Y, D.astype(int), X=X)

        # Depending on the installed EconML version, the propensity
        # estimator may be fitted in place or cloned internally.
        # Ensure we retain a fitted model for diagnostics and scoring.
        if not hasattr(self.propensity_model_, "model_"):
            self.propensity_model_.fit(X, D.astype(int))

        self.is_fitted_ = True
        return self

    def predict_cate(self, X):
        """Estimate the CATE for each row in X."""

        self._check_fitted()
        self._validate_prediction_X(X)

        estimates = np.asarray(
            self.model.effect(X), dtype=float
        ).reshape(-1)

        if not np.isfinite(estimates).all():
            raise ValueError("CATE predictions contain non-finite values.")

        return estimates

    def get_propensity_scores(self, X):
        """Return estimated P(D=1 | X) for each observation."""

        self._check_fitted()
        self._validate_prediction_X(X)

        return self.propensity_model_.predict_ps(X).copy()

    def get_propensity_coefficients(self):
        """Return fitted Logistic Regression coefficients by term."""

        self._check_fitted()

        return pd.Series(
            self.propensity_model_.coef_original_.reshape(-1).copy(),
            index=self.propensity_model_.design_columns_,
            name="coefficient",
        )

    def get_propensity_columns(self):
        """Return the predictor terms used by the PS model."""

        self._check_fitted()
        return list(self.propensity_model_.design_columns_)

    def predict_cate_interval(self, X, alpha=0.05):
        """
        Confidence intervals are not implemented.

        NaN arrays are returned to preserve the existing interface.
        """
        self._check_fitted()
        self._validate_prediction_X(X)

        n = len(X)
        return np.full(n, np.nan), np.full(n, np.nan)

    def _validate_prediction_X(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        if list(X.columns) != self.feature_names:
            raise ValueError(
                "Prediction X must have the original feature names "
                "and column order."
            )

    def _check_fitted(self):
        if not self.is_fitted_:
            raise RuntimeError("Call fit() before requesting predictions.")