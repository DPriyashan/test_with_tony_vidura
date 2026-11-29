"""
estimators/causal_ml/r_learner.py

R-Learner for Conditional Average Treatment Effect (CATE) estimation.

MODELS
------
1. Outcome nuisance model:
   RandomForestRegressor estimates E[Y | X].

2. Treatment/propensity nuisance model:
   Scenario-specific Logistic Regression implemented through
   MisspecifiedPropensityModel in _ps_wrapper.py.

3. Final CATE model:
   RandomForestRegressor estimates the treatment-effect function.

COVARIATES
----------
The learner is given the full covariate matrix X1, ..., X12. The outcome
nuisance model and final CATE model use X1-X5 and X8-X12 only (the
treatment-only covariates X6, X7 are ignored). The propensity model uses
the scenario's terms, which may include X6 and X7.

PROPENSITY-SCORE TERMS
----------------------
Defined per scenario in _ps_wrapper.PS_SCENARIOS (S01, S02, S03, S04_1,
S04_2, S04_3, S05). S01 uses:
   Main effects: X1, X2, X3, X4, X5, X6, X7
   Interactions: X1_X2, X3_X6

ESTIMATION
----------
Uses observed X, binary treatment D, and observed outcome Y.
True CATE and true propensity scores are not used for model fitting.

CROSS-FITTING
-------------
EconML's R-Learner cross-fitting is controlled by cv.
The propensity model is fitted within the nuisance-training folds.

NOTE
----
This implementation uses EconML's private _RLearner API.
Private APIs can change between EconML versions.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, log_loss

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from estimators.base import CATEEstimator
from estimators.causal_ml._ps_wrapper import (
    MisspecifiedPropensityModel,
    OutcomeForest,
    FEATURE_NAMES,
)

try:
    from econml.dml._rlearner import _RLearner
    from econml.dml.dml import _FinalWrapper
except ImportError as exc:
    raise ImportError(
        "A compatible EconML installation is required. Install it using:\n"
        "python -m pip install econml"
    ) from exc


# ============================================================
# OUTCOME NUISANCE MODEL
# ============================================================

class _ModelYWrapper:
    """Estimate E[Y | X] using X1-X5 and X8-X12 (X6, X7 are ignored)."""

    def __init__(
        self,
        n_estimators=100,
        min_samples_leaf=10,
        max_features=1.0,
        random_state=42,
    ):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.model_ = None

    def train(
        self,
        is_selecting,
        folds,
        X,
        W,
        Y,
        sample_weight=None,
        groups=None,
    ):
        X_array = np.asarray(X, dtype=float)
        Y_array = np.asarray(Y, dtype=float).ravel()

        if X_array.ndim != 2 or len(X_array) != len(Y_array):
            raise ValueError("Invalid X/Y dimensions for outcome model.")

        if not np.isfinite(X_array).all():
            raise ValueError("Outcome-model X contains non-finite values.")

        if not np.isfinite(Y_array).all():
            raise ValueError("Outcome-model Y contains non-finite values.")

        self.model_ = OutcomeForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )

        self.model_.fit(
            X_array,
            Y_array,
            sample_weight=sample_weight,
        )
        return self

    @property
    def _model(self):
        """Older EconML versions read this in models_y."""
        return self

    @property
    def best_model(self):
        """Newer EconML versions read this in models_y."""
        return self

    def predict(self, X, W):
        if self.model_ is None:
            raise RuntimeError("Outcome nuisance model is not fitted.")

        return self.model_.predict(np.asarray(X, dtype=float))

    def score(
        self,
        X,
        W,
        Y,
        sample_weight=None,
        scoring=None,
    ):
        prediction = self.predict(X, W)

        return -mean_squared_error(
            np.asarray(Y, dtype=float).ravel(),
            prediction,
            sample_weight=sample_weight,
        )


# ============================================================
# PROPENSITY / TREATMENT NUISANCE MODEL
# ============================================================

class _ModelTWrapper:
    """
    Fit scenario-specific Logistic Regression within each training fold.

    This class always fits its own model; it never loads a saved
    propensity model.
    """

    def __init__(
        self,
        terms=None,
        scenario="S01",
        feature_names=None,
        C=np.inf,
        max_iter=5000,
        random_state=42,
    ):
        self.terms = None if terms is None else list(terms)
        self.scenario = scenario
        self.feature_names = (
            list(FEATURE_NAMES)
            if feature_names is None
            else list(feature_names)
        )
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state
        self.model_ = None

    @staticmethod
    def _validate_treatment(T):
        values = np.asarray(T).ravel()

        if pd.isna(values).any():
            raise ValueError("Treatment contains missing values.")

        if not np.isin(values, [0, 1]).all():
            raise ValueError("Treatment must contain only 0 and 1.")

        if np.unique(values).size != 2:
            raise ValueError(
                "Both treatment groups must occur in each training fold."
            )

        return values.astype(int)

    def train(
        self,
        is_selecting,
        folds,
        X,
        W,
        T,
        sample_weight=None,
        groups=None,
    ):
        treatment = self._validate_treatment(T)

        # EconML may pass a NumPy array to nuisance wrappers.
        # Restore the original covariate names in their original order.
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            array = np.asarray(X, dtype=float)

            if array.ndim != 2:
                raise ValueError("Propensity-model X must be 2D.")

            if array.shape[1] != len(self.feature_names):
                raise ValueError(
                    "Propensity-model X column count does not match "
                    "feature_names."
                )

            frame = pd.DataFrame(
                array,
                columns=self.feature_names,
            )

        if list(frame.columns) != self.feature_names:
            raise ValueError(
                "Propensity-model columns do not match feature_names."
            )

        # A fresh model is fitted on this nuisance-training fold.
        self.model_ = MisspecifiedPropensityModel(
            terms=self.terms,
            feature_names=self.feature_names,
            scenario=self.scenario,
            C=self.C,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )

        self.model_.fit(
            frame,
            treatment,
            sample_weight=sample_weight,
        )

        return self

    def predict(self, X, W):
        """Return estimated E[D | X] as an (n, 1) array."""
        if self.model_ is None:
            raise RuntimeError("Propensity model is not fitted.")

        probabilities = self.model_.predict_ps(X)

        return np.asarray(probabilities, dtype=float).reshape(-1, 1)

    def predict_proba(self, X):
        if self.model_ is None:
            raise RuntimeError("Propensity model is not fitted.")

        return self.model_.predict_proba(X)

    def score(
        self,
        X,
        W,
        T,
        sample_weight=None,
        scoring=None,
        score_by_dim=False,
    ):
        if self.model_ is None:
            raise RuntimeError("Propensity model is not fitted.")

        y_true = np.asarray(T).ravel().astype(int)

        probabilities = np.clip(
            self.model_.predict_ps(X),
            1e-6,
            1 - 1e-6,
        )

        return -log_loss(
            y_true,
            probabilities,
            sample_weight=sample_weight,
            labels=[0, 1],
        )

    @property
    def _model(self):
        """Older EconML versions read this in models_t."""
        return self

    @property
    def best_model(self):
        """Newer EconML versions read this in models_t."""
        return self

    @property
    def coefficients_(self):
        if self.model_ is None:
            return None

        return self.model_.coef_original_.copy()

    @property
    def coefficient_names_(self):
        if self.model_ is None:
            return None

        return list(self.model_.design_columns_)

    @property
    def column_names_(self):
        return self.coefficient_names_


# ============================================================
# R-LEARNER
# ============================================================

class RLearnerEstimator(CATEEstimator, _RLearner):
    """R-Learner with scenario-specific propensity estimation."""

    name = "R-Learner"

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
        mc_iters=None,
        mc_agg="mean",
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
        self.mc_iters = mc_iters
        self.mc_agg = mc_agg
        self._is_fitted = False

        _RLearner.__init__(
            self,
            discrete_outcome=False,
            discrete_treatment=True,
            treatment_featurizer=None,
            categories="auto",
            cv=cv,
            random_state=random_state,
            mc_iters=mc_iters,
            mc_agg=mc_agg,
        )

    def _gen_model_y(self):
        return _ModelYWrapper(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
        )

    def _gen_model_t(self):
        return _ModelTWrapper(
            terms=self.terms,
            scenario=self.scenario,
            feature_names=self.feature_names,
            random_state=self.random_state,
        )

    def _gen_rlearner_model_final(self):
        final_model = OutcomeForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )

        return _FinalWrapper(
            final_model,
            fit_cate_intercept=False,
            featurizer=None,
            use_weight_trick=True,
        )

    # --------------------------------------------------------
    # Input validation
    # --------------------------------------------------------

    def _prepare_X(self, X, fitting=False):
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            array = np.asarray(X, dtype=float)

            if array.ndim != 2:
                raise ValueError("X must be a two-dimensional matrix.")

            if array.shape[1] != len(self.feature_names):
                raise ValueError(
                    "X column count does not match feature_names."
                )

            frame = pd.DataFrame(
                array,
                columns=self.feature_names,
            )

        if not frame.columns.is_unique:
            raise ValueError("X contains duplicate column names.")

        if list(frame.columns) != self.feature_names:
            raise ValueError(
                "X columns must match feature_names in the same order."
            )

        values = frame.to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("X contains missing or non-finite values.")

        return frame

    @staticmethod
    def _validate_D(D):
        values = np.asarray(D).ravel()

        if pd.isna(values).any():
            raise ValueError("D contains missing treatment values.")

        if not np.isin(values, [0, 1]).all():
            raise ValueError("D must contain only 0 and 1.")

        if np.unique(values).size != 2:
            raise ValueError("Both treatment groups must be present.")

        return values.astype(int)

    # --------------------------------------------------------
    # Fit
    # --------------------------------------------------------

    def fit(self, X, D, Y, ps=None, inference=None):
        X = self._prepare_X(X, fitting=True)
        D = self._validate_D(D)
        Y = np.asarray(Y, dtype=float).ravel()

        if len(X) != len(D) or len(X) != len(Y):
            raise ValueError("X, D, and Y must have equal row counts.")

        if not np.isfinite(Y).all():
            raise ValueError("Y contains missing or non-finite values.")

        if self.cv < 2:
            raise ValueError("cv must be at least 2.")

        if len(D) < self.cv:
            raise ValueError("The number of rows must be at least cv.")

        self._is_fitted = False

        # Fit nuisance models and the final CATE model.
        # EconML performs its cross-fitting according to cv.
        _RLearner.fit(
            self,
            Y,
            D,
            X=X,
            W=None,
            inference=inference,
        )

        self._is_fitted = True
        return self

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("Call fit() before requesting predictions.")

    # --------------------------------------------------------
    # CATE predictions
    # --------------------------------------------------------

    def predict_cate(self, X):
        self._check_fitted()
        X = self._prepare_X(X)

        prediction = np.asarray(
            self.effect(X, T0=0, T1=1),
            dtype=float,
        ).ravel()

        if not np.isfinite(prediction).all():
            raise ValueError("CATE predictions contain non-finite values.")

        return prediction

    def predict_cate_interval(self, X, alpha=0.05):
        self._check_fitted()
        X = self._prepare_X(X)

        lower, upper = self.effect_interval(
            X,
            T0=0,
            T1=1,
            alpha=alpha,
        )

        return (
            np.asarray(lower, dtype=float).ravel(),
            np.asarray(upper, dtype=float).ravel(),
        )

    # --------------------------------------------------------
    # Propensity diagnostics
    # --------------------------------------------------------

    def get_propensity_scores(self, X):
        """Average fitted propensity predictions from the nuisance folds."""
        self._check_fitted()
        X = self._prepare_X(X)

        models = getattr(self, "models_t", None)

        if models is None:
            raise RuntimeError(
                "This EconML version does not expose models_t. "
                "Inspect its installed _RLearner API."
            )

        predictions = []

        for fold_models in models:
            if fold_models is None:
                continue

            for model_t in fold_models:
                if model_t is None:
                    continue

                p = np.asarray(
                    model_t.predict(X, None),
                    dtype=float,
                ).ravel()

                if len(p) != len(X) or not np.isfinite(p).all():
                    raise ValueError(
                        "Invalid propensity predictions from a fold model."
                    )

                predictions.append(p)

        if not predictions:
            raise RuntimeError("No fitted propensity fold models found.")

        return np.mean(np.vstack(predictions), axis=0)

    def get_propensity_coefficients(self):
        """Return coefficients from the fitted propensity fold models."""
        self._check_fitted()

        models = getattr(self, "models_t", None)
        if models is None:
            raise RuntimeError("EconML does not expose models_t.")

        output = []

        for fold_models in models:
            if fold_models is None:
                continue

            for model_t in fold_models:
                if model_t is None:
                    continue

                coef = getattr(model_t, "coefficients_", None)
                if coef is not None:
                    output.append(np.asarray(coef).copy())

        return output

    def get_propensity_columns(self):
        """Return the PS design terms used in the fitted fold models."""
        self._check_fitted()

        models = getattr(self, "models_t", None)
        if models is None:
            raise RuntimeError("EconML does not expose models_t.")

        for fold_models in models:
            if fold_models is None:
                continue

            for model_t in fold_models:
                if model_t is None:
                    continue

                names = getattr(model_t, "coefficient_names_", None)
                if names is not None:
                    return list(names)

        return None