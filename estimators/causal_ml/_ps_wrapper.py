"""Scenario-specific propensity-score models for causal inference experiments."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


# ---------------------------------------------------------
# 1. Feature configuration
# ---------------------------------------------------------

FEATURE_NAMES = [f"X{i}" for i in range(1, 13)]

# Treatment-only covariates enter the PROPENSITY model only.
# Every outcome / CATE model ignores them (see OutcomeForest below).
TREATMENT_ONLY_FEATURES = ["X6", "X7"]

# Covariates seen by the outcome / CATE models: X1-X5 (confounders) and
# X8-X12 (outcome-only). Matches OUTCOME_COVARIATES in generate_cate.py.
OUTCOME_FEATURES = [
    name for name in FEATURE_NAMES if name not in TREATMENT_ONLY_FEATURES
]

# Column positions of the treatment-only covariates in X1-X12.
_TREATMENT_ONLY_POSITIONS = tuple(
    FEATURE_NAMES.index(name) for name in TREATMENT_ONLY_FEATURES
)

TRUE_PS_TERMS = [
    "X1", "X2", "X3", "X4", "X5", "X6", "X7",
    "X1_X2", "X3_X6",
]

# Terms mirror build_ps_scenarios.py (same order: main effects, then
# interactions). fit_estimators.py checks that the two sources agree.
#   S01    correct specification
#   S02    omit confounder X4
#   S03    omit treatment-only variable X7
#   S04_1  omit confounder x confounder interaction (X1_X2)
#   S04_2  omit confounder x treatment-only interaction (X3_X6)
#   S04_3  omit all interactions
#   S05    add irrelevant outcome-only predictor X8
PS_SCENARIOS = {
    "S01": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7",
        "X1_X2", "X3_X6",
    ],
    "S02": [
        "X1", "X2", "X3", "X5", "X6", "X7",
        "X1_X2", "X3_X6",
    ],
    "S03": [
        "X1", "X2", "X3", "X4", "X5", "X6",
        "X1_X2", "X3_X6",
    ],
    "S04_1": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7",
        "X3_X6",
    ],
    "S04_2": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7",
        "X1_X2",
    ],
    "S04_3": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7",
    ],
    "S05": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8",
        "X1_X2", "X3_X6",
    ],
}


# ---------------------------------------------------------
# 2. Scenario-specific propensity-score model
# ---------------------------------------------------------

class MisspecifiedPropensityModel(ClassifierMixin, BaseEstimator):
    """
    Scikit-learn-compatible scenario-specific PS estimator.

    Uses the same estimator as estimate_propensity_scores.py, so the
    classical and causal-ML estimators see comparable propensity scores:
    standardised predictors + unpenalised logistic regression (C=inf).
    """

    def __init__(
        self,
        terms: Sequence[str] | None = None,
        feature_names: Sequence[str] | None = None,
        scenario: str = "S01",
        C: float = np.inf,
        max_iter: int = 5000,
        random_state: int = 42,
    ):
        # Store constructor parameters unchanged for sklearn cloning.
        self.terms = terms
        self.feature_names = feature_names
        self.scenario = scenario
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state

    def _get_terms(self) -> list[str]:
        selected = self.terms

        if selected is None:
            if self.scenario not in PS_SCENARIOS:
                raise ValueError(
                    f"Unknown scenario {self.scenario!r}. "
                    f"Choose from {list(PS_SCENARIOS)}."
                )
            selected = PS_SCENARIOS[self.scenario]

        if selected is None:
            raise ValueError(
                f"{self.scenario} has no verified term list yet. "
                "Add its exact terms to PS_SCENARIOS or pass terms=..."
            )

        selected = list(selected)

        if not selected:
            raise ValueError("At least one PS predictor term is required.")

        if len(selected) != len(set(selected)):
            raise ValueError("Duplicate terms found in the PS specification.")

        for term in selected:
            if not isinstance(term, str):
                raise TypeError(f"Invalid PS term: {term!r}")

            parts = term.split("_")

            valid_main = re.fullmatch(r"X\d+", term) is not None
            valid_interaction = (
                len(parts) == 2
                and all(re.fullmatch(r"X\d+", p) for p in parts)
            )

            if not (valid_main or valid_interaction):
                raise ValueError(f"Unsupported PS term: {term!r}")

        return selected

    def _to_frame(self, X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            array = np.asarray(X)

            if array.ndim != 2:
                raise ValueError("X must be a two-dimensional array.")

            names = self.feature_names

            if names is None:
                names = [f"X{i + 1}" for i in range(array.shape[1])]

            if len(names) != array.shape[1]:
                raise ValueError(
                    "feature_names length must match the number of columns in X."
                )

            frame = pd.DataFrame(array, columns=list(names))

        if not frame.columns.is_unique:
            raise ValueError("X contains duplicate column names.")

        if self.feature_names is not None:
            missing = set(self.feature_names) - set(frame.columns)
            if missing:
                raise ValueError(
                    f"Missing expected covariates: {sorted(missing)}"
                )

        return frame

    def _design(self, X) -> pd.DataFrame:
        frame = self._to_frame(X)
        terms = self._get_terms()
        design = {}

        for term in terms:
            if term in frame.columns:
                design[term] = pd.to_numeric(
                    frame[term], errors="raise"
                ).to_numpy()
                continue

            parts = term.split("_")

            if len(parts) == 2:
                left, right = parts

                if left not in frame.columns or right not in frame.columns:
                    raise ValueError(
                        f"Cannot construct interaction {term}: "
                        f"missing {left} or {right}."
                    )

                left_values = pd.to_numeric(
                    frame[left], errors="raise"
                ).to_numpy()
                right_values = pd.to_numeric(
                    frame[right], errors="raise"
                ).to_numpy()

                design[term] = left_values * right_values
            else:
                raise ValueError(
                    f"Covariate {term} is missing from the input data."
                )

        result = pd.DataFrame(design, index=frame.index)

        if not np.isfinite(result.to_numpy(dtype=float)).all():
            raise ValueError(
                "PS predictors contain missing or infinite values."
            )

        return result

    def fit(self, X, y, sample_weight=None):
        """Fit the scenario-specific logistic regression model."""
        design = self._design(X)
        y_array = np.asarray(y).reshape(-1)

        if len(y_array) != len(design):
            raise ValueError("X and y must have the same number of rows.")

        if pd.isna(y_array).any():
            raise ValueError("Treatment y contains missing values.")

        unique = np.unique(y_array)

        if not np.array_equal(unique, np.array([0, 1])):
            raise ValueError(
                "Treatment y must contain both binary classes 0 and 1."
            )

        values = design.to_numpy(dtype=float)

        # Standardise inside every fit (as in estimate_propensity_scores.py).
        self.scaler_ = StandardScaler().fit(values)

        self.model_ = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )

        self.model_.fit(
            self.scaler_.transform(values),
            y_array.astype(int),
            sample_weight=sample_weight,
        )

        # Coefficients converted back to the original covariate scale.
        scale = self.scaler_.scale_
        coef_std = self.model_.coef_[0]
        self.coef_original_ = coef_std / scale
        self.intercept_original_ = float(
            self.model_.intercept_[0]
            - np.sum(coef_std * self.scaler_.mean_ / scale)
        )

        self.terms_ = self._get_terms()
        self.design_columns_ = list(design.columns)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = len(self.design_columns_)
        self.feature_names_in_ = np.asarray(
            self.design_columns_, dtype=object
        )

        return self

    def predict_proba(self, X) -> np.ndarray:
        """Return probabilities for classes 0 and 1."""
        check_is_fitted(self, "model_")
        design = self._design(X)

        if list(design.columns) != self.design_columns_:
            raise ValueError("Prediction terms differ from fitted terms.")

        return self.model_.predict_proba(
            self.scaler_.transform(design.to_numpy(dtype=float))
        )

    def predict_ps(self, X) -> np.ndarray:
        """Return P(D=1 | X), the estimated propensity score."""
        check_is_fitted(self, "model_")

        class_one_positions = np.flatnonzero(self.classes_ == 1)

        if len(class_one_positions) != 1:
            raise RuntimeError("Fitted model has no unique class 1.")

        return self.predict_proba(X)[:, class_one_positions[0]]

    def predict(self, X) -> np.ndarray:
        """Predict treatment class using a 0.5 threshold."""
        return (self.predict_ps(X) >= 0.5).astype(int)

    def save(self, path, dataset_name=None) -> None:
        """Save the fitted model and metadata."""
        check_is_fitted(self, "model_")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {
                "model": self.model_,
                "scaler": self.scaler_,
                "scenario": self.scenario,
                "terms": self.terms_,
                "feature_names": list(self.feature_names or FEATURE_NAMES),
                "dataset_name": dataset_name,
                "C": self.C,
                "max_iter": self.max_iter,
                "random_state": self.random_state,
            },
            path,
        )


# Optional alias with a more general name.
ScenarioPropensityModel = MisspecifiedPropensityModel


# ---------------------------------------------------------
# 3. Outcome / CATE forest that ignores treatment-only covariates
# ---------------------------------------------------------

class OutcomeForest(RegressorMixin, BaseEstimator):
    """
    Random Forest regressor that ignores the treatment-only covariates.

    Used for every outcome and CATE model of the causal-ML learners, so
    X6 and X7 influence only the propensity-score model.

    Columns are dropped by position (X6, X7 are columns 5 and 6 of
    X1-X12). Any extra columns that EconML appends after the covariates
    (for example treatment indicators) are kept.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        min_samples_leaf: int = 10,
        max_features: float = 1.0,
        random_state: int = 42,
        n_jobs: int = 1,
        drop_columns: Sequence[int] = _TREATMENT_ONLY_POSITIONS,
    ):
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.drop_columns = drop_columns

    def fit(self, X, y, sample_weight=None):
        values = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float)

        if values.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if target.ndim == 2 and target.shape[1] == 1:
            target = target.ravel()

        drop = set(self.drop_columns)
        self.keep_ = [i for i in range(values.shape[1]) if i not in drop]

        if not self.keep_:
            raise ValueError("No columns left after dropping covariates.")

        self.model_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )

        self.model_.fit(
            values[:, self.keep_],
            target,
            sample_weight=sample_weight,
        )

        self.n_features_in_ = values.shape[1]

        return self

    def predict(self, X):
        check_is_fitted(self, "model_")
        values = np.asarray(X, dtype=float)

        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must have {self.n_features_in_} columns; "
                f"got shape {values.shape}."
            )

        return self.model_.predict(values[:, self.keep_])
