
"""
estimators/causal_ml/_ps_wrapper.py

Shared helper file for the causal-ML estimators:
    X-Learner, R-Learner, DR-Learner, Causal Forest and Double ML.

Provides:
    1. MisspecifiedPropensityModel
    2. OutcomeForest

Scenario definitions must match misspecification/build_ps_scenarios.py.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


# ---------------------------------------------------------
# 1. Feature configuration
# ---------------------------------------------------------

FEATURE_NAMES = [f"X{i}" for i in range(1, 13)]

TREATMENT_ONLY_FEATURES = ["X6", "X7"]

OUTCOME_FEATURES = [
    name for name in FEATURE_NAMES
    if name not in TREATMENT_ONLY_FEATURES
]

_TREATMENT_ONLY_POSITIONS = tuple(
    FEATURE_NAMES.index(name)
    for name in TREATMENT_ONLY_FEATURES
)

TRUE_PS_TERMS = [
    "X1", "X2", "X3", "X4", "X5", "X6", "X7",
    "X1_X2", "X3_X6",
]


# ---------------------------------------------------------
# 2. Propensity-score scenario definitions
# ---------------------------------------------------------

# These definitions must match build_ps_scenarios.py.
#
# S01     Correct logistic specification
# S02     Omit confounder X4
# S03     Omit treatment-only variable X7
# S04_1   Omit interaction X1_X2
# S04_2   Omit interaction X3_X6
# S04_3   Omit both interactions
# S05     Add outcome-only variable X8
# S06_1   Add incorrect interaction X3_X4
# S06_2   Add incorrect interaction X6_X7
# S07     Add squared term X5_X5 (X5 squared)
# S08_1   Correct terms with RF
# S08_2   Correct terms with SVM
# S09_1   S02 terms with RF/SVM
# S09_2   S04_1 terms with RF/SVM
# S09_3   S07 terms with RF/SVM
# S10     Omit X4 and add X8
# S10_RF  S10 terms with RF
# S10_SVM S10 terms with SVM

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

    "S06_1": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7",
        "X1_X2", "X3_X6", "X3_X4",
    ],

    "S06_2": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7",
        "X1_X2", "X3_X6", "X6_X7",
    ],

    "S07": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7",
        "X1_X2", "X3_X6", "X5_X5",
    ],

    "S08_1": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7",
        "X1_X2", "X3_X6",
    ],

    "S08_2": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7",
        "X1_X2", "X3_X6",
    ],

    "S09_1_RF": [
        "X1", "X2", "X3", "X5", "X6", "X7",
        "X1_X2", "X3_X6",
    ],

    "S09_1_SVM": [
        "X1", "X2", "X3", "X5", "X6", "X7",
        "X1_X2", "X3_X6",
    ],

    "S09_2_RF": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7",
        "X3_X6",
    ],

    "S09_2_SVM": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7",
        "X3_X6",
    ],

    "S09_3_RF": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7",
        "X1_X2", "X3_X6", "X5_X5",
    ],

    "S09_3_SVM": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7",
        "X1_X2", "X3_X6", "X5_X5",
    ],

    # S10: omit X4 and add X8.
    "S10": [
        "X1", "X2", "X3", "X5", "X6", "X7", "X8",
        "X1_X2", "X3_X6",
    ],

    # S10 with random forest.
    "S10_RF": [
        "X1", "X2", "X3", "X5", "X6", "X7", "X8",
        "X1_X2", "X3_X6",
    ],

    # S10 with support vector machine.
    "S10_SVM": [
        "X1", "X2", "X3", "X5", "X6", "X7", "X8",
        "X1_X2", "X3_X6",
    ],
}


# Scenarios not listed here use logistic regression by default.
MODEL_CLASS_BY_SCENARIO = {
    "S08_1": "rf",
    "S08_2": "svm",

    "S09_1_RF": "rf",
    "S09_1_SVM": "svm",

    "S09_2_RF": "rf",
    "S09_2_SVM": "svm",

    "S09_3_RF": "rf",
    "S09_3_SVM": "svm",

    "S10_RF": "rf",
    "S10_SVM": "svm",
}


# ---------------------------------------------------------
# 3. Scenario-specific propensity-score model
# ---------------------------------------------------------

class MisspecifiedPropensityModel(ClassifierMixin, BaseEstimator):
    """
    Scikit-learn-compatible scenario-specific propensity-score estimator.

    Supports:
        Logistic regression
        Random forest
        Support vector machine

    Input:
        X: covariates X1-X12
        y: binary treatment indicator D

    Output:
        predict_proba(X): probabilities for classes 0 and 1
        predict_ps(X): propensity score P(D=1 | X)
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
                f"{self.scenario} has no verified term list."
            )

        selected = list(selected)

        if not selected:
            raise ValueError(
                "At least one PS predictor term is required."
            )

        if len(selected) != len(set(selected)):
            raise ValueError(
                "Duplicate terms found in the PS specification."
            )

        for term in selected:

            if not isinstance(term, str):
                raise TypeError(
                    f"Invalid PS term: {term!r}"
                )

            parts = term.split("_")

            valid_main = (
                re.fullmatch(r"X\d+", term) is not None
            )

            valid_interaction = (
                len(parts) == 2
                and all(
                    re.fullmatch(r"X\d+", part)
                    for part in parts
                )
            )

            if not (valid_main or valid_interaction):
                raise ValueError(
                    f"Unsupported PS term: {term!r}"
                )

        return selected

    def _to_frame(self, X) -> pd.DataFrame:

        if isinstance(X, pd.DataFrame):
            frame = X.copy()

        else:

            array = np.asarray(X)

            if array.ndim != 2:
                raise ValueError(
                    "X must be a two-dimensional array."
                )

            names = self.feature_names

            if names is None:
                names = [
                    f"X{i + 1}"
                    for i in range(array.shape[1])
                ]

            if len(names) != array.shape[1]:
                raise ValueError(
                    "feature_names length must match "
                    "the number of columns in X."
                )

            frame = pd.DataFrame(
                array,
                columns=list(names),
            )

        if not frame.columns.is_unique:
            raise ValueError(
                "X contains duplicate column names."
            )

        if self.feature_names is not None:

            missing = (
                set(self.feature_names) - set(frame.columns)
            )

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
                    frame[term],
                    errors="raise",
                ).to_numpy()

                continue

            parts = term.split("_")

            if len(parts) == 2:

                left, right = parts

                if (
                    left not in frame.columns
                    or right not in frame.columns
                ):
                    raise ValueError(
                        f"Cannot construct interaction {term}: "
                        f"missing {left} or {right}."
                    )

                left_values = pd.to_numeric(
                    frame[left],
                    errors="raise",
                ).to_numpy()

                right_values = pd.to_numeric(
                    frame[right],
                    errors="raise",
                ).to_numpy()

                design[term] = (
                    left_values * right_values
                )

            else:
                raise ValueError(
                    f"Covariate {term} is missing from input data."
                )

        result = pd.DataFrame(
            design,
            index=frame.index,
        )

        if not np.isfinite(
            result.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                "PS predictors contain missing or infinite values."
            )

        return result

    def fit(self, X, y, sample_weight=None):
        """Fit the scenario-specific propensity model."""

        design = self._design(X)
        y_array = np.asarray(y).reshape(-1)

        if len(y_array) != len(design):
            raise ValueError(
                "X and y must have the same number of rows."
            )

        if pd.isna(y_array).any():
            raise ValueError(
                "Treatment y contains missing values."
            )

        unique = np.unique(y_array)

        if not np.array_equal(
            unique,
            np.array([0, 1]),
        ):
            raise ValueError(
                "Treatment y must contain both binary classes 0 and 1."
            )

        values = design.to_numpy(dtype=float)

        # Standardise predictors within this fit.
        self.scaler_ = StandardScaler().fit(values)

        model_class = MODEL_CLASS_BY_SCENARIO.get(
            self.scenario,
            "logit",
        )

        self.model_class_ = model_class

        if model_class == "rf":

            self.model_ = RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=10,
                n_jobs=1,
                random_state=self.random_state,
            )

        elif model_class == "svm":

            self.model_ = SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                probability=True,
                random_state=self.random_state,
            )

        else:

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

        if model_class == "logit":

            scale = self.scaler_.scale_
            coef_std = self.model_.coef_[0]

            self.coef_original_ = (
                coef_std / scale
            )

            self.intercept_original_ = float(
                self.model_.intercept_[0]
                - np.sum(
                    coef_std * self.scaler_.mean_ / scale
                )
            )

        else:

            self.coef_original_ = np.full(
                values.shape[1],
                np.nan,
            )

            self.intercept_original_ = float("nan")

        self.terms_ = self._get_terms()

        self.design_columns_ = list(
            design.columns
        )

        self.classes_ = self.model_.classes_

        self.n_features_in_ = len(
            self.design_columns_
        )

        self.feature_names_in_ = np.asarray(
            self.design_columns_,
            dtype=object,
        )

        return self

    def predict_proba(self, X) -> np.ndarray:
        """Return probabilities for treatment classes 0 and 1."""

        check_is_fitted(self, "model_")

        design = self._design(X)

        if list(design.columns) != self.design_columns_:
            raise ValueError(
                "Prediction terms differ from fitted terms."
            )

        return self.model_.predict_proba(
            self.scaler_.transform(
                design.to_numpy(dtype=float)
            )
        )

    def predict_ps(self, X) -> np.ndarray:
        """Return P(D=1 | X)."""

        check_is_fitted(self, "model_")

        class_one_positions = np.flatnonzero(
            self.classes_ == 1
        )

        if len(class_one_positions) != 1:
            raise RuntimeError(
                "Fitted model has no unique class 1."
            )

        return self.predict_proba(X)[
            :, class_one_positions[0]
        ]

    def predict(self, X) -> np.ndarray:
        """Predict treatment class using a 0.5 threshold."""

        return (
            self.predict_ps(X) >= 0.5
        ).astype(int)

    def save(self, path, dataset_name=None) -> None:
        """Save the fitted model and metadata."""

        check_is_fitted(self, "model_")

        path = Path(path)
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        joblib.dump(
            {
                "model": self.model_,
                "scaler": self.scaler_,
                "scenario": self.scenario,
                "terms": self.terms_,
                "feature_names": list(
                    self.feature_names or FEATURE_NAMES
                ),
                "dataset_name": dataset_name,
                "C": self.C,
                "max_iter": self.max_iter,
                "random_state": self.random_state,
            },
            path,
        )


# Optional alias.
ScenarioPropensityModel = MisspecifiedPropensityModel


# ---------------------------------------------------------
# 4. Outcome / CATE forest
# ---------------------------------------------------------

class OutcomeForest(RegressorMixin, BaseEstimator):
    """
    Random Forest regressor that excludes treatment-only covariates.

    IMPORTANT:
    The first 12 columns supplied to this class must be X1-X12
    in their original order. X6 and X7 are dropped by position.

    Any additional columns appended after X1-X12 are retained.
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

        values = np.asarray(
            X,
            dtype=float,
        )

        target = np.asarray(
            y,
            dtype=float,
        )

        if values.ndim != 2:
            raise ValueError(
                "X must be a two-dimensional array."
            )

        if target.ndim == 2 and target.shape[1] == 1:
            target = target.ravel()

        if len(values) != len(target):
            raise ValueError(
                "X and y must have the same number of rows."
            )

        if values.shape[1] < 12:
            raise ValueError(
                "OutcomeForest expects X1-X12 as the first "
                "12 columns. The supplied input has fewer than "
                "12 columns."
            )

        # Drop X6 and X7, retaining all other columns.
        drop = set(self.drop_columns)

        self.keep_ = [
            i
            for i in range(values.shape[1])
            if i not in drop
        ]

        if not self.keep_:
            raise ValueError(
                "No columns left after dropping covariates."
            )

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

        check_is_fitted(
            self,
            "model_",
        )

        values = np.asarray(
            X,
            dtype=float,
        )

        if (
            values.ndim != 2
            or values.shape[1] != self.n_features_in_
        ):
            raise ValueError(
                f"X must have {self.n_features_in_} columns; "
                f"got shape {values.shape}."
            )

        return self.model_.predict(
            values[:, self.keep_]
        )

