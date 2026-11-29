"""
DR-Learner with scenario-specific propensity-score estimation.

Run from the project root:
    python -m estimators.causal_ml.dr_learner

Or run this file directly from VS Code.

Models
------
1. Propensity model:
   Logistic Regression using the terms defined for the selected scenario.

2. Outcome regression model:
   Random Forest using X1-X5 and X8-X12 (X6, X7 are ignored).

3. Final CATE model:
   Random Forest using X1-X5 and X8-X12 (X6, X7 are ignored).

The true propensity score and true CATE are used only for evaluation,
not as training inputs to the DR-Learner.
"""

from pathlib import Path
import sys
from typing import Optional, Sequence

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import log_loss

from econml.dr import DRLearner


# ============================================================
# PROJECT PATHS AND IMPORTS
# ============================================================

# This file is:
# project_root/estimators/causal_ml/dr_learner.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from estimators.base import CATEEstimator
from estimators.causal_ml._ps_wrapper import (
    FEATURE_NAMES,
    MisspecifiedPropensityModel,
    OutcomeForest,
    PS_SCENARIOS,
)


# ============================================================
# DATASET DISCOVERY
# ============================================================

DATASET_DIR = (
    PROJECT_ROOT
    / "Data Generation"
    / "generated_datasets"
)


def find_datasets():
    """Find generated dataset CSV files, excluding the summary CSV."""
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Generated dataset directory does not exist: {DATASET_DIR}"
        )

    files = sorted(
        path
        for path in DATASET_DIR.rglob("dataset_*.csv")
        if "summary" not in path.stem.lower()
    )

    if not files:
        raise FileNotFoundError(
            f"No generated dataset CSV files found in: {DATASET_DIR}"
        )

    return files


# FEATURE_NAMES (X1-X12) is imported from _ps_wrapper above.


# ============================================================
# INPUT VALIDATION AND DATAFRAME CONVERSION
# ============================================================

def _to_dataframe(
    X,
    feature_names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Convert a covariate matrix into a DataFrame with column names."""

    if isinstance(X, pd.DataFrame):
        frame = X.copy()

        if feature_names is not None:
            if len(feature_names) != frame.shape[1]:
                raise ValueError(
                    "The number of feature names does not match "
                    "the number of columns in X."
                )
            frame.columns = list(feature_names)

        return frame

    array = np.asarray(X)

    if array.ndim != 2:
        raise ValueError("X must be a two-dimensional matrix.")

    names = (
        list(feature_names)
        if feature_names is not None
        else FEATURE_NAMES[:array.shape[1]]
    )

    if len(names) != array.shape[1]:
        raise ValueError(
            f"X contains {array.shape[1]} columns but "
            f"{len(names)} feature names were provided."
        )

    return pd.DataFrame(array, columns=names)


# ============================================================
# SCENARIO-SPECIFIC PROPENSITY CLASSIFIER
# ============================================================

class _ScenarioPropensityClassifier(BaseEstimator, ClassifierMixin):
    """
    Scikit-learn-compatible adapter for the project's propensity wrapper.

    The propensity model is fitted using treatment assignment D and the
    selected scenario terms. It does not load a previously saved model.

    terms:
        If provided, use these exact terms.
        Otherwise, use PS_SCENARIOS[scenario].

    feature_names:
        Names of the full covariate input matrix. The wrapper selects
        the appropriate terms and constructs interactions.
    """

    def __init__(
        self,
        scenario: str = "S01",
        terms: Optional[Sequence[str]] = None,
        feature_names: Optional[Sequence[str]] = None,
        C: float = np.inf,
        max_iter: int = 5000,
        random_state: int = 42,
    ):
        # Keep constructor parameters unchanged for sklearn.clone().
        self.scenario = scenario
        self.terms = terms
        self.feature_names = feature_names
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        """Fit Logistic Regression for the selected PS scenario."""

        frame = _to_dataframe(X, self.feature_names)
        y = np.asarray(y).ravel().astype(int)

        if len(frame) != len(y):
            raise ValueError("X and y must have the same number of rows.")

        if not np.isin(y, [0, 1]).all():
            raise ValueError("Treatment labels must be 0 or 1.")

        if np.unique(y).size != 2:
            raise ValueError(
                "The propensity training data must contain both "
                "treated and control observations."
            )

        selected_terms = self.terms

        if selected_terms is None:
            if self.scenario not in PS_SCENARIOS:
                raise ValueError(
                    f"Unknown propensity scenario: {self.scenario}"
                )

            selected_terms = PS_SCENARIOS[self.scenario]

        if selected_terms is None:
            raise ValueError(
                f"Terms for {self.scenario} are not defined. "
                "Populate PS_SCENARIOS with the exact terms for this "
                "scenario or pass terms explicitly."
            )

        self.feature_names_in_ = np.asarray(
            frame.columns, dtype=object
        )
        self.n_features_in_ = frame.shape[1]

        self.estimator_ = MisspecifiedPropensityModel(
            terms=list(selected_terms),
            feature_names=list(frame.columns),
            scenario=self.scenario,
            C=self.C,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )

        # Pass sample weights only if the existing wrapper supports them.
        if sample_weight is None:
            self.estimator_.fit(frame, y)
        else:
            try:
                self.estimator_.fit(
                    frame, y, sample_weight=sample_weight
                )
            except TypeError as exc:
                raise TypeError(
                    "MisspecifiedPropensityModel.fit must support "
                    "sample_weight to use weighted fitting."
                ) from exc

        self.classes_ = np.array([0, 1])

        return self

    def predict_proba(self, X):
        """Return probabilities in [control, treated] order."""

        if not hasattr(self, "estimator_"):
            raise RuntimeError("The propensity classifier is not fitted.")

        frame = _to_dataframe(X, self.feature_names_in_)

        probabilities = np.asarray(
            self.estimator_.predict_proba(frame)
        )

        if probabilities.shape != (len(frame), 2):
            raise ValueError(
                "Expected predict_proba to return an array of shape "
                "(n_samples, 2)."
            )

        return probabilities

    def predict(self, X):
        """Predict treatment assignment using a 0.5 threshold."""
        return (
            self.predict_proba(X)[:, 1] >= 0.5
        ).astype(int)

    def score(self, X, y):
        """Return negative log loss."""
        return -log_loss(
            np.asarray(y).ravel().astype(int),
            self.predict_proba(X),
            labels=[0, 1],
        )

    def get_propensity_scores(self, X):
        """Return the estimated probability of treatment."""
        return self.predict_proba(X)[:, 1]


# ============================================================
# DR-LEARNER ESTIMATOR
# ============================================================

class DRLearnerEstimator(CATEEstimator):
    """
    Doubly Robust Learner for Conditional Average Treatment Effects.

    Parameters
    ----------
    scenario:
        Propensity-score scenario, e.g. S01.

    terms:
        Exact terms for the scenario. If None, PS_SCENARIOS is used.

    feature_names:
        Full covariate names, normally X1-X12.

    n_estimators, min_samples_leaf:
        Random Forest settings shared by the outcome and final CATE models.

    cv:
        Cross-fitting folds used by EconML.

    Notes
    -----
    The propensity model uses scenario-specific terms.
    The outcome regression and final CATE models ignore the
    treatment-only covariates X6 and X7 (see OutcomeForest).
    """

    name = "DR-Learner"

    def __init__(
        self,
        scenario: str = "S01",
        terms: Optional[Sequence[str]] = None,
        feature_names: Optional[Sequence[str]] = None,
        n_estimators: int = 100,
        min_samples_leaf: int = 10,
        max_features: float = 1.0,
        cv: int = 5,
        random_state: int = 42,
        mc_iters: Optional[int] = None,
        mc_agg: str = "mean",
        max_iter: int = 5000,
        C: float = np.inf,
        min_propensity: float = 0.01,
    ):
        self.scenario = scenario
        self.terms = terms
        self.feature_names = (
            list(feature_names)
            if feature_names is not None
            else FEATURE_NAMES.copy()
        )
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.cv = cv
        self.random_state = random_state
        self.mc_iters = mc_iters
        self.mc_agg = mc_agg
        self.max_iter = max_iter
        self.C = C
        self.min_propensity = min_propensity

        self._model = None
        self._fitted = False

    def _build_model(self):
        """Create the EconML DRLearner and its component models."""

        propensity_model = _ScenarioPropensityClassifier(
            scenario=self.scenario,
            terms=self.terms,
            feature_names=self.feature_names,
            C=self.C,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )

        # Outcome regression nuisance model.
        # Uses all X1-X12 supplied to fit().
        regression_model = OutcomeForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )

        # Final model for conditional treatment-effect estimation.
        # Also uses all X1-X12 supplied to fit().
        final_model = OutcomeForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )

        return DRLearner(
            model_propensity=propensity_model,
            model_regression=regression_model,
            model_final=final_model,
            min_propensity=self.min_propensity,
            cv=self.cv,
            mc_iters=self.mc_iters,
            mc_agg=self.mc_agg,
            random_state=self.random_state,
        )

    def fit(self, X, D, Y, ps=None, inference=None):
        """
        Fit DRLearner using observed covariates, treatment, and outcome.

        ps is accepted for interface compatibility and ignored: this
        estimator fits its own scenario-specific propensity model.
        """

        X_frame = _to_dataframe(X, self.feature_names)
        D = np.asarray(D).ravel()
        Y = np.asarray(Y).ravel().astype(float)

        if not (len(X_frame) == len(D) == len(Y)):
            raise ValueError(
                "X, D, and Y must have the same number of rows."
            )

        if not np.isin(D, [0, 1]).all():
            raise ValueError("D must contain only 0 and 1.")

        D = D.astype(int)

        if np.unique(D).size != 2:
            raise ValueError("D must contain both treatment groups.")

        if not np.isfinite(X_frame.to_numpy(dtype=float)).all():
            raise ValueError("X contains missing or infinite values.")

        if not np.isfinite(Y).all():
            raise ValueError("Y contains missing or infinite values.")

        self._model = self._build_model()

        # Do not pass true PS, potential outcomes, or true CATE into fit().
        self._model.fit(
            Y,
            D,
            X=X_frame,
            W=None,
            inference=inference,
        )

        self._fitted = True
        self.feature_names_ = list(X_frame.columns)

        return self

    def predict_cate(self, X):
        """Estimate the CATE for each row."""
        self._check_fitted()

        X_frame = _to_dataframe(X, self.feature_names_)

        return np.asarray(
            self._model.effect(X_frame)
        ).ravel()

    def predict(self, X):
        """Alias for predict_cate()."""
        return self.predict_cate(X)

    def _check_fitted(self):
        if not self._fitted or self._model is None:
            raise RuntimeError(
                "Call fit() before requesting predictions."
            )


# ============================================================
# EXAMPLE: FIT ONE DATASET AND EVALUATE CATE
# ============================================================

if __name__ == "__main__":

    datasets = find_datasets()

    print("\nAvailable datasets:")
    for i, path in enumerate(datasets):
        print(f"{i}: {path.name}")

    # Select the first dataset for this basic smoke test.
    # Change this index if you want to test another dataset.
    dataset_index = 0

    if not 0 <= dataset_index < len(datasets):
        raise IndexError("Invalid dataset_index.")

    dataset_path = datasets[dataset_index]

    print(f"\nProject root : {PROJECT_ROOT}")
    print(f"Dataset      : {dataset_path.name}")
    print(f"PS scenario  : S01")

    data = pd.read_csv(dataset_path)

    required_columns = FEATURE_NAMES + ["D", "Y"]
    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    X = data[FEATURE_NAMES]
    D = data["D"]
    Y = data["Y"]

    estimator = DRLearnerEstimator(
        scenario="S01",
        terms=None,  # Uses PS_SCENARIOS["S01"].
        feature_names=FEATURE_NAMES,
        n_estimators=100,
        min_samples_leaf=10,
        max_features=1.0,
        cv=5,
        random_state=42,
    )

    print("\nFitting DR-Learner...")
    estimator.fit(X=X, D=D, Y=Y)

    cate_estimates = estimator.predict_cate(X)

    print("\nDR-Learner fit completed.")
    print(f"Dataset rows: {len(data)}")
    print("First 10 estimated CATE values:")
    print(cate_estimates[:10])

    # Evaluate only after fitting, using the simulation truth.
    if "cate_true" in data.columns:
        cate_true = data["cate_true"].to_numpy(dtype=float)
        errors = cate_estimates - cate_true

        bias = np.mean(errors)
        rmse = np.sqrt(np.mean(errors ** 2))
        pehe = np.sqrt(np.mean(errors ** 2))

        print("\nCATE evaluation")
        print(f"Bias : {bias:.6f}")
        print(f"RMSE : {rmse:.6f}")
        print(f"PEHE : {pehe:.6f}")
    else:
        print(
            "\nCATE_true is not in this dataset; "
            "simulation accuracy metrics were not calculated."
        )