"""
estimators/causal_ml/_ps_wrapper.py

Shared helper file for the causal-ML estimators (X-, R-, DR-Learner, Causal
Forest, Double ML). It is not an estimator itself and is never run directly.

WHERE TO SAVE IT
----------------
    project_root/estimators/causal_ml/_ps_wrapper.py
(the same folder as x_learner.py, r_learner.py, dr_learner.py,
causal_forest.py and double_ml.py). Replace any older copy there: the old
versions (S01-S05 only, no MODEL_CLASS_BY_SCENARIO) make the run fail.

WHY IT IS NEEDED
----------------
The study asks how a WRONG propensity-score (PS) model changes CATE
estimates, and which covariates each model may see. This file holds the two
things every causal-ML estimator needs for that, so the five estimator files
do not repeat them:

  1. MisspecifiedPropensityModel  - OUR propensity model for a scenario ID
     (S01 correct; S02-S10 deliberately wrong terms and/or RF / SVM).
  2. OutcomeForest                - OUR random forest for outcome and CATE
     models. It ignores X6 and X7, because those two variables are
     treatment-only (they affect who is treated, not the outcome).

If these lived inside each estimator, a change (e.g. a new scenario) would
have to be made five times and the estimators could silently disagree.

NOT BUILT-IN versus BUILT-IN
----------------------------
Built-in (libraries): LogisticRegression, RandomForestClassifier, SVC,
RandomForestRegressor, StandardScaler, BaseEstimator, ClassifierMixin,
RegressorMixin, check_is_fitted, numpy, pandas, joblib, re.
Our own (this file): FEATURE_NAMES, PS_SCENARIOS, MODEL_CLASS_BY_SCENARIO,
MisspecifiedPropensityModel, OutcomeForest.

WHAT THIS CODE DOES
-------------------
1. PS_SCENARIOS / MODEL_CLASS_BY_SCENARIO (lookup tables)
     scenario ID -> which terms the PS model may use, and which model class.
2. MisspecifiedPropensityModel (the PS ESTIMATOR)
     fit(X, D):     builds the scenario's term columns (main effects,
                    interactions such as X1_X2 = X1*X2, squares such as X1_X1),
                    standardises them, fits logistic regression / random forest /
                    SVM to predict treatment D.
     predict_ps(X): returns the estimated propensity score P(D=1 | X).
     It follows the scikit-learn style (fit / predict_proba / clone), so EconML
     can copy it for every cross-fitting fold.
3. OutcomeForest (the OUTCOME / CATE model)
     a random forest that first drops the treatment-only columns X6 and X7,
     then fits on the rest. Any extra columns EconML appends (e.g. the
     treatment column) are kept.

WHAT THIS CODE DOES NOT DO
--------------------------
  * It does not estimate any CATE and it is not one of the six estimators.
  * It does not generate data (see the "Data Generation" folder) or read CSV files.
  * It does not use the true propensity score, the true CATE or the potential
    outcomes (e_X, CATE_true, mu0_X, mu1_X). Those are for evaluation only.
  * It does not tune anything: forest size, leaf size and max_features for
    OutcomeForest are passed in from simulation/tuning.py. The PS models use
    fixed settings (RF: 300 trees, leaf 10; SVM: RBF, C=1; logit: no penalty).
  * It does not pick the scenario: run_monte_carlo.py loops over the scenarios.
  * It does not detect which variables are treatment-only: X6 and X7 are
    hard-coded (TREATMENT_ONLY_FEATURES) and dropped by column position, so the
    column order X1...X12 must not change.
  * It does not trim or clip propensity scores. Clipping is done by EconML
    (min_propensity) or by the estimator that uses the score.
  * Random forest and SVM scenarios give no logistic coefficients
    (coef_original_ is NaN there).

HOW IT CONNECTS TO THE OTHER SCRIPTS
------------------------------------
  misspecification/build_ps_scenarios.py
        holds SCENARIO_DEFINITIONS (terms + model_class). PS_SCENARIOS and
        MODEL_CLASS_BY_SCENARIO here must match it; fit_estimators.py checks
        this and stops the run if they differ.

  simulation/run_monte_carlo.py
        (a) imports MisspecifiedPropensityModel and fits it ONCE per
            replication on the full sample (no cross-fitting) to get ps_hat,
            which is also compared with the true PS for the PS-quality results;
        (b) imports OUTCOME_FEATURES (X1-X5, X8-X12), the columns used when
            tuning the forests.
        ps_hat is handed on to fit_estimators.py.

  simulation/fit_estimators.py
        imports PS_SCENARIOS, OUTCOME_FEATURES, MODEL_CLASS_BY_SCENARIO (for the
        consistency check). It gives ps_hat to AIPW. The five causal-ML
        estimators below do NOT reuse ps_hat: they refit the PS model
        themselves inside their own cross-fitting.

  estimators/causal_ml/dr_learner.py, r_learner.py, x_learner.py,
  causal_forest.py, double_ml.py
        each import MisspecifiedPropensityModel (the PS model EconML calls for
        e(x)) and OutcomeForest (outcome and CATE models). In dr_learner.py
        the PS model is wrapped by _ScenarioPropensityClassifier.

  estimators/classical/aipw.py, ipw.py, psm.py
        do not import this file. They receive ps_hat (computed here, via
        run_monte_carlo.py) as an input array.

  simulation/metrics.py
        never imports this file; it only compares the estimates with the truth.

DATA FLOW IN ONE LINE
---------------------
  data table (X1-X12, D, Y)
      -> run_monte_carlo.py: MisspecifiedPropensityModel -> ps_hat  (AIPW)
      -> fit_estimators.py -> each causal-ML estimator
             -> its own MisspecifiedPropensityModel (per fold) for e(x)
             -> OutcomeForest for the outcome / CATE models
      -> predict_cate(X) -> metrics.py (vs CATE_true)

"""

from __future__ import annotations

import re                       # built-in: checks that term names look like X1 or X1_X2
from pathlib import Path
from typing import Sequence

import joblib                   # built-in library: saves a fitted model to disk
import numpy as np
import pandas as pd

# All built-in scikit-learn pieces:
#   BaseEstimator / ClassifierMixin / RegressorMixin  make our classes behave like
#       scikit-learn models (get_params, clone(), fit / predict), which EconML needs
#   RandomForestClassifier / SVC / LogisticRegression  the three propensity models
#   RandomForestRegressor                              the outcome / CATE forest
#   StandardScaler                                     rescales predictors (mean 0, sd 1)
#   check_is_fitted                                    error if predict is called before fit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted


# ---------------------------------------------------------
# 1. Feature configuration
# ---------------------------------------------------------

# The 12 covariate column names, in the order the data tables use. Column ORDER
# matters: OutcomeForest drops X6 and X7 by position.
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

# The terms of the TRUE data-generating PS model (the same as scenario S01).
# "X1_X2" means the product X1 * X2 (an interaction).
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
#   S06_1  add incorrect interaction X3_X4   S06_2  add X6_X7
#   S07    add X5_X5 (X5 squared)
#   S08_x  correct terms, RF (S08_1) / SVM (S08_2) propensity model
#   S09_x  S02 / S04_1 / S07 terms with RF or SVM propensity model
#   S10    omit X4 and add X8; S10_RF / S10_SVM use RF / SVM.
# Dictionary: scenario ID -> list of terms the PS model is allowed to use.
# The scenario ID is what run_monte_carlo.py loops over.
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
        "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X1_X2", "X3_X6", "X3_X4",
    ],
    "S06_2": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X1_X2", "X3_X6", "X6_X7",
    ],
    "S07": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X1_X2", "X3_X6", "X5_X5",
    ],
    "S08_1": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X1_X2", "X3_X6",
    ],
    "S08_2": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X1_X2", "X3_X6",
    ],
    "S09_1_RF": [
        "X1", "X2", "X3", "X5", "X6", "X7", "X1_X2", "X3_X6",
    ],
    "S09_1_SVM": [
        "X1", "X2", "X3", "X5", "X6", "X7", "X1_X2", "X3_X6",
    ],
    "S09_2_RF": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X3_X6",
    ],
    "S09_2_SVM": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X3_X6",
    ],
    "S09_3_RF": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X1_X2", "X3_X6", "X5_X5",
    ],
    "S09_3_SVM": [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X1_X2", "X3_X6", "X5_X5",
    ],
    "S10": [
        "X1", "X2", "X3", "X5", "X6", "X7", "X8", "X1_X2", "X3_X6",
    ],
    "S10_RF": [
        "X1", "X2", "X3", "X5", "X6", "X7", "X8", "X1_X2", "X3_X6",
    ],
    "S10_SVM": [
        "X1", "X2", "X3", "X5", "X6", "X7", "X8", "X1_X2", "X3_X6",
    ],
}

# Propensity-model class per scenario. A scenario NOT listed here uses "logit"
# (logistic regression); the listed ones use "rf" (random forest) or "svm".
# Mirrors build_ps_scenarios.py (checked in fit_estimators.py).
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
# 2. Scenario-specific propensity-score model
# ---------------------------------------------------------

class MisspecifiedPropensityModel(ClassifierMixin, BaseEstimator):
    """
    Scikit-learn-compatible scenario-specific PS estimator.

    Uses the same estimator as estimate_propensity_scores.py, so the
    classical and causal-ML estimators see comparable propensity scores:
    standardised predictors + unpenalised logistic regression (C=inf)
    for the logit scenarios; random forest or SVM for the scenarios listed in
    MODEL_CLASS_BY_SCENARIO.

    Input : X (covariates X1-X12, DataFrame or array) and y = treatment D (0/1).
    Output: predict_proba(X) = [P(D=0), P(D=1)]; predict_ps(X) = P(D=1 | X).
    Only the terms of the chosen scenario are used, so the model can be
    deliberately wrong (e.g. S02 leaves out X4).
    "self" is the model object; values saved as self.x_ (trailing underscore)
    are created during fit().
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
        # Store constructor parameters unchanged for sklearn cloning
        # (EconML clone()s the model for each cross-fitting fold).
        #   terms        explicit term list; None = use the scenario's terms
        #   feature_names column names to give an array
        #   scenario     ID such as "S01"; picks the terms and the model class
        #   C, max_iter  logistic regression only (C=inf = no penalty)
        #   random_state seed of the model
        self.terms = terms
        self.feature_names = feature_names
        self.scenario = scenario
        self.C = C
        self.max_iter = max_iter
        self.random_state = random_state

    # Decides which terms the model uses and checks that they are valid.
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

        # Sanity checks: non-empty, no duplicates, names look like X3 or X1_X2.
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

    # EconML passes arrays without names; this puts the names X1...X12 back
    # (or copies a DataFrame) so terms can be found by name.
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

    # Builds the PS design matrix: one column per term. A main effect (X3) is
    # copied; an interaction (X1_X2) is the product of its two columns;
    # a square (X1_X1) is a column times itself.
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
        """Fit the scenario-specific propensity model."""
        # Step 1: build the term columns.  Step 2: check y is 0/1 with both classes.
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

        # Step 3: standardise inside every fit (as in estimate_propensity_scores.py).
        self.scaler_ = StandardScaler().fit(values)

        # Step 4: choose the model class for this scenario ("logit" if not listed).
        model_class = MODEL_CLASS_BY_SCENARIO.get(self.scenario, "logit")
        self.model_class_ = model_class

        # (settings below are fixed in the code, not tuned)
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

        # Step 5: fit on the standardised terms.
        self.model_.fit(
            self.scaler_.transform(values),
            y_array.astype(int),
            sample_weight=sample_weight,
        )

        if model_class == "logit":
            # Coefficients converted back to the original covariate scale.
            scale = self.scaler_.scale_
            coef_std = self.model_.coef_[0]
            self.coef_original_ = coef_std / scale
            self.intercept_original_ = float(
                self.model_.intercept_[0]
                - np.sum(coef_std * self.scaler_.mean_ / scale)
            )
        else:
            # RF / SVM have no logistic coefficients.
            self.coef_original_ = np.full(values.shape[1], np.nan)
            self.intercept_original_ = float("nan")

        # Remember what was used, so predict_proba can check it matches.
        self.terms_ = self._get_terms()
        self.design_columns_ = list(design.columns)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = len(self.design_columns_)
        self.feature_names_in_ = np.asarray(
            self.design_columns_, dtype=object
        )

        return self

    # Called by EconML on held-out rows: returns [P(D=0), P(D=1)] per row.
    def predict_proba(self, X) -> np.ndarray:
        """Return probabilities for classes 0 and 1."""
        check_is_fitted(self, "model_")
        design = self._design(X)

        if list(design.columns) != self.design_columns_:
            raise ValueError("Prediction terms differ from fitted terms.")

        return self.model_.predict_proba(
            self.scaler_.transform(design.to_numpy(dtype=float))
        )

    # Only the P(D=1 | X) column: the estimated propensity score e(x).
    def predict_ps(self, X) -> np.ndarray:
        """Return P(D=1 | X), the estimated propensity score."""
        check_is_fitted(self, "model_")

        class_one_positions = np.flatnonzero(self.classes_ == 1)

        if len(class_one_positions) != 1:
            raise RuntimeError("Fitted model has no unique class 1.")

        return self.predict_proba(X)[:, class_one_positions[0]]

    # Hard 0/1 class at a 0.5 cut-off; not used for the CATE.
    def predict(self, X) -> np.ndarray:
        """Predict treatment class using a 0.5 threshold."""
        return (self.predict_ps(X) >= 0.5).astype(int)

    # Writes the fitted model to a .joblib file (used by the propensity-score
    # estimation scripts, not by the Monte Carlo run).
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


# Optional alias: another name for the same class.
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

    WHY: in the data, X6 and X7 only affect treatment, not the outcome, so
    outcome / CATE models must not use them. This class is a built-in
    RandomForestRegressor that drops those two columns first.
    Input : X (an array with X1-X12 first, maybe extra columns after) and y.
    Output: predict(X) = forest prediction using the kept columns only.
    The number of trees, leaf size and max_features come from tuning.py
    (passed in by fit_estimators.py).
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
        # Step 1: convert inputs to plain numeric arrays.
        values = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float)

        if values.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if target.ndim == 2 and target.shape[1] == 1:
            target = target.ravel()

        # Step 2: work out which column positions to keep (all except 5 and 6).
        drop = set(self.drop_columns)
        self.keep_ = [i for i in range(values.shape[1]) if i not in drop]

        if not self.keep_:
            raise ValueError("No columns left after dropping covariates.")

        # Step 3: an ordinary built-in random forest.
        self.model_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )

        # Step 4: fit it on the kept columns only.
        self.model_.fit(
            values[:, self.keep_],
            target,
            sample_weight=sample_weight,
        )

        self.n_features_in_ = values.shape[1]

        return self

    def predict(self, X):
        # Same drop of X6 and X7 at prediction time; the column count must match fit().
        check_is_fitted(self, "model_")
        values = np.asarray(X, dtype=float)

        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must have {self.n_features_in_} columns; "
                f"got shape {values.shape}."
            )

        return self.model_.predict(values[:, self.keep_])
