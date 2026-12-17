"""
estimators/causal_ml/dr_learner.py

DR-Learner (Doubly Robust Learner) with scenario-specific propensity-score
estimation.

Run from the project root:
    python -m estimators.causal_ml.dr_learner

Or run this file directly from VS Code. (The block at the bottom is only a
small smoke test on one saved dataset; the Monte Carlo study does not use it.)

WHAT THE DR-LEARNER DOES (EconML econml.dr.DRLearner)
-----------------------------------------------------
1. NUISANCE MODELS, fitted with CROSS-FITTING (cv folds):
       e(x)      = P(D = 1 | X)        propensity model   (scenario model)
       mu_d(x)   = E[Y | X, D = d]     outcome regression (OutcomeForest)
   Both are predicted for each person by models that did NOT see that person.
2. DOUBLY ROBUST PSEUDO-OUTCOME for every person i:
       phi_i = mu_1(x_i) - mu_0(x_i)
               + D_i (Y_i - mu_1(x_i)) / e(x_i)
               - (1 - D_i)(Y_i - mu_0(x_i)) / (1 - e(x_i))
   (The EconML page describes it as: regress the doubly robust outcome of
   treatment t minus that of the control on X.) e(x) is clipped to
   [min_propensity, 1 - min_propensity] before dividing.
3. FINAL STAGE: a random forest learns  phi  as a function of X.
   Its prediction is the CATE:  tau(x).
"Doubly robust" means the pseudo-outcome stays centred on the true effect if
EITHER the propensity model OR the outcome model is correct. Whether that
protects the DR-Learner against the propensity misspecification in S02-S09 is
exactly what the study measures; it is not assumed here.

WHICH MODEL USES WHICH COVARIATES
---------------------------------
The learner is given the full covariate table X1, ..., X12.
  * Propensity model e(x)    -> receives X1-X12 and builds its own terms for the
                                scenario (it may use X6, X7 and interactions).
  * Outcome regression mu(x) -> receives X1-X12 PLUS the treatment column
                                (13 columns). OutcomeForest drops X6 and X7 and
                                keeps the treatment column.
  * Final CATE model         -> receives X1-X12; OutcomeForest drops X6 and X7,
                                so it uses X1-X5 and X8-X12.
The roles are fixed in the code (see _ps_wrapper.py); nothing is detected from
the data.

PROPENSITY-SCORE SCENARIOS
--------------------------
Terms come from _ps_wrapper.PS_SCENARIOS (S01-S05, S06_1/2, S07, S08_1/2,
S09_*), mirrored in misspecification/build_ps_scenarios.py. The model class
(logit / random forest / SVM) is chosen from the scenario ID inside
MisspecifiedPropensityModel. S01 uses:
   Main effects: X1, X2, X3, X4, X5, X6, X7
   Interactions: X1_X2, X3_X6

HOW THIS FILE USES econml.dr.DRLearner  (EconML reference page, 0.16.0)
------------------------------------------------------------------------
Signature on the page:
    DRLearner(*, model_propensity='auto', model_regression='auto',
              model_final=StatsModelsLinearRegression(), discrete_outcome=False,
              multitask_model_final=False, featurizer=None, min_propensity=1e-06,
              categories='auto', cv=2, mc_iters=None, mc_agg='mean',
              random_state=None, allow_missing=False, use_ray=False,
              ray_remote_func_options=None)
    fit(Y, T, *, X=None, W=None, ..., inference='auto')
    effect(X=None, *, T0=0, T1=1)
  model_propensity   "arbitrary scikit-learn classifier" for Pr[T=t | X, W],
                     trained on (features, controls) concatenated. We pass
                     _ScenarioPropensityClassifier (our adapter).
  model_regression   estimator for E[Y | X, W, T], "trained by regressing Y on
                     (features, controls, one-hot-encoded treatments)
                     concatenated; the baseline treatment is excluded".
                     We pass OutcomeForest. With binary D this is X1-X12 plus
                     ONE treatment column, which OutcomeForest keeps.
  model_final        regressor for the final CATE model, trained on the doubly
                     robust outcomes with X as features. We pass OutcomeForest.
  min_propensity     "minimum propensity at which to clip propensity estimates
                     to avoid dividing by zero". EconML default 1e-6; we use
                     0.01 (our choice: it keeps the 1/e weights from exploding).
  cv                 EconML default 2; we use 5 folds. For a discrete treatment
                     the folds are stratified by D and shuffled.
  mc_iters / mc_agg  optional repetition of the cross-fitting; left at None (once).
  discrete_outcome=False (Y continuous), multitask_model_final=False,
  featurizer=None, categories='auto' (control = smaller value, 0),
  allow_missing=False, use_ray=False: left at their defaults.
  random_state       seed: the replication's fit_seed.
  fit(Y, T, X=, W=)  outcome first, then treatment. W=None: no extra controls.
  inference          the page lists 'bootstrap' as supported; we pass None, so no
                     intervals are produced (this class has no interval method).
  effect(X, T0=0, T1=1)   CATE of treated (1) versus control (0).

BUILT-IN (library) PARTS versus OUR OWN PARTS
---------------------------------------------
BUILT-IN, we only call or inherit them:
  econml.dr.DRLearner       the DR-Learner algorithm (cross-fitting, pseudo-
                            outcomes, final stage). Calls used: DRLearner(...),
                            .fit(...), .effect(...).
  sklearn BaseEstimator, ClassifierMixin   make our adapter behave like a
                            scikit-learn classifier (so EconML can clone it).
  sklearn log_loss          used for scoring the propensity model.
  numpy (np), pandas (pd), pathlib, sys, typing   helpers.
OUR OWN, written for this project:
  DRLearnerEstimator           this class (fit / predict_cate wrapper)
  _ScenarioPropensityClassifier  adapter between EconML and our propensity model
  _to_dataframe, find_datasets   small helpers in this file
  OutcomeForest                NOT built-in: our class in _ps_wrapper.py = a
                               built-in RandomForestRegressor that drops X6, X7
  MisspecifiedPropensityModel  NOT built-in: our class in _ps_wrapper.py
  CATEEstimator                our common interface (estimators/base.py)

HOW THE INPUTS (X, treatment, outcome) ARRIVE
---------------------------------------------
1. simulation/generate_replicate.py builds ONE table per replication:
       X1 ... X12   covariates          -> used to FIT  (X)
       D            treatment 0/1       -> used to FIT  (treatment)
       Y            observed outcome    -> used to FIT  (outcome)
       e_X, CATE_true, mu0_X, mu1_X     -> NEVER used to fit (evaluation only)
2. simulation/fit_estimators.py cuts it into X = table[X1..X12] (DataFrame, in
   this column order), D = table["D"], Y = table["Y"], and calls
   DRLearnerEstimator.fit(X, D, Y).
3. fit() checks them and calls EconML as  DRLearner.fit(Y, D, X=X, W=None).
   NOTE THE ORDER: outcome first, then treatment.
4. Inside EconML, per cross-fitting fold:
       propensity model  <- X (12 columns, as a plain array) and D
       outcome model     <- [X, D] (13 columns) and Y
   then, on the held-out fold, the pseudo-outcome phi is built, and finally the
   final forest is fitted on (X, phi).
   EconML passes NUMPY ARRAYS, so column names are lost; that is why
   _to_dataframe() restores X1...X12 before the propensity model builds its terms.
5. predict_cate(X) calls EconML's effect(X); the result is compared with
   CATE_true in simulation/metrics.py.

OUR NAMES versus THE PAPER'S AND ECONML'S TERMS
-----------------------------------------------
Paper symbols are given from memory (the DR-Learner is usually credited to
Kennedy, 2020; EconML also cites Foster & Syrgkanis, 2019). Check before quoting.
  Our code / data      Paper / usual      EconML argument       Meaning
  -------------------  -----------------  --------------------  ---------------------
  X (X1...X12)         X                  X                     covariates
  D (column "D")       W or A             T                     treatment, 0/1
  Y (column "Y")       Y                  Y                     observed outcome
  _ScenarioPropensityClassifier   e(x)    model_propensity      P(D=1 | X): the part
                                                                that S02-S09 break
  regression_model     mu_d(x)            model_regression      E[Y | X, D=d]
  (computed inside)    phi_i              doubly robust outcome pseudo-outcome
  final_model          tau(x)             model_final           CATE model
  min_propensity       trimming           min_propensity        clip e(x) at 0.01/0.99
  predict_cate(X)      tau(x)             effect(X, T0=0, T1=1) final CATE estimate
  CATE_true (column)   tau(x), truth      (not passed in)       used only to evaluate

WHAT "self" MEANS IN THIS FILE
------------------------------
"self" is the particular object the method belongs to. When fit_estimators.py
runs  est = DRLearnerEstimator(scenario="S01"), then inside the methods
self.scenario is "S01" for that object. Values saved on self (self._model,
self._fitted ...) carry information from fit() to predict_cate(). Python
supplies "self" automatically when you call est.fit(...). A trailing underscore
(self.feature_names_) is the scikit-learn habit for "set during fit()".

HOW THIS FILE CONNECTS TO THE REST OF THE PROJECT
-------------------------------------------------
   simulation/run_monte_carlo.py   makes the data, draws fit_seed, calls tuning
              |
   simulation/fit_estimators.py    builds DRLearnerEstimator(...), calls
              |                    fit(X, D, Y) then predict_cate(X)
              v
   estimators/causal_ml/dr_learner.py        <-- THIS FILE
        |-- estimators/base.py               CATEEstimator interface
        |-- estimators/causal_ml/_ps_wrapper.py
        |        MisspecifiedPropensityModel, OutcomeForest, FEATURE_NAMES,
        |        PS_SCENARIOS
        '-- econml.dr.DRLearner               the algorithm
   Estimated CATE -> simulation/metrics.py (compared with CATE_true).

The true propensity score and true CATE are used only for evaluation, never as
training inputs to the DR-Learner.
"""

from pathlib import Path                  # built-in: file paths
import sys                                # built-in: Python import path
from typing import Optional, Sequence     # built-in: type hints only

import numpy as np     # built-in library: arrays and maths
import pandas as pd    # built-in library: tables (DataFrame)

# Built-in scikit-learn base classes: they make our adapter behave like a
# normal scikit-learn classifier (get_params / set_params, so EconML can
# clone() it for every fold).
from sklearn.base import BaseEstimator, ClassifierMixin
# Built-in random forest. NOT used directly in this file (the forest is used
# through OutcomeForest); the import can be removed.
from sklearn.ensemble import RandomForestRegressor
# Built-in scoring helper: log loss of the propensity model.
from sklearn.metrics import log_loss

# Built-in EconML class: the DR-Learner algorithm itself.
from econml.dr import DRLearner


# ============================================================
# PROJECT PATHS AND IMPORTS
# ============================================================

# Make the project root importable, so "estimators..." works whether this file
# is run directly or imported from simulation/fit_estimators.py.
# This file is:
# project_root/estimators/causal_ml/dr_learner.py   (so parents[2] = project_root)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# The imports below are OUR OWN classes / lists (not from a library):
#   CATEEstimator               common interface (fit, predict_cate)
#   FEATURE_NAMES               ["X1", ..., "X12"]
#   MisspecifiedPropensityModel scenario propensity model (logit/RF/SVM)
#   OutcomeForest               random forest that ignores X6 and X7
#   PS_SCENARIOS                PS terms for every scenario (S01-S09)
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

# Only the smoke test at the bottom of this file uses these two items. The
# Monte Carlo study gets its data from simulation/generate_replicate.py instead.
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

# EconML hands the nuisance models plain NumPy arrays, which have no column
# names. Our propensity model needs the names X1...X12 to find its terms
# (e.g. X1_X2), so this helper puts the names back (or keeps a DataFrame as it is).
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

# Why this adapter exists: EconML's model_propensity must be a scikit-learn
# CLASSIFIER (fit, predict_proba, classes_) that clone() can copy for every
# fold. It also receives arrays without column names. This class takes the
# arrays, restores the names, and hands them to OUR MisspecifiedPropensityModel.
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

        # EconML calls fit() once per cross-fitting fold with the TRAINING rows:
        #   X  covariates (X1-X12, as an array), y  treatment D (0/1).
        # Step 1: restore the column names X1...X12.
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

        # Step 2: decide which PS terms to use: the ones given explicitly, or
        # the terms of the scenario from PS_SCENARIOS (e.g. S02 omits X4).
        # (MisspecifiedPropensityModel would also find them from `scenario`;
        # passing them here makes the choice visible.)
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

        # Step 3: fit OUR propensity model on this fold. Its model class (logit,
        # random forest or SVM) is chosen from `scenario` inside the wrapper.
        # (C and max_iter matter only for the logit scenarios.)
        self.estimator_ = MisspecifiedPropensityModel(
            terms=list(selected_terms),
            feature_names=list(frame.columns),
            scenario=self.scenario,
            C=self.C,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )

        # Pass sample weights only if the existing wrapper supports them.
        # (EconML does not give sample weights in this study, so the plain
        # branch below is the one that runs.)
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

        # scikit-learn convention: the class labels, control first. EconML
        # uses this order to read the probability columns.
        self.classes_ = np.array([0, 1])

        return self

    # EconML calls predict_proba() on the HELD-OUT fold to get e(x). The
    # result must be [P(D=0), P(D=1)] per row; EconML then clips it at
    # [min_propensity, 1 - min_propensity] before dividing by it.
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

    # Required by the scikit-learn classifier interface; not used for the CATE.
    def predict(self, X):
        """Predict treatment assignment using a 0.5 threshold."""
        return (
            self.predict_proba(X)[:, 1] >= 0.5
        ).astype(int)

    # Negative log loss (higher is better). EconML can use it to report how well
    # the propensity model fitted on held-out data (nuisance_scores_propensity).
    def score(self, X, y):
        """Return negative log loss."""
        return -log_loss(
            np.asarray(y).ravel().astype(int),
            self.predict_proba(X),
            labels=[0, 1],
        )

    # Convenience for diagnostics: P(D=1 | X) only.
    def get_propensity_scores(self, X):
        """Return the estimated probability of treatment."""
        return self.predict_proba(X)[:, 1]


# ============================================================
# DR-LEARNER ESTIMATOR
# ============================================================

# Inherits OUR CATEEstimator interface, so fit_estimators.py can treat all six
# estimators in the same way. "self" = this estimator object; each self.x = x
# below saves a setting on it so other methods can read it later.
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

    name = "DR-Learner"   # label used in the results tables and plots

    # Settings. n_estimators / min_samples_leaf / max_features come from
    # tuning.py (passed in by fit_estimators.py); random_state is the
    # replication's fit_seed; cv is the number of cross-fitting folds.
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

        # Filled in by fit().
        self._model = None      # the EconML DRLearner
        self._fitted = False

    # Builds the three building blocks and the EconML DRLearner. Called at
    # the start of every fit(), so each replication starts with a fresh model.
    def _build_model(self):
        """Create the EconML DRLearner and its component models."""

        # EconML parameter `model_propensity`: e(x) = P(D=1 | X), the model
        # that the scenarios S02-S09 misspecify. It receives X1-X12 and builds
        # its own terms (so it CAN use X6 and X7).
        propensity_model = _ScenarioPropensityClassifier(
            scenario=self.scenario,
            terms=self.terms,
            feature_names=self.feature_names,
            C=self.C,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )

        # EconML parameter `model_regression`: E[Y | X, D].
        # EconML gives it X1-X12 PLUS the treatment column (13 columns).
        # OutcomeForest (OUR class: a built-in RandomForestRegressor wrapped to
        # ignore X6 and X7) drops columns X6 and X7 by position and keeps the
        # treatment column, so this forest uses X1-X5, X8-X12 and D.
        regression_model = OutcomeForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )

        # EconML parameter `model_final`: learns the pseudo-outcome phi as a
        # function of X; its prediction is the CATE. It receives X1-X12;
        # OutcomeForest drops X6 and X7, so it uses X1-X5 and X8-X12.
        final_model = OutcomeForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )

        # Keyword-only arguments (the docs signature starts with "*").
        #   min_propensity  clip e(x) to [0.01, 0.99] (EconML default: 1e-6)
        #   cv              cross-fitting folds (EconML default: 2; we use 5)
        #   mc_iters/mc_agg optional repeated cross-fitting (None = once)
        #   random_state    seed: the replication's fit_seed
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

        # --- Check the inputs before fitting ---------------------------
        # (np.asarray, np.isin, np.unique, np.isfinite are built-in numpy helpers.)
        # Column ORDER matters: OutcomeForest drops X6 and X7 by position.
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

        # A new model is built on every call.
        self._model = self._build_model()

        # Docs: fit(Y, T, *, X, W, ..., inference). Mapping of names: our X ->
        # EconML X, our D -> EconML T, our Y -> EconML Y. Outcome FIRST.
        # W=None: no extra controls (X6 and X7 reach the propensity model
        # through X). inference=None: no intervals.
        # This single built-in call does everything:
        #   1. splits the rows into cv folds (stratified by D);
        #   2. per fold: the propensity model and the outcome forest are fitted
        #      on the other folds;
        #   3. on the held-out fold: predicts e(x) (clipped) and mu_0, mu_1,
        #      and builds the doubly robust pseudo-outcome phi;
        #   4. fits the final forest on (X, phi).
        # Do not pass true PS, potential outcomes, or true CATE into fit().
        self._model.fit(
            Y,
            D,
            X=X_frame,
            W=None,
            inference=inference,
        )

        self._fitted = True
        # Remember the column names so predict_cate() can restore them.
        self.feature_names_ = list(X_frame.columns)

        return self

    # One estimated effect per row of X (these are compared with CATE_true in
    # simulation/metrics.py).
    def predict_cate(self, X):
        """Estimate the CATE for each row."""
        self._check_fitted()

        X_frame = _to_dataframe(X, self.feature_names_)

        # Built-in EconML effect(X): with the default T0=0, T1=1 this is the
        # effect of treatment versus control, predicted by the final forest.
        return np.asarray(
            self._model.effect(X_frame)
        ).ravel()

    # Same as predict_cate(); kept for the scikit-learn style name.
    def predict(self, X):
        """Alias for predict_cate()."""
        return self.predict_cate(X)

    # Stops predict_cate() from running before fit().
    def _check_fitted(self):
        if not self._fitted or self._model is None:
            raise RuntimeError(
                "Call fit() before requesting predictions."
            )


# ============================================================
# EXAMPLE: FIT ONE DATASET AND EVALUATE CATE
# ============================================================

# Stand-alone smoke test (python -m estimators.causal_ml.dr_learner). It is NOT
# part of the Monte Carlo study. It fits the DR-Learner once on the first saved
# example dataset and prints a few estimates.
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
    # NOTE: the saved datasets name this column "CATE_true" (capital letters),
    # but the line below looks for "cate_true", so this block never runs and
    # the "CATE_true is not in this dataset" message is printed instead.
    # (Also, PEHE as written equals RMSE.) Left unchanged here.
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