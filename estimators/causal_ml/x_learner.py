"""
estimators/causal_ml/x_learner.py

X-Learner for Conditional Average Treatment Effect (CATE) estimation.

WHAT THE X-LEARNER DOES (four stages, run inside EconML's XLearner)
-------------------------------------------------------------------
1. OUTCOME MODELS
   One forest is fitted on the CONTROL group only  -> mu_0(x)
   One forest is fitted on the TREATED group only  -> mu_1(x)

2. IMPUTED EFFECTS (each person's effect is guessed with the OTHER group's model)
   treated person :  D1_i = Y_i - mu_0(x_i)
   control person :  D0_i = mu_1(x_i) - Y_i

3. CATE MODELS
   A forest learns D1 from X on the treated  -> tau_1(x)
   A forest learns D0 from X on the controls -> tau_0(x)

4. COMBINE USING THE PROPENSITY SCORE e(x)
   tau(x) = e(x) * tau_0(x) + (1 - e(x)) * tau_1(x)
   The propensity score is only a WEIGHT here. This is the one place where
   a misspecified propensity model (scenarios S02-S09) affects this learner.

WHICH MODEL USES WHICH COVARIATES
---------------------------------
The learner receives the full table X1, ..., X12.
  * Outcome and CATE forests  -> OutcomeForest, which DROPS X6 and X7
                                 (they are treatment-only), so these forests
                                 use X1-X5 and X8-X12.
  * Propensity model          -> MisspecifiedPropensityModel, which picks its
                                 own terms for the scenario (it may use X6, X7
                                 and interactions such as X1_X2, X3_X6).
The roles are fixed in the code (see _ps_wrapper.py); nothing is detected
from the data.

PROPENSITY-SCORE SCENARIOS
--------------------------
Defined in _ps_wrapper.PS_SCENARIOS and mirrored in
misspecification/build_ps_scenarios.py (S01-S05, S06_1/2, S07, S08_1/2,
S09_*). The model class (logit / random forest / SVM) is chosen from the
scenario ID inside MisspecifiedPropensityModel, so this file does not need to
know which one is used. S01 uses:
   Main effects: X1, X2, X3, X4, X5, X6, X7
   Interactions: X1_X2, X3_X6

HOW THIS FILE USES econml.metalearners.XLearner  (EconML user-guide page)
-----------------------------------------------------------------------
Signature in the docs:
    XLearner(*, models, cate_models=None, propensity_model=LogisticRegression(),
             categories='auto', allow_missing=False)
    fit(Y, T, *, X, inference=None)
    effect(X=None, *, T0=0, T1=1)

  models            outcome estimators for control and treated units. The docs
                    allow ONE estimator for all arms or a list with one per arm.
                    We pass ONE OutcomeForest; EconML copies it for each arm
                    (so mu_0 and mu_1 use identical forest settings).
  cate_models       estimators for the pseudo-effects (tau_0, tau_1). Same
                    rule. If None, EconML would reuse `models`; we pass a
                    separate OutcomeForest to make that explicit.
  propensity_model  must implement fit and predict_proba, and fit must accept
                    X and a flat T of shape (n,). Our MisspecifiedPropensityModel
                    has both, so any scenario model (logit/RF/SVM) fits here.
  categories        left at 'auto': with T in {0, 1}, 0 (the smaller value)
                    is the control and 1 the treatment.
  allow_missing     left at False: our data have no missing values.
  fit(Y, T, X=...)  note the ORDER: outcome first, then treatment. X is a
                    keyword argument and is required. Only binary T is accepted.
  inference         the docs list only 'bootstrap' for this estimator. We do
                    not use it, which is why predict_cate_interval returns NaN.
  effect(X)         with the defaults T0=0, T1=1 this is the CATE of treated
                    versus control, i.e. what the study evaluates.
The pages quoted are for EconML 0.16.0; the project pins 0.17.0. These
parameters are the ones our code relies on; re-check the page if you upgrade.

BUILT-IN (library) PARTS versus OUR OWN PARTS
---------------------------------------------
BUILT-IN, we only call them:
  econml.metalearners.XLearner   the X-Learner algorithm itself. Only three
                                 calls are used: XLearner(...), .fit(...),
                                 .effect(...).
  sklearn RandomForestRegressor  the random forest. We do not call it here; it
                                 lives inside OutcomeForest (_ps_wrapper.py).
                                 (The import of it in this file is not used.)
  numpy (np) and pandas (pd)     array and table helpers: np.asarray,
                                 np.isin, np.unique, np.isfinite, np.full,
                                 pd.isna, pd.DataFrame, pd.Series.
OUR OWN, written for this project:
  XLearnerEstimator              this class (fit / predict_cate wrapper).
  OutcomeForest                  NOT built-in. It is our class in
                                 _ps_wrapper.py: a RandomForestRegressor (built-in)
                                 plus a filter that drops X6 and X7. EconML only
                                 sees it as an ordinary model with fit/predict.
  MisspecifiedPropensityModel    NOT built-in. Our class in _ps_wrapper.py:
                                 builds the scenario's terms and fits a logit,
                                 random-forest or SVM propensity model (the
                                 fitting itself uses built-in sklearn classes).
  CATEEstimator                  our common interface in estimators/base.py.

HOW THE INPUTS (X, treatment, outcome) ARRIVE
---------------------------------------------
1. Data Generation/covariates.py draws the covariates X1...X12;
   generate_treatment.py draws the treatment; generate_outcome.py draws the
   outcome. simulation/generate_replicate.py puts them in ONE table per
   replication with these columns:
       X1 ... X12   covariates                     -> used to FIT  (X)
       D            treatment, 0 = control, 1 = treated -> used to FIT  (treatment)
       Y            observed outcome                -> used to FIT  (outcome)
       e_X          true propensity score           -> NEVER used to fit
       CATE_true    true effect                     -> NEVER used to fit
       mu0_X, mu1_X true potential-outcome means    -> NEVER used to fit
   The last four are kept only for evaluation (simulation/metrics.py).
2. simulation/fit_estimators.py cuts the table into
       X = table[X1 ... X12]   (DataFrame, columns in this exact order)
       D = table["D"]
       Y = table["Y"]
   and calls  XLearnerEstimator.fit(X, D, Y).
3. fit() checks them, then calls EconML as  XLearner.fit(Y, D, X=X).
   NOTE THE ORDER: EconML takes the outcome first, then the treatment.
4. EconML splits the rows by treatment and gives the pieces to the models:
       controls (D = 0): X[D==0], Y[D==0]  -> outcome forest -> mu_0(x)
       treated  (D = 1): X[D==1], Y[D==1]  -> outcome forest -> mu_1(x)
       imputed effects, with X of the same rows -> CATE forests -> tau_0, tau_1
       all rows: X and D                   -> propensity model -> e(x)
5. predict_cate(X) is later called with the same 12-column table; the result
   (one estimated effect per row) is compared with CATE_true.

OUR NAMES versus THE PAPER'S AND ECONML'S TERMS
-----------------------------------------------
Paper = Kunzel, Sekhon, Bickel & Yu (2019), "Metalearners for estimating
heterogeneous treatment effects using machine learning" (PNAS). Please check
the paper's exact notation before quoting it; the paper's symbols below are
given from memory.

  Our code / data      Paper             EconML argument      Meaning
  -------------------  ----------------  -------------------  -------------------------
  X (X1...X12)         X                 X                    covariates
  D (column "D")       W                 T                    treatment, 0/1
  Y (column "Y")       Y                 Y                    observed outcome
  outcome_model        mu_0, mu_1        models=              outcome model per arm
                       (stage 1)
  (computed inside)    D1 = Y - mu_0(x)  (internal)           imputed effects; treated
                       D0 = mu_1(x) - Y                       and control respectively
  cate_model           tau_1, tau_0      cate_models=         models of the imputed
                       (stage 2)                              effects
  propensity_model     e(x), used as     propensity_model=    P(treated | x); the part
                       the weight g(x)                        that scenarios S02-S09
                       (stage 3)                              misspecify
  predict_cate(X)      tau(x)            effect(X, T0=0,      final CATE estimate
                                         T1=1)
  CATE_true (column)   tau(x), truth     (not passed in)      used only to evaluate

WHAT OutcomeForest IS (defined in _ps_wrapper.py, imported above)
-----------------------------------------------------------------
WHAT: our own class that wraps a built-in scikit-learn RandomForestRegressor.
WHY:  EconML's XLearner gives the SAME X table (X1-X12) to the outcome forests,
      the CATE forests and the propensity model, and has no separate argument
      for variables that only some models may see. In this study X6 and X7 are
      treatment-only: the propensity model may use them, but the outcome and
      CATE forests must not. A plain RandomForestRegressor would use all 12
      columns, and removing X6/X7 from the shared table would also take them
      away from the propensity model (S01 would stop being correctly specified).
HOW:  OutcomeForest.fit(X, y)
        1. receives all 12 columns;
        2. drops the columns at positions 5 and 6 (X6 and X7, because the
           table order is X1...X12);
        3. fits a RandomForestRegressor on the remaining 10 columns
           (X1-X5 and X8-X12).
      OutcomeForest.predict(X) does the same drop, then predicts.
      It follows the scikit-learn rules (fit, predict, get_params), so EconML
      can copy it for each treatment arm and call it like any normal model.
SETTINGS: n_estimators, min_samples_leaf, max_features and random_state are
      passed straight to the forest. The first three come from tuning.py (via
      fit_estimators.py); random_state is the replication's fit_seed.
      n_jobs=1 means one CPU core per forest.
ROLES ARE FIXED IN THE CODE: the X6/X7 positions come from the lists in
      _ps_wrapper.py (TREATMENT_ONLY_FEATURES). Nothing is detected from the
      data; if the data design changed, that list would have to be edited.
WHERE IT IS USED IN THIS FILE: _build_model() creates two of them,
      outcome_model (stage 1, mu_0 and mu_1) and cate_model (stage 3,
      tau_0 and tau_1).

WHAT "self" MEANS IN THIS FILE
------------------------------
"self" is the particular XLearnerEstimator object being used. When
fit_estimators.py runs  est = XLearnerEstimator(scenario="S01"), then inside
the methods self.scenario is "S01" for that object. Values saved on self
(self.model, self.is_fitted_) are how fit() passes information to
predict_cate(). Python supplies "self" automatically when you call est.fit(...);
you never type it at the call. A trailing underscore (self.is_fitted_) is the
scikit-learn habit for "set during fit()".

HOW THIS FILE CONNECTS TO THE REST OF THE PROJECT
-------------------------------------------------
   simulation/run_monte_carlo.py   makes the data, draws fit_seed, calls tuning
              |
   simulation/fit_estimators.py    builds XLearnerEstimator(...) and calls
              |                    fit(X, D, Y) then predict_cate(X)
              v
   estimators/causal_ml/x_learner.py        <-- THIS FILE
        |-- estimators/base.py              CATEEstimator (fit / predict_cate interface)
        |-- estimators/causal_ml/_ps_wrapper.py
        |        MisspecifiedPropensityModel, OutcomeForest, FEATURE_NAMES
        '-- econml.metalearners.XLearner    does the four stages above
   Estimated CATE goes back to simulation/metrics.py, which compares it with the
   true CATE (CATE_true) to give absolute bias, RMSE, etc.

ESTIMATION INPUTS
-----------------
Only the observed X, treatment D and outcome Y are used to fit. The true CATE
and the true propensity score are never passed in; they are used later, only
to evaluate the result.

NOTE
----
This wrapper does not implement five-fold cross-fitting itself.
Confidence intervals are not implemented in this class.
"""

# ============================================================
# 1. IMPORTS
# ============================================================

from pathlib import Path
import sys

import numpy as np     # built-in library: arrays and maths
import pandas as pd    # built-in library: tables (DataFrame)

# Built-in scikit-learn random forest. NOT used directly in this file (the
# forest is used through OutcomeForest below); the import can be removed.
from sklearn.ensemble import RandomForestRegressor
# Built-in EconML class: the X-Learner algorithm itself.
from econml.metalearners import XLearner   # runs the four X-Learner stages

# Make the project root importable, so "estimators..." works whether this file
# is run directly or imported from simulation/fit_estimators.py.
# This file is project_root/estimators/causal_ml/x_learner.py, so parents[2]
# is project_root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# The three imports below are OUR OWN classes (not from a library).
# CATEEstimator: the common interface (fit, predict_cate) shared by all six
# estimators, so simulation/fit_estimators.py can treat them the same way.
from estimators.base import CATEEstimator

# From _ps_wrapper.py:
#   MisspecifiedPropensityModel : propensity model whose terms and model class
#                                 (logit / rf / svm) depend on the scenario ID.
#   OutcomeForest               : random forest that ignores X6 and X7.
#   FEATURE_NAMES               : ["X1", ..., "X12"].
from estimators.causal_ml._ps_wrapper import (
    MisspecifiedPropensityModel,
    OutcomeForest,
    FEATURE_NAMES,
)


# ============================================================
# 2. THE ESTIMATOR CLASS
# ============================================================

class XLearnerEstimator(CATEEstimator):
    """X-Learner with scenario-specific propensity-score estimation."""

    name = "X-Learner"   # label used in the results tables and plots

    # --------------------------------------------------------
    # 2a. Settings
    # --------------------------------------------------------
    # "self" = this estimator object; each line self.x = x saves a setting on it
    # so that the other methods (fit, predict_cate, ...) can read it later.
    def __init__(
        self,
        terms=None,            # exact PS terms; None = use the scenario's terms
        scenario="S01",        # PS scenario ID (S01 = correctly specified)
        feature_names=None,    # column names expected in X (default X1-X12)
        n_estimators=100,      # forest settings: these come from tuning.py
        min_samples_leaf=10,   #   (fit_estimators.py passes the tuned values)
        max_features=1.0,
        random_state=42,       # in the study: the replication's fit_seed
    ):
        # Store the settings unchanged.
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

        # Filled in by fit().
        self.model = None                # the EconML XLearner
        self.is_fitted_ = False
        self.propensity_model_ = None    # kept for the PS diagnostics below

    # --------------------------------------------------------
    # 2b. Build the three building blocks and the X-Learner
    # --------------------------------------------------------
    def _build_model(self):
        """Construct the outcome, CATE, and propensity models."""

        # EconML parameter `models` (docs: "outcome estimators for both control
        # units and treatment units"). One estimator is given; EconML makes a
        # copy per arm.
        # OutcomeForest is OUR class (not built-in): a built-in
        # RandomForestRegressor wrapped so that it ignores X6 and X7.
        # (Full explanation in the header: "WHAT OutcomeForest IS".)
        # It receives all 12 columns and removes X6 and X7 itself.
        # Stage 1: outcome forest (used for mu_0 and mu_1).
        # OutcomeForest drops X6 and X7 by column position, so the forest
        # sees X1-X5 and X8-X12 only.
        outcome_model = OutcomeForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )

        # EconML parameter `cate_models` (docs: "estimator for pseudo-treatment
        # effects on control and treatments").
        # Stage 3: CATE forest (used for tau_0 and tau_1). Same type of
        # forest, so it also ignores X6 and X7.
        cate_model = OutcomeForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )

        # EconML parameter `propensity_model` (docs: must implement fit and
        # predict_proba; fit must accept X and T of shape (n,)).
        # MisspecifiedPropensityModel is OUR class (not built-in); inside, it
        # uses built-in scikit-learn models (LogisticRegression, random forest
        # or SVC, chosen by the scenario ID).
        # Stage 4: propensity model e(x). It receives the full X1-X12 table
        # and builds its own terms for the scenario (this is where the
        # misspecification happens). It is NOT wrapped in OutcomeForest, so
        # it can use X6 and X7.
        propensity_model = MisspecifiedPropensityModel(
            terms=self.terms,
            feature_names=self.feature_names,
            scenario=self.scenario,
            random_state=self.random_state,
        )

        # Keyword-only arguments (the docs signature starts with "*").
        # EconML's XLearner clones the models above for each treatment group
        # and runs stages 1-4. The propensity model is returned as well so
        # the diagnostics below can use it.
        return XLearner(
            models=outcome_model,
            cate_models=cate_model,
            propensity_model=propensity_model,
        ), propensity_model

    # --------------------------------------------------------
    # 2c. Fit
    # --------------------------------------------------------
    def fit(self, X, D, Y, ps=None):
        """
        Fit the X-Learner.

        Parameters
        ----------
        X : pandas.DataFrame
            Full covariate matrix X1,...,X12 (from the replicate dataset).
        D : array-like
            Binary treatment indicator (0/1).
        Y : array-like
            Observed outcome.
        ps : optional
            Retained for compatibility with the other estimators (AIPW takes
            a propensity score). Not used: this estimator fits its own
            scenario-specific propensity model.
        """

        # --- Check the inputs before fitting ---------------------------
        # (isinstance, np.asarray, np.isin, np.unique, np.isfinite, pd.isna are
        # built-in Python / numpy / pandas helpers.)
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        if not X.columns.is_unique:
            raise ValueError("X contains duplicate column names.")

        # Column ORDER matters: OutcomeForest drops X6 and X7 by position.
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

        # --- Fit -------------------------------------------------------
        # Mapping of names: our X -> EconML X, our D -> EconML T (paper: W),
        # our Y -> EconML Y. See "OUR NAMES versus THE PAPER'S ..." in the header.
        # A new model is built on every call, so each replication starts fresh.
        self.model, self.propensity_model_ = self._build_model()

        # Docs: fit(Y, T, *, X, inference=None). Outcome first, then treatment,
        # X as keyword. No `inference` is requested (only 'bootstrap' exists
        # for this estimator), so no confidence intervals are produced.
        # EconML runs all four stages here: it fits the outcome forests on
        # controls and treated, builds the imputed effects, fits the CATE
        # forests, and fits the propensity model. Only X, D, Y are used.
        self.model.fit(Y, D.astype(int), X=X)   # <- built-in EconML XLearner.fit

        # EconML may clone the propensity model, leaving our copy unfitted.
        # If so, fit our copy too, so the diagnostics below can use it.
        if not hasattr(self.propensity_model_, "model_"):
            self.propensity_model_.fit(X, D.astype(int))

        self.is_fitted_ = True
        return self

    # --------------------------------------------------------
    # 2d. Predict the CATE
    # --------------------------------------------------------
    def predict_cate(self, X):
        """Estimate the CATE for each row in X (one number per person)."""

        self._check_fitted()
        self._validate_prediction_X(X)

        # Docs: effect(X, T0=0, T1=1) = effect of moving from control (0) to
        # treated (1) for each row of X, i.e. the CATE.
        # EconML combines tau_0, tau_1 and e(x) as in stage 4.
        # self.model.effect is the built-in EconML XLearner.effect.
        estimates = np.asarray(
            self.model.effect(X), dtype=float
        ).reshape(-1)

        if not np.isfinite(estimates).all():
            raise ValueError("CATE predictions contain non-finite values.")

        # These estimates are compared with the true CATE in simulation/metrics.py.
        return estimates

    # --------------------------------------------------------
    # 2e. Propensity-score diagnostics (not needed for the CATE itself)
    # --------------------------------------------------------
    def get_propensity_scores(self, X):
        """Return estimated P(D=1 | X) for each observation."""

        self._check_fitted()
        self._validate_prediction_X(X)

        # predict_ps is a method of OUR MisspecifiedPropensityModel.
        return self.propensity_model_.predict_ps(X).copy()

    def get_propensity_coefficients(self):
        """Return fitted Logistic Regression coefficients by term.

        Only available for logit scenarios. For RF/SVM propensity scenarios
        (S08, S09) the wrapper has no coefficients (they are NaN).
        """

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

        NaN arrays are returned to preserve the common estimator interface.
        """
        self._check_fitted()
        self._validate_prediction_X(X)

        n = len(X)
        return np.full(n, np.nan), np.full(n, np.nan)

    # --------------------------------------------------------
    # 2f. Helper checks
    # --------------------------------------------------------
    def _validate_prediction_X(self, X):
        """Prediction data must look like the training data."""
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
