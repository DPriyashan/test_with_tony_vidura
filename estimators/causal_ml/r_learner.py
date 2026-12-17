"""
estimators/causal_ml/r_learner.py

R-Learner for Conditional Average Treatment Effect (CATE) estimation.

WHAT THE R-LEARNER DOES (Nie & Wager, 2021, "Quasi-oracle estimation of
heterogeneous treatment effects")
---------------------------------------------------------------------
1. NUISANCE MODELS, fitted with CROSS-FITTING (cv folds):
       m(x) = E[Y | X]        outcome model      (OutcomeForest)
       e(x) = P(D = 1 | X)    propensity model   (scenario model: logit/RF/SVM)
   Each person's m and e are predicted by models that did NOT see that person
   (the person's fold is held out).
2. RESIDUALS:
       Y~ = Y - m(x)          D~ = D - e(x)
3. FINAL STAGE: find tau(x) that makes  Y~  ~  tau(x) * D~  fit best,
   i.e. minimise the "R-loss"   sum_i ( Y~_i - tau(X_i) * D~_i )^2.
   Because our final model is a random forest (not a linear model), EconML
   uses the "weight trick": the forest is fitted to the pseudo-outcome
   Y~ / D~ with sample weight D~^2. (This is the same loss, rewritten so that
   an ordinary regression forest can minimise it.)
The propensity score is only a NUISANCE here: it is SUBTRACTED (D - e(x)), never
used as an inverse weight. A misspecified e(x) therefore changes D~ and so
the final estimate (scenarios S02-S09).

WHICH MODEL USES WHICH COVARIATES
---------------------------------
The learner is given the full covariate table X1, ..., X12.
  * Outcome model m(x) and final CATE model -> OutcomeForest, which DROPS X6
    and X7 (treatment-only), so they use X1-X5 and X8-X12.
  * Propensity model e(x) -> MisspecifiedPropensityModel, which builds its own
    terms for the scenario (it may use X6, X7 and interactions X1_X2, X3_X6).
The roles are fixed in the code (see _ps_wrapper.py); nothing is detected from
the data.

PROPENSITY-SCORE SCENARIOS
--------------------------
Defined per scenario in _ps_wrapper.PS_SCENARIOS (S01-S05, S06_1/2, S07,
S08_1/2, S09_*) and mirrored in misspecification/build_ps_scenarios.py. The model
class (logit / random forest / SVM) is chosen from the scenario ID inside
MisspecifiedPropensityModel. S01 uses:
   Main effects: X1, X2, X3, X4, X5, X6, X7
   Interactions: X1_X2, X3_X6

CROSS-FITTING
-------------
EconML's R-Learner cross-fitting is controlled by cv (5 folds in this study).
For each fold, the nuisance models are fitted on the other folds and predict
the held-out fold, so the residuals are out-of-sample.

HOW THIS FILE USES econml.dml._rlearner._RLearner  (EconML reference page)
-------------------------------------------------------------------------
Signature on the page (EconML 0.16.0; the project pins 0.17.0):
    _RLearner(*, discrete_outcome, discrete_treatment, treatment_featurizer,
              categories, cv, random_state, mc_iters=None, mc_agg='mean',
              allow_missing=False, use_ray=False, ray_remote_func_options=None)
    fit(Y, T, *, X=None, W=None, sample_weight=None, freq_weight=None,
        sample_var=None, groups=None, cache_values=False, inference=None)
    effect(X=None, *, T0=0, T1=1)

  discrete_outcome=False   we pass False: Y is continuous.
  discrete_treatment=True  we pass True: treatment is categorical (0/1).
  treatment_featurizer     None: the CATE is trained on T as it is.
  categories='auto'        the first (smaller) category is the control: 0.
  cv=5                     an integer = number of folds. For a discrete
                           treatment the page says StratifiedKFold is used (each
                           fold keeps the treated/control mix), with a random
                           shuffle; the split is made on concat[W, X] and T.
  random_state             seed for that shuffle: our replication fit_seed.
  mc_iters / mc_agg        "number of times to rerun the first stage models to
                           reduce the variance of the nuisances", aggregated by
                           mean or median. We leave mc_iters=None (run once).
  allow_missing, use_ray   left at their defaults (False): no missing values,
                           no parallel Ray cross-fitting.
  fit(Y, T, X=, W=)        outcome first, then treatment. X = features (our 12
                           columns). W = "controls": we pass W=None (the
                           treatment-only X6, X7 reach the propensity model
                           through X, and OutcomeForest removes them for the
                           outcome and final models).
  inference                the page says this estimator supports 'bootstrap'.
                           We pass None, so no intervals are produced.
  effect(X, T0=0, T1=1)    CATE of treated (1) versus control (0).
Attributes the page documents and this file uses: models_y and models_t
("a nested list ... number of sublists equals the number of Monte Carlo
iterations, each element corresponds to a cross-fitting fold and is the model
fitted for that training fold"), plus rlearner_model_final_, score_,
nuisance_scores_y / nuisance_scores_t and residuals_ (not used here).
The page's own example nuisance model has train(is_selecting, folds, X, W, Y,
sample_weight) and a best_model property; _ModelYWrapper and _ModelTWrapper
follow that interface. (The page's example also has best_score; ours do not,
and this has worked with econml 0.17.0 in the project's tests.)
References listed on the page: Nie & Wager (arXiv 2017; published 2021),
Foster & Syrgkanis (2019), Chernozhukov et al. (2017).

BUILT-IN (library) PARTS versus OUR OWN PARTS
---------------------------------------------
BUILT-IN, we only call or inherit them:
  econml.dml._rlearner._RLearner   the R-Learner algorithm (cross-fitting,
                                   residuals, final stage). PRIVATE class: its
                                   API may change between EconML versions.
  econml.dml.dml._FinalWrapper     built-in wrapper that applies the weight trick
                                   around our final forest. Also private.
  sklearn mean_squared_error, log_loss   scoring helpers.
  numpy (np), pandas (pd)          arrays and tables.
OUR OWN, written for this project:
  RLearnerEstimator   this class (fit / predict_cate wrapper)
  _ModelYWrapper      adapts OutcomeForest to EconML's nuisance-model interface
  _ModelTWrapper      adapts MisspecifiedPropensityModel to that interface
  OutcomeForest       NOT built-in: our class in _ps_wrapper.py = a built-in
                      RandomForestRegressor that drops X6 and X7 first
  MisspecifiedPropensityModel   NOT built-in: our class in _ps_wrapper.py
  CATEEstimator       our common interface (estimators/base.py)

HOW THE INPUTS (X, treatment, outcome) ARRIVE
---------------------------------------------
1. simulation/generate_replicate.py builds ONE table per replication:
       X1 ... X12   covariates          -> used to FIT  (X)
       D            treatment 0/1       -> used to FIT  (treatment)
       Y            observed outcome    -> used to FIT  (outcome)
       e_X, CATE_true, mu0_X, mu1_X     -> NEVER used to fit (evaluation only)
2. simulation/fit_estimators.py cuts it into X = table[X1..X12] (DataFrame, in
   this column order), D = table["D"], Y = table["Y"], and calls
   RLearnerEstimator.fit(X, D, Y).
3. fit() checks them and calls EconML as  _RLearner.fit(Y, D, X=X, W=None).
   NOTE THE ORDER: outcome first, then treatment.
4. EconML splits the rows into cv folds. For each fold it calls
       _ModelYWrapper.train(...)  on the training folds, then .predict(...) on
       the held-out fold   -> m(x)
       _ModelTWrapper.train(...) / .predict(...)  -> e(x)
   forms the residuals, and fits the final forest on (X, Y~/D~, weight D~^2).
5. predict_cate(X) calls EconML's effect(X, T0=0, T1=1); the result is
   compared with CATE_true in simulation/metrics.py.

OUR NAMES versus THE PAPER'S AND ECONML'S TERMS
-----------------------------------------------
Paper symbols are given from memory; check the paper before quoting.
  Our code / data     Paper          EconML                    Meaning
  ------------------  -------------  ------------------------  ---------------------
  X (X1...X12)        X              X                         covariates
  D (column "D")      W              T                         treatment, 0/1
  Y (column "Y")      Y              Y                         observed outcome
  _ModelYWrapper      m(x)           _gen_model_y()            E[Y | X]
  _ModelTWrapper      e(x)           _gen_model_t()            P(D=1 | X)
  Y - m(x)            Y~             Y_res                     outcome residual
  D - e(x)            D~             T_res                     treatment residual
  final OutcomeForest tau(x)         _gen_rlearner_model_final the CATE model
  predict_cate(X)     tau(x)         effect(X, T0=0, T1=1)     final CATE estimate
  CATE_true (column)  tau(x), truth  (not passed in)           used only to evaluate

WHAT "self" MEANS IN THIS FILE
------------------------------
"self" is the particular object the method belongs to. When fit_estimators.py
runs  est = RLearnerEstimator(scenario="S01"), then inside the methods
self.scenario is "S01" for that object. Values saved on self (self.cv,
self.model_ ...) carry information from one method to another. Python supplies
"self" automatically when you call est.fit(...). A trailing underscore
(self.model_) is the scikit-learn habit for "set during fit()".

HOW THIS FILE CONNECTS TO THE REST OF THE PROJECT
-------------------------------------------------
   simulation/run_monte_carlo.py   makes the data, draws fit_seed, calls tuning
              |
   simulation/fit_estimators.py    builds RLearnerEstimator(...), calls
              |                    fit(X, D, Y) then predict_cate(X)
              v
   estimators/causal_ml/r_learner.py        <-- THIS FILE
        |-- estimators/base.py              CATEEstimator interface
        |-- estimators/causal_ml/_ps_wrapper.py
        |        MisspecifiedPropensityModel, OutcomeForest, FEATURE_NAMES
        '-- econml _RLearner, _FinalWrapper   the algorithm
   Estimated CATE -> simulation/metrics.py (compared with CATE_true).

NOTE
----
This implementation uses EconML's private _RLearner API. Private APIs can
change between EconML versions (the project pins econml 0.17.0). Confidence
intervals are not requested in the simulation (fit() is called without
inference), so predict_cate_interval is not available in practice.
"""

from pathlib import Path
import sys

import numpy as np     # built-in library: arrays and maths
import pandas as pd    # built-in library: tables (DataFrame)

# Built-in scikit-learn random forest. NOT used directly in this file (the
# forest is used through OutcomeForest); the import can be removed.
from sklearn.ensemble import RandomForestRegressor
# Built-in scoring helpers: mean squared error (outcome model) and log loss
# (propensity model). They are used only in the score() methods below.
from sklearn.metrics import mean_squared_error, log_loss

# Make the project root importable, so "estimators..." works whether this file
# is run directly or imported from simulation/fit_estimators.py.
# This file is project_root/estimators/causal_ml/r_learner.py, so parents[2]
# is project_root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# The imports below are OUR OWN classes (not from a library):
#   CATEEstimator               common interface (fit, predict_cate)
#   MisspecifiedPropensityModel scenario propensity model (logit/RF/SVM)
#   OutcomeForest               random forest that ignores X6 and X7
#   FEATURE_NAMES               ["X1", ..., "X12"]
from estimators.base import CATEEstimator
from estimators.causal_ml._ps_wrapper import (
    MisspecifiedPropensityModel,
    OutcomeForest,
    FEATURE_NAMES,
)

# Built-in EconML classes. Both names start with "_": they are PRIVATE, so a
# different EconML version could rename or change them.
#   _RLearner      the R-Learner algorithm (cross-fitting, residuals, final stage)
#   _FinalWrapper  applies the "weight trick" around the final forest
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

# EconML does not take a scikit-learn model for the nuisance stage here. It
# expects objects with train(), predict() and score() methods (the interface
# below), so this small class adapts OutcomeForest to that interface.
# EconML builds a NEW one for every fold (see RLearnerEstimator._gen_model_y).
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
        # EconML calls train() once per cross-fitting fold, giving it ONLY the
        # rows of the training folds:
        #   X  covariates (all 12 columns, as numbers)
        #   W  extra controls (none in this study: W=None)
        #   Y  outcome of those rows
        # is_selecting, folds, groups are part of the required interface and
        # are not used here.
        # --- convert to plain arrays and check them (built-in numpy) ---
        X_array = np.asarray(X, dtype=float)
        Y_array = np.asarray(Y, dtype=float).ravel()

        if X_array.ndim != 2 or len(X_array) != len(Y_array):
            raise ValueError("Invalid X/Y dimensions for outcome model.")

        if not np.isfinite(X_array).all():
            raise ValueError("Outcome-model X contains non-finite values.")

        if not np.isfinite(Y_array).all():
            raise ValueError("Outcome-model Y contains non-finite values.")

        # OutcomeForest is OUR class: a built-in RandomForestRegressor that
        # receives the 12 columns and drops X6 and X7 itself. A new forest is
        # fitted for this fold.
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

    # The two properties below only exist so that different EconML versions can
    # find the fitted model: older ones look for ._model, newer ones for
    # .best_model. Both simply return this object.
    @property
    def _model(self):
        """Older EconML versions read this in models_y."""
        return self

    @property
    def best_model(self):
        """Newer EconML versions read this in models_y."""
        return self

    # EconML calls predict() on the HELD-OUT fold to get m(x) for people the
    # model did not train on (this is what cross-fitting means).
    def predict(self, X, W):
        if self.model_ is None:
            raise RuntimeError("Outcome nuisance model is not fitted.")

        return self.model_.predict(np.asarray(X, dtype=float))

    # score() returns a "higher is better" number; EconML can use it to report
    # how well the nuisance model fitted. Here: negative mean squared error.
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

# Same idea as _ModelYWrapper, but for the propensity model e(x) = P(D=1 | X).
# It adapts OUR MisspecifiedPropensityModel to EconML's train/predict/score
# interface. This is where the scenario (S01-S09) enters the R-Learner.
class _ModelTWrapper:
    """
    Fit the scenario-specific propensity model (logit, random forest or SVM,
    chosen from the scenario ID) within each training fold.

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

    # Safety check on the treatment passed in by EconML: only 0/1, and BOTH
    # groups must appear in the training folds (otherwise a classifier cannot
    # be fitted).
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
        # Called once per cross-fitting fold, with the TRAINING rows only:
        #   X  covariates, T  treatment (0/1), W unused (None).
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

        # A fresh propensity model is fitted on this nuisance-training fold.
        # MisspecifiedPropensityModel (OUR class) picks the scenario's terms
        # and model class from `scenario`; (C, max_iter) matter only for logit.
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

    # EconML calls predict() on the HELD-OUT fold. It needs e(x) = E[D | X],
    # i.e. the probability of treatment, as a column of shape (n, 1); the
    # residual is then D~ = D - e(x).
    def predict(self, X, W):
        """Return estimated E[D | X] as an (n, 1) array."""
        if self.model_ is None:
            raise RuntimeError("Propensity model is not fitted.")

        probabilities = self.model_.predict_ps(X)

        return np.asarray(probabilities, dtype=float).reshape(-1, 1)

    # Probabilities for both classes [control, treated]; used by diagnostics.
    def predict_proba(self, X):
        if self.model_ is None:
            raise RuntimeError("Propensity model is not fitted.")

        return self.model_.predict_proba(X)

    # score() = negative log loss (higher is better), computed on held-out data.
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

        # Keep probabilities away from exactly 0 and 1 so log loss is finite.
        # (Only used for scoring; predict() above is not clipped here.)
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

    # Same version-compatibility properties as in _ModelYWrapper.
    @property
    def _model(self):
        """Older EconML versions read this in models_t."""
        return self

    @property
    def best_model(self):
        """Newer EconML versions read this in models_t."""
        return self

    # Diagnostics: coefficients of the fitted propensity model (original
    # covariate scale). Only meaningful for logit scenarios; for RF/SVM
    # scenarios (S08, S09) the wrapper stores NaN.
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

# The class inherits from TWO parents:
#   CATEEstimator  OUR interface, so fit_estimators.py can treat all six
#                  estimators in the same way;
#   _RLearner      the built-in EconML algorithm; its methods (fit, effect,
#                  effect_interval, models_t ...) become methods of this class.
# "self" below is therefore both our estimator and an EconML R-Learner.
class RLearnerEstimator(CATEEstimator, _RLearner):
    """R-Learner with scenario-specific propensity estimation."""

    name = "R-Learner"   # label used in the results tables and plots

    # Settings. n_estimators / min_samples_leaf / max_features come from
    # tuning.py (passed in by fit_estimators.py); random_state is the
    # replication's fit_seed; cv is the number of cross-fitting folds.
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

        # Initialise the built-in EconML part. Arguments:
        #   discrete_outcome=False   Y is continuous
        #   discrete_treatment=True  D is binary (0/1), not continuous
        #   treatment_featurizer=None   use D as it is
        #   categories="auto"        control = smaller value (0), treated = 1
        #   cv                       number of cross-fitting folds (docs: for a
        #                            discrete treatment the folds are stratified
        #                            by D and shuffled)
        #   random_state             seed for the fold split (the fit_seed)
        #   mc_iters / mc_agg        optionally repeat the cross-fitting several
        #                            times and average (None = run it once)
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

    # --- Three "factory" methods that EconML calls to create fresh models ---
    # (EconML asks for a new nuisance model for every fold.)

    # Outcome model m(x) = E[Y | X].
    def _gen_model_y(self):
        return _ModelYWrapper(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
        )

    # Propensity model e(x) = P(D = 1 | X)  (the scenario model).
    def _gen_model_t(self):
        return _ModelTWrapper(
            terms=self.terms,
            scenario=self.scenario,
            feature_names=self.feature_names,
            random_state=self.random_state,
        )

    # Final CATE model tau(x): a forest (OutcomeForest, ignoring X6 and X7).
    def _gen_rlearner_model_final(self):
        final_model = OutcomeForest(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            n_jobs=1,
        )

        # _FinalWrapper is built-in EconML. use_weight_trick=True makes it fit
        # the forest to the pseudo-outcome Y~/D~ with weight D~^2 (same R-loss,
        # but solvable by an ordinary regression forest). The weights can be
        # passed on because OutcomeForest.fit accepts sample_weight.
        # fit_cate_intercept=False / featurizer=None: no extra intercept term
        # and no feature transformation.
        return _FinalWrapper(
            final_model,
            fit_cate_intercept=False,
            featurizer=None,
            use_weight_trick=True,
        )

    # --------------------------------------------------------
    # Input validation
    # --------------------------------------------------------

    # Checks X before use: DataFrame (or array turned into one), unique column
    # names, the exact X1...X12 order (OutcomeForest drops X6 and X7 BY
    # POSITION, so the order matters) and no missing or infinite values.
    # (The `fitting` argument is not used.)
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

    # Checks the treatment: no missing values, only 0/1, both groups present.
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

        # Mapping of names: our X -> EconML X, our D -> EconML T (paper: W),
        # our Y -> EconML Y. W=None means "no extra control variables".
        # This single built-in call does everything:
        #   1. splits the rows into cv folds;
        #   2. per fold: _ModelYWrapper and _ModelTWrapper are trained on the
        #      other folds and predict m(x) and e(x) for the held-out fold;
        #   3. residuals Y~ = Y - m(x), D~ = D - e(x);
        #   4. fits the final forest on (X, Y~/D~) with weight D~^2.
        # Docs: fit(Y, T, *, X, W, ..., inference=None). `inference` is None in
        # the simulation, so no intervals are produced (the page lists only
        # 'bootstrap' as a supported method for this estimator).
        # Only X, D, Y are used: the true PS and true CATE are never passed in.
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

    # One estimated effect per row of X.
    def predict_cate(self, X):
        self._check_fitted()
        X = self._prepare_X(X)

        # Built-in EconML effect(): effect of moving from control (T0=0) to
        # treated (T1=1), i.e. the CATE; it uses the final forest.
        prediction = np.asarray(
            self.effect(X, T0=0, T1=1),
            dtype=float,
        ).ravel()

        if not np.isfinite(prediction).all():
            raise ValueError("CATE predictions contain non-finite values.")

        return prediction

    # Needs inference to have been requested in fit(); the docs list only
    # 'bootstrap' for this estimator. The simulation calls fit() without it, so
    # this method is not used in the study.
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

    # Docs: models_t is "a nested list of instances of the model_t object".
    # EconML keeps the fitted nuisance models in self.models_t: a list with one
    # entry per cross-fitting repetition (mc_iters), each holding one fitted
    # _ModelTWrapper per fold. The methods below loop over them.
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