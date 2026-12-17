"""
simulation/tuning.py

Hyperparameter grid and per-dataset tuning function for the forests.

WHERE TO SAVE: <project>/simulation/tuning.py

TWO WAYS THE GRID IS USED
  A. Pilot (recommended): simulation/pilot_tuning.py scores DEFAULT_GRID on many
     separate pilot datasets and saves one winner per design cell.
  B. Inside every replication: run_monte_carlo.py calls tune_forest() when
     TUNE_HYPERPARAMETERS = True (about 36 fits x 5 folds per replication, slow).

What is tuned
-------------
The random forests used by all six estimators (the outcome models of AIPW and
the X-, R-, DR-Learner, and the outcome nuisance model and the forest itself
for Causal Forest and Double ML):

    min_samples_leaf : smallest allowed leaf (bigger = smoother)
    max_features     : share of covariates tried at each split
    n_estimators     : number of trees (10, 50, 100, 200)

More trees only lower the forest's own noise, so cross-validation tends to
prefer the largest value; the pilot's tie rule then picks the smaller forest
when the gain is under 1%. To fix the trees again, delete "n_estimators" from
DEFAULT_GRID (N_ESTIMATORS = 100 is then used).

How tune_forest() works (one dataset)
-------------------------------------
On the dataset it is given:
  1. Grid search with 5-fold cross-validation (CV_FOLDS).
  2. Model: random forest predicting Y from the outcome covariates
     (X1-X5, X8-X12) and D. This is the outcome regression every estimator
     needs, so one common criterion is used for all estimators.
  3. Criterion: cross-validated mean squared error of Y.
  4. The best combination is then used by ALL six estimators.

Tuning never looks at the true CATE, and it does not depend on the
propensity-score scenario: the PS models (logistic, random forest, SVM) are
NOT tuned and keep fixed settings. Same data, same tuned values for every
estimator.

Random numbers: no new random stream. The fold split and the forests use the
dataset's fit seed (already drawn from the single global generator), so
results are reproducible and the global stream is not touched.

CONNECTIONS
  imported by  simulation/run_monte_carlo.py  (tune_forest, FIXED_PARAMS, DEFAULT_GRID)
               simulation/pilot_tuning.py     (DEFAULT_GRID, CV_FOLDS, N_ESTIMATORS)
  result goes to simulation/fit_estimators.py (forest_params for all six estimators)
"""

# ----------------------------------------------------------------------------
# IMPORTS
# ----------------------------------------------------------------------------
import numpy as np                                    # arrays for the feature matrix
from sklearn.ensemble import RandomForestRegressor    # the model being tuned
from sklearn.model_selection import GridSearchCV, KFold  # grid search + CV folds

# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
# Trees used when "n_estimators" is NOT part of the grid (and by FIXED_PARAMS).
N_ESTIMATORS = 100

# Number of cross-validation folds used to score each setting.
CV_FOLDS = 5

# The grid of settings to try. Every combination is scored:
# 4 (trees) x 3 (leaf size) x 3 (features per split) = 36 combinations.
# Tuning the trees multiplies the tuning time by about 4, so the full grid is
# meant for the pilot (simulation/pilot_tuning.py), not for every replication.
DEFAULT_GRID = {
    "n_estimators": [10, 50, 100, 200],      # more trees = less forest noise, slower
    "min_samples_leaf": [3, 10, 30],         # bigger = smoother, less overfitting
    "max_features": [0.35, 0.7, 1.0],        # share of covariates tried per split
}

# Used when tuning is switched off and no pilot file is used (earlier fixed values).
FIXED_PARAMS = {"n_estimators": 100, "min_samples_leaf": 10,
                "max_features": 1.0}


def tune_forest(X_outcome, D, Y, seed, grid=None, cv=CV_FOLDS,
                n_estimators=N_ESTIMATORS):
    """Return the best forest settings for ONE dataset.

    Used by run_monte_carlo.py when TUNE_HYPERPARAMETERS = True (tuning inside
    every replication). The pilot (pilot_tuning.py) scores the same grid but
    averages over many datasets instead.

    Returns {'n_estimators', 'min_samples_leaf', 'max_features'}.
    """
    # STEP 1. Choose the grid: the default one unless the caller gives another.
    # Purpose: lets tests or sensitivity runs use a smaller or different grid.
    grid = DEFAULT_GRID if grid is None else grid

    # STEP 2. Build the feature matrix: outcome covariates plus the treatment D.
    # Purpose: this is exactly what the outcome regression of every estimator
    # sees, so one common criterion is used for all six estimators.
    features = np.column_stack([
        np.asarray(X_outcome, dtype=float),
        np.asarray(D, dtype=float),
    ])

    # STEP 3. Set up the grid search.
    #  - model: random forest predicting Y (the outcome).
    #  - scoring: negative mean squared error (sklearn maximises, so the sign
    #    is flipped; the best setting has the smallest squared error).
    #  - cv: 5 shuffled folds; the same seed gives the same folds every time.
    #  - n_jobs=1: the runner already parallelises across replications.
    #  - refit=False: we only need the winning settings, not a final model.
    search = GridSearchCV(
        RandomForestRegressor(
            n_estimators=n_estimators, random_state=seed, n_jobs=1
        ),
        param_grid=grid,
        scoring="neg_mean_squared_error",
        cv=KFold(n_splits=cv, shuffle=True, random_state=seed),
        n_jobs=1,
        refit=False,
    )

    # STEP 4. Score every combination with 5-fold cross-validation.
    # Purpose: estimate how well each setting predicts people it was not
    # trained on. The true CATE is never used.
    search.fit(features, np.asarray(Y, dtype=float))

    # STEP 5. Return the winning combination in the form the estimators expect.
    # If trees were not in the grid, fall back to N_ESTIMATORS.
    best = search.best_params_
    return {
        "n_estimators": int(best.get("n_estimators", N_ESTIMATORS)),
        "min_samples_leaf": int(best["min_samples_leaf"]),
        "max_features": float(best["max_features"]),
    }
