"""
simulation/tuning.py

Hyperparameter tuning inside every Monte Carlo replication.

What is tuned
-------------
The random forests used by all six estimators (the outcome models of AIPW and
the X-, R-, DR-Learner, and the outcome nuisance model and the forest itself
for Causal Forest and Double ML):

    n_estimators     : number of trees (100 or 300)
    min_samples_leaf : smallest allowed leaf (bigger = smoother)
    max_features     : share of covariates tried at each split

Note: more trees only lowers the forest's own noise, so cross-validation will
usually pick the largest value offered. To save time, remove "n_estimators"
from DEFAULT_GRID; the trees are then fixed at N_ESTIMATORS.

How
---
Once per replication, on that replication's dataset only:
  1. Grid search with 5-fold cross-validation (CV_FOLDS).
  2. Model: random forest predicting Y from the outcome covariates
     (X1-X5, X8-X12) and D. This is the outcome regression every estimator
     needs, so one common criterion is used for all estimators.
  3. Criterion: cross-validated mean squared error of Y.
  4. The best combination is then used by ALL six estimators in that replication.

Tuning never looks at the true CATE, and it does not depend on the
propensity-score scenario (the PS model is a logistic regression with no
tuning parameter). Same data, same tuned values for every estimator.

Random numbers: no new random stream. The fold split and the forests use the
replication's fit seed (already drawn from the single global generator), so
results are reproducible and the global stream is not touched.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, KFold

N_ESTIMATORS = 100
CV_FOLDS = 5

DEFAULT_GRID = {
    "n_estimators": [100, 300],
    "min_samples_leaf": [3, 10, 30],
    "max_features": [0.35, 0.7, 1.0],
}

# Used when tuning is switched off (the earlier fixed settings).
FIXED_PARAMS = {"n_estimators": 100, "min_samples_leaf": 10,
                "max_features": 1.0}


def tune_forest(X_outcome, D, Y, seed, grid=None, cv=CV_FOLDS,
                n_estimators=N_ESTIMATORS):
    """Return {'min_samples_leaf': .., 'max_features': ..} for this dataset."""
    grid = DEFAULT_GRID if grid is None else grid

    features = np.column_stack([
        np.asarray(X_outcome, dtype=float),
        np.asarray(D, dtype=float),
    ])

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
    search.fit(features, np.asarray(Y, dtype=float))

    best = search.best_params_
    return {
        "n_estimators": int(best.get("n_estimators", N_ESTIMATORS)),
        "min_samples_leaf": int(best["min_samples_leaf"]),
        "max_features": float(best["max_features"]),
    }
