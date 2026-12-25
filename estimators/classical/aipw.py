
"""
Augmented Inverse Probability Weighting (AIPW)
----------------------------------------------
Implements:
1. A conventional AIPW estimate of the average treatment effect (ATE).
2. An AIPW pseudo-outcome regression approach for CATE estimation.

Expected columns:
    D          : binary treatment indicator (0/1)
    Y          : observed outcome
    e_hat_oof  : estimated propensity score, preferably out-of-fold
    X1 ... X12 : covariates, or explicitly supplied covariate columns

The outcome regressions are cross-fitted. The supplied propensity scores
are used as provided, then clipped to reduce extreme weights.

Important:
- Do not use cate_true or the true propensity score as model features.
- Standard AIPW has a doubly robust ATE estimating equation.
- CATE estimates are obtained by regressing the AIPW pseudo-outcome on X.
- Confidence intervals and CI coverage are not calculated in this module.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold


def estimate_aipw(
    data: pd.DataFrame,
    covariate_cols: Optional[Sequence[str]] = None,
    treatment_col: str = "D",
    outcome_col: str = "Y",
    propensity_col: Optional[str] = None,
    clip: tuple[float, float] = (0.01, 0.99),
    n_splits: int = 5,
    random_state: int = 42,
    n_estimators: int = 200,
    min_samples_leaf: int = 10,
    max_features: float = 1.0,
    max_depth: Optional[int] = None,
    n_jobs: int = -1,
    new_data: Optional[pd.DataFrame] = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Estimate ATE and CATE using AIPW.

    AIPW pseudo-outcome:

        Gamma_i = mu1(X_i) - mu0(X_i)
                  + D_i / e(X_i) * (Y_i - mu1(X_i))
                  - (1-D_i) / (1-e(X_i)) * (Y_i - mu0(X_i))

    where mu1 and mu0 are cross-fitted outcome predictions.

    Parameters
    ----------
    data : pd.DataFrame
        Dataset containing treatment, outcome, estimated propensity score,
        and covariates.

    covariate_cols : sequence of str or None
        Covariates used for outcome models and CATE regression. If None,
        numeric columns named X1, X2, ..., X12 are selected.

    treatment_col : str
        Name of the binary treatment column.

    outcome_col : str
        Name of the observed outcome column.

    propensity_col : str or None
        Propensity score column. Defaults to e_hat_oof, or e_hat if the
        out-of-fold column is unavailable.

    clip : tuple
        Lower and upper propensity-score clipping limits.

    n_splits : int
        Number of folds for cross-fitting.

    random_state : int
        Random seed.

    n_estimators, min_samples_leaf, max_depth, n_jobs
        Random forest settings for outcome and CATE regression models.

    new_data : pd.DataFrame or None
        Optional held-out covariate rows. When supplied, a final CATE
        regression forest is fitted on the training pseudo-outcomes and
        used to predict CATE for these rows. Held-out rows are never used
        to fit any model.

    Returns
    -------
    results : pd.DataFrame
        Original rows plus:
            aipw_mu0_hat
            aipw_mu1_hat
            aipw_pseudo_outcome
            aipw_cate_hat

    summary : dict
        ATE estimate and diagnostics. If new_data is supplied, also
        contains "cate_hat_new", an array of held-out CATE predictions.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")

    if not 0 < clip[0] < clip[1] < 1:
        raise ValueError("clip must satisfy 0 < lower < upper < 1.")

    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")

    # Select propensity score column.
    if propensity_col is None:
        if "e_hat_oof" in data.columns:
            propensity_col = "e_hat_oof"
        elif "e_hat" in data.columns:
            propensity_col = "e_hat"
        else:
            raise ValueError(
                "No propensity-score column found. Expected 'e_hat_oof' "
                "or 'e_hat', or pass propensity_col explicitly."
            )

    required = [treatment_col, outcome_col, propensity_col]
    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    results = data.copy()

    treatment = pd.to_numeric(
        results[treatment_col], errors="coerce"
    ).to_numpy(dtype=float)

    outcome = pd.to_numeric(
        results[outcome_col], errors="coerce"
    ).to_numpy(dtype=float)

    propensity = pd.to_numeric(
        results[propensity_col], errors="coerce"
    ).to_numpy(dtype=float)

    # Validate treatment, outcome and propensity scores.
    valid = (
        np.isfinite(treatment)
        & np.isfinite(outcome)
        & np.isfinite(propensity)
        & np.isin(treatment, [0, 1])
        & (propensity >= 0)
        & (propensity <= 1)
    )

    # Select covariates.
    if covariate_cols is None:
        covariate_cols = [
            col for col in results.columns
            if (
                col.startswith("X")
                and col[1:].isdigit()
                and pd.api.types.is_numeric_dtype(results[col])
            )
        ]

    covariate_cols = list(covariate_cols)

    if not covariate_cols:
        raise ValueError(
            "No covariates were selected. Pass covariate_cols explicitly, "
            "for example ['X1', 'X2', ..., 'X12']."
        )

    missing_covariates = [
        col for col in covariate_cols if col not in results.columns
    ]

    if missing_covariates:
        raise ValueError(
            f"Missing covariate columns: {missing_covariates}"
        )

    if any(
        col in {"cate_true", "e_X", "e_true", "true_ps"}
        for col in covariate_cols
    ):
        raise ValueError(
            "True CATE and true propensity scores must not be used "
            "as model features."
        )

    X_all = results[covariate_cols].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=float)

    complete_X = np.isfinite(X_all).all(axis=1)
    valid_for_estimation = valid & complete_X

    positions = np.flatnonzero(valid_for_estimation)

    if len(positions) < 4:
        raise ValueError(
            "Too few valid observations for cross-fitted AIPW."
        )

    X = X_all[positions]
    d = treatment[positions].astype(int)
    y = outcome[positions]
    e = np.clip(propensity[positions], clip[0], clip[1])

    if len(np.unique(d)) != 2:
        raise ValueError("Both treatment groups must be represented.")

    # Every training fold must contain both treatment groups.
    actual_splits = min(n_splits, len(positions))

    if actual_splits < 2:
        raise ValueError("At least two folds are required.")

    kfold = KFold(
        n_splits=actual_splits,
        shuffle=True,
        random_state=random_state,
    )

    # Cross-fitted potential-outcome predictions.
    mu0 = np.full(len(positions), np.nan)
    mu1 = np.full(len(positions), np.nan)

    for fold, (train_idx, test_idx) in enumerate(kfold.split(X), start=1):
        train_d = d[train_idx]
        train_y = y[train_idx]
        train_X = X[train_idx]
        test_X = X[test_idx]

        treated_train = train_d == 1
        control_train = train_d == 0

        if not treated_train.any() or not control_train.any():
            raise ValueError(
                f"Fold {fold} training set lacks treated or control "
                "observations. Reduce n_splits or inspect treatment balance."
            )

        model_mu0 = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            max_depth=max_depth,
            random_state=random_state + fold,
            n_jobs=n_jobs,
        )

        model_mu1 = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            max_depth=max_depth,
            random_state=random_state + 1000 + fold,
            n_jobs=n_jobs,
        )

        model_mu0.fit(
            train_X[control_train],
            train_y[control_train],
        )

        model_mu1.fit(
            train_X[treated_train],
            train_y[treated_train],
        )

        mu0[test_idx] = model_mu0.predict(test_X)
        mu1[test_idx] = model_mu1.predict(test_X)

    if not np.isfinite(mu0).all() or not np.isfinite(mu1).all():
        raise RuntimeError(
            "Some cross-fitted outcome predictions are missing or non-finite."
        )

    # AIPW pseudo-outcome.
    pseudo_outcome = (
        mu1 - mu0
        + d * (y - mu1) / e
        - (1 - d) * (y - mu0) / (1 - e)
    )

    # Conventional AIPW ATE: average of the pseudo-outcome.
    ate_aipw = float(np.mean(pseudo_outcome))

    # Cross-fitted CATE regression: fit on pseudo-outcomes in training folds
    # and predict only held-out observations.
    cate_hat = np.full(len(positions), np.nan)

    for fold, (train_idx, test_idx) in enumerate(kfold.split(X), start=1):
        cate_model = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            max_depth=max_depth,
            random_state=random_state + 2000 + fold,
            n_jobs=n_jobs,
        )

        cate_model.fit(
            X[train_idx],
            pseudo_outcome[train_idx],
        )

        cate_hat[test_idx] = cate_model.predict(X[test_idx])

    # Optional held-out CATE predictions.
    # The held-out rows are never used in model fitting. A final CATE
    # forest is trained on the training sample's cross-fitted AIPW
    # pseudo-outcomes and predicts only the supplied new_data rows.
    cate_hat_new = None
    if new_data is not None:
        if not isinstance(new_data, pd.DataFrame):
            raise TypeError("new_data must be a pandas DataFrame.")

        missing_new = [
            col for col in covariate_cols if col not in new_data.columns
        ]
        if missing_new:
            raise ValueError(
                f"new_data is missing required covariates: {missing_new}"
            )

        X_new = new_data.loc[:, covariate_cols].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=float)

        if not np.isfinite(X_new).all():
            raise ValueError("new_data contains non-finite covariate values.")

        final_cate_model = RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            max_depth=max_depth,
            random_state=random_state + 3000,
            n_jobs=n_jobs,
        )
        final_cate_model.fit(X, pseudo_outcome)
        cate_hat_new = final_cate_model.predict(X_new).astype(float)

    # Map estimates back to the original row positions.
    mu0_all = np.full(len(results), np.nan)
    mu1_all = np.full(len(results), np.nan)
    pseudo_all = np.full(len(results), np.nan)
    cate_all = np.full(len(results), np.nan)

    mu0_all[positions] = mu0
    mu1_all[positions] = mu1
    pseudo_all[positions] = pseudo_outcome
    cate_all[positions] = cate_hat

    results["aipw_mu0_hat"] = mu0_all
    results["aipw_mu1_hat"] = mu1_all
    results["aipw_pseudo_outcome"] = pseudo_all
    results["aipw_cate_hat"] = cate_all

    weights = np.where(d == 1, 1.0 / e, 1.0 / (1.0 - e))

    summary = {
        "method": "AIPW",
        "propensity_column": propensity_col,
        "covariates": covariate_cols,
        "n_total": int(len(results)),
        "n_valid_for_estimation": int(len(positions)),
        "n_treated": int(np.sum(d == 1)),
        "n_control": int(np.sum(d == 0)),
        "ate_aipw": ate_aipw,
        "propensity_clip_lower": float(clip[0]),
        "propensity_clip_upper": float(clip[1]),
        "max_ipw_weight": float(np.max(weights)),
        "mean_ipw_weight": float(np.mean(weights)),
        "n_splits": int(actual_splits),
        "outcome_regressor": "RandomForestRegressor",
        "cate_regressor": "RandomForestRegressor",
    }

    if cate_hat_new is not None:
        summary["cate_hat_new"] = cate_hat_new

    return results, summary


if __name__ == "__main__":
    # Small reproducible smoke test.
    rng = np.random.default_rng(42)
    n = 400

    X1 = rng.normal(size=n)
    X2 = rng.normal(size=n)
    X3 = rng.normal(size=n)

    e = 1 / (1 + np.exp(-(-0.2 + 0.5 * X1 - 0.4 * X2)))
    D = rng.binomial(1, e)

    # Heterogeneous treatment effect: tau(X) = 1 + X1.
    tau = 1.0 + X1
    Y = 2.0 * X1 - X2 + D * tau + rng.normal(size=n)

    example = pd.DataFrame(
        {
            "X1": X1,
            "X2": X2,
            "X3": X3,
            "D": D,
            "Y": Y,
            "e_hat_oof": e,
            "cate_true": tau,
        }
    )

    estimates, diagnostics = estimate_aipw(
        example,
        covariate_cols=["X1", "X2", "X3"],
        propensity_col="e_hat_oof",
        n_splits=5,
    )

    print("AIPW diagnostics:")
    for key, value in diagnostics.items():
        print(f"{key}: {value}")

    print(
        estimates[
            [
                "aipw_mu0_hat",
                "aipw_mu1_hat",
                "aipw_pseudo_outcome",
                "aipw_cate_hat",
            ]
        ].head()
    )
