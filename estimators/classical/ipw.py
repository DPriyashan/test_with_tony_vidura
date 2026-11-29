
"""
Inverse Probability Weighting (IPW)
===================================

Purpose
-------
Estimate the Conditional Average Treatment Effect (CATE) using
Inverse Probability Weighting (IPW).

The propensity scores must be estimated externally using the
required propensity-score specification, such as S01, S02, ..., S22.

The CATE model uses all supplied covariates, X1, ..., X12.

Expected inputs
---------------
X : pandas.DataFrame or array-like
    Covariates used for CATE estimation.

D : array-like
    Binary treatment indicator (0 = control, 1 = treated).

Y : array-like
    Observed outcome.

ps : array-like
    Estimated propensity scores P(D = 1 | X).
    Prefer out-of-fold propensity scores for the simulation.

Output
------
predict_cate(X) returns individual CATE estimates.

IPW pseudo-outcome:
    phi_i = D_i * Y_i / e_i
            - (1-D_i) * Y_i / (1-e_i)

This pseudo-outcome targets the CATE under appropriate
identification assumptions. Its conditional expectation given X
equals the CATE when the propensity score is correctly specified
and the usual causal assumptions hold.

Important
---------
This estimator does not estimate propensity scores internally.
Pass the scores estimated under the scenario being evaluated.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor
from sklearn.utils.validation import check_is_fitted

class IPWEstimator(BaseEstimator):
    """IPW-based CATE estimator."""

    def __init__(
        self,
        clip: tuple[float, float] = (0.01, 0.99),
        n_estimators: int = 200,
        min_samples_leaf: int = 10,
        max_depth: int | None = None,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        if not (
            0 < clip[0] < clip[1] < 1
        ):
            raise ValueError(
                "clip must satisfy 0 < lower < upper < 1."
            )

        if n_estimators < 1:
            raise ValueError("n_estimators must be positive.")

        if min_samples_leaf < 1:
            raise ValueError("min_samples_leaf must be positive.")

        self.clip = clip
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.random_state = random_state
        self.n_jobs = n_jobs

    @staticmethod
    def _as_vector(values, name: str) -> np.ndarray:
        """Convert an input into a finite one-dimensional array."""

        array = np.asarray(values, dtype=float)

        if array.ndim == 2 and array.shape[1] == 1:
            array = array.ravel()

        if array.ndim != 1:
            raise ValueError(
                f"{name} must be a one-dimensional vector."
            )

        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"{name} contains NaN or infinite values."
            )

        return array

    @staticmethod
    def _as_dataframe(X) -> pd.DataFrame:
        """Convert covariates to a numeric DataFrame."""

        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            array = np.asarray(X)

            if array.ndim != 2:
                raise ValueError(
                    "X must be a two-dimensional array or DataFrame."
                )

            frame = pd.DataFrame(
                array,
                columns=[
                    f"X{i + 1}" for i in range(array.shape[1])
                ],
            )

        if frame.empty:
            raise ValueError("X must not be empty.")

        if not frame.columns.is_unique:
            raise ValueError("X must have unique column names.")

        try:
            frame = frame.astype(float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "All columns in X must be numeric."
            ) from exc

        if not np.isfinite(frame.to_numpy()).all():
            raise ValueError(
                "X contains NaN or infinite values."
            )

        return frame

    def fit(self, X, D, Y, ps=None):
        """
        Fit the IPW CATE model.

        Parameters
        ----------
        X : DataFrame or array-like
            Covariates used by the CATE regression.

        D : array-like
            Binary treatment indicator.

        Y : array-like
            Observed outcome.

        ps : array-like
            Externally estimated propensity scores. For compatibility
            with other project estimators, this argument is named ps.
        """

        if ps is None:
            raise ValueError(
                "Propensity scores must be supplied through ps. "
                "Estimate them using the selected misspecification "
                "scenario before fitting IPWEstimator."
            )

        X_frame = self._as_dataframe(X)
        D_array = self._as_vector(D, "D")
        Y_array = self._as_vector(Y, "Y")
        ps_array = self._as_vector(ps, "ps")

        n = len(X_frame)

        if not (
            len(D_array) == len(Y_array) == len(ps_array) == n
        ):
            raise ValueError(
                "X, D, Y, and ps must contain the same number "
                "of observations."
            )

        if not np.isin(D_array, [0, 1]).all():
            raise ValueError("D must contain only 0 and 1.")

        if np.unique(D_array).size != 2:
            raise ValueError(
                "Both treated and control observations are required."
            )

        if not np.isfinite(Y_array).all():
            raise ValueError("Y contains invalid values.")

        if np.any((ps_array < 0) | (ps_array > 1)):
            raise ValueError(
                "Propensity scores must lie between 0 and 1."
            )

        # Truncate extreme estimated scores to control numerical
        # instability from very large inverse-probability weights.
        ps_clipped = np.clip(
            ps_array,
            self.clip[0],
            self.clip[1],
        )

        if np.any(ps_clipped != ps_array):
            warnings.warn(
                "Some propensity scores were clipped to the "
                f"interval {self.clip}.",
                RuntimeWarning,
                stacklevel=2,
            )

        # IPW pseudo-outcome for CATE estimation.
        pseudo_outcome = (
            D_array * Y_array / ps_clipped
            - (1 - D_array) * Y_array / (1 - ps_clipped)
        )

        if not np.isfinite(pseudo_outcome).all():
            raise ValueError(
                "IPW pseudo-outcome contains invalid values."
            )

        # Fit the CATE model using ALL supplied covariates.
        self.model_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )

        self.model_.fit(X_frame, pseudo_outcome)

        self.feature_names_in_ = list(X_frame.columns)
        self.n_features_in_ = X_frame.shape[1]

        self.ps_ = ps_clipped
        self.pseudo_outcome_ = pseudo_outcome
        self.oof_cate_ = self.model_.predict(X_frame)

        self.n_treated_ = int(np.sum(D_array == 1))
        self.n_control_ = int(np.sum(D_array == 0))
        self.ate_ipw_ = float(np.mean(pseudo_outcome))
        self.max_weight_ = float(
            np.max(
                np.where(
                    D_array == 1,
                    1 / ps_clipped,
                    1 / (1 - ps_clipped),
                )
            )
        )

        self.n_clipped_ = int(
            np.sum(ps_array != ps_clipped)
        )

        return self

    def predict_cate(self, X) -> np.ndarray:
        """
        Predict CATE for new observations.

        Returns
        -------
        numpy.ndarray
            Predicted CATE values.
        """

        check_is_fitted(self, attributes=["model_"])

        X_frame = self._as_dataframe(X)

        if list(X_frame.columns) != self.feature_names_in_:
            raise ValueError(
                "Prediction covariates must have the same column "
                "names and order as the training covariates."
            )

        return self.model_.predict(X_frame)

    def predict(self, X) -> np.ndarray:
        """Alias for predict_cate()."""

        return self.predict_cate(X)


if __name__ == "__main__":
    # Small synthetic smoke test. This does not run the full study.
    rng = np.random.default_rng(42)

    n = 500
    X = pd.DataFrame(
        rng.normal(size=(n, 12)),
        columns=[f"X{i}" for i in range(1, 13)],
    )

    true_ps = 1 / (
        1 + np.exp(
            -(0.5 * X["X1"] - 0.4 * X["X2"])
        )
    )

    D = rng.binomial(1, true_ps)

    true_cate = 1.0 + 0.5 * X["X1"] - 0.3 * X["X2"]
    Y = (
        X["X1"]
        + D * true_cate
        + rng.normal(size=n)
    )

    estimator = IPWEstimator(
        n_estimators=100,
        min_samples_leaf=10,
        random_state=42,
    )

    estimator.fit(X, D, Y, ps=true_ps)
    cate_hat = estimator.predict_cate(X)

    print("IPW smoke test passed.")
    print("Number treated:", estimator.n_treated_)
    print("Number control:", estimator.n_control_)
    print("Estimated IPW ATE:", round(estimator.ate_ipw_, 4))
    print("Maximum inverse-probability weight:",
          round(estimator.max_weight_, 4))
    print("CATE predictions shape:", cate_hat.shape)
