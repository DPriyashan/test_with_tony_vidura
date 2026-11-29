
"""
Propensity Score Matching (PSM)
Compatible with estimators/base.py.

Run from project root:
    python -m estimators.classical.psm

Or run this file directly:
    python estimators/classical/psm.py
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import NearestNeighbors

try:
    from estimators.base import CATEEstimator
except ModuleNotFoundError:
    # Support direct execution from the classical directory.
    import sys
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from estimators.base import CATEEstimator


class PSMEstimator(CATEEstimator):
    """Nearest-neighbour propensity score matching CATE estimator."""

    name = "PSM"

    def __init__(
        self,
        caliper=None,
        clip=(0.01, 0.99),
        n_estimators=200,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1,
    ):
        self.caliper = caliper
        self.clip = clip
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs

    @staticmethod
    def _as_2d(X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array or DataFrame.")
        return X

    def fit(self, X, D, Y, ps=None):
        if ps is None:
            raise ValueError(
                "PSM requires scenario-specific propensity scores via ps."
            )

        X = self._as_2d(X)
        D = np.asarray(D).reshape(-1)
        Y = np.asarray(Y, dtype=float).reshape(-1)
        ps = np.asarray(ps, dtype=float).reshape(-1)

        n = len(Y)
        if len(X) != n or len(D) != n or len(ps) != n:
            raise ValueError("X, D, Y and ps must have the same row count.")

        if not np.isfinite(X).all() or not np.isfinite(Y).all():
            raise ValueError("X and Y must contain only finite values.")

        if not np.isin(D, [0, 1]).all():
            raise ValueError("D must contain only 0 and 1.")

        if not np.isfinite(ps).all() or np.any((ps < 0) | (ps > 1)):
            raise ValueError("ps must contain finite probabilities in [0, 1].")

        lower, upper = self.clip
        if not 0 < lower < upper < 1:
            raise ValueError("clip must satisfy 0 < lower < upper < 1.")

        if self.caliper is not None and self.caliper < 0:
            raise ValueError("caliper must be non-negative or None.")

        treated = np.flatnonzero(D == 1)
        control = np.flatnonzero(D == 0)

        if len(treated) == 0 or len(control) == 0:
            raise ValueError("Both treatment groups must be present.")

        ps = np.clip(ps, lower, upper)

        # Match with replacement on the supplied propensity scores.
        control_nn = NearestNeighbors(n_neighbors=1)
        control_nn.fit(ps[control].reshape(-1, 1))
        t_distances, t_neighbours = control_nn.kneighbors(
            ps[treated].reshape(-1, 1)
        )

        treated_nn = NearestNeighbors(n_neighbors=1)
        treated_nn.fit(ps[treated].reshape(-1, 1))
        c_distances, c_neighbours = treated_nn.kneighbors(
            ps[control].reshape(-1, 1)
        )

        # Build matched treatment contrasts for both groups.
        matched_contrasts = np.full(n, np.nan)
        matched_distances = np.full(n, np.nan)
        matched_positions = np.full(n, -1, dtype=int)

        for i, t_pos in enumerate(treated):
            c_pos = control[t_neighbours[i, 0]]
            distance = float(t_distances[i, 0])

            if self.caliper is None or distance <= self.caliper:
                matched_contrasts[t_pos] = Y[t_pos] - Y[c_pos]
                matched_distances[t_pos] = distance
                matched_positions[t_pos] = c_pos

        for i, c_pos in enumerate(control):
            t_pos = treated[c_neighbours[i, 0]]
            distance = float(c_distances[i, 0])

            if self.caliper is None or distance <= self.caliper:
                matched_contrasts[c_pos] = Y[t_pos] - Y[c_pos]
                matched_distances[c_pos] = distance
                matched_positions[c_pos] = t_pos

        matched = np.isfinite(matched_contrasts)
        if matched.sum() < 2:
            raise ValueError(
                "Too few matched observations. Check the caliper and overlap."
            )

        self.model_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.model_.fit(X[matched], matched_contrasts[matched])

        self.n_features_in_ = X.shape[1]
        self.match_rate_ = float(matched.mean())
        self.n_matched_ = int(matched.sum())
        self.ate_matched_ = float(np.mean(matched_contrasts[matched]))
        self.matched_contrasts_ = matched_contrasts[matched]
        self.matched_positions_ = matched_positions
        self.matched_distances_ = matched_distances[matched]
        self.mean_ps_distance_ = float(np.mean(matched_distances[matched]))

        return self

    def predict_cate(self, X):
        X = self._as_2d(X)

        if not hasattr(self, "model_"):
            raise RuntimeError("Call fit() before predict_cate().")

        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has an unexpected number of features.")

        return self.model_.predict(X)


if __name__ == "__main__":
    # Smoke test: confirms imports, matching, fitting and prediction work.
    rng = np.random.default_rng(42)
    n = 200

    X = rng.normal(size=(n, 2))
    ps = 1 / (1 + np.exp(-(-0.2 + 0.4 * X[:, 0])))
    D = rng.binomial(1, ps)
    Y = 2.0 * D + X[:, 0] + rng.normal(size=n)

    estimator = PSMEstimator()
    estimator.fit(X, D, Y, ps=ps)
    predictions = estimator.predict_cate(X)

    print("Estimator:", estimator.name)
    print("CATE prediction shape:", predictions.shape)
    print("Matched observations:", estimator.n_matched_)
    print("Match rate:", round(estimator.match_rate_, 4))
    print("Mean propensity-score distance:", estimator.mean_ps_distance_)
    print("First five CATE predictions:", predictions[:5])
