
"""
estimators/base.py
------------------

Common interface shared by every CATE estimator in the study.

Classical:
    - AIPW

Causal machine learning:
    - X-Learner
    - R-Learner
    - DR-Learner
    - Causal Forest
    - Double ML

Training and testing design
---------------------------
Each estimator follows the same train/test procedure:

    1. fit() receives training data only (80%).
    2. The estimator fits its nuisance and CATE models
       using the training data.
    3. predict_cate() receives held-out test covariates (20%).
    4. Predictions are evaluated against the true CATE
       for the same test observations.

Cross-fitting, where required, must be performed within
the training data. The held-out test data must not be
used for model fitting or hyperparameter tuning.

This interface allows fit_estimators.py and metrics.py
to treat all estimators consistently.
"""

from abc import ABC, abstractmethod

import numpy as np


class CATEEstimator(ABC):
    """Abstract base class for every CATE estimator."""

    # Short machine-readable name used in results tables.
    name: str = "base"

    @abstractmethod
    def fit(self, X, D, Y, ps=None):
        """
        Fit the estimator using training data only.

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Training covariates.

        D : numpy.ndarray
            Binary training treatment indicators (0/1),
            shape (n_train,).

        Y : numpy.ndarray
            Observed training outcomes,
            shape (n_train,).

        ps : numpy.ndarray or None, default=None
            Training propensity scores estimated under the
            current misspecification scenario, shape (n_train,).

            The estimator must follow the experimental design
            regarding the use of these supplied scores.

        Returns
        -------
        self
            The fitted estimator.

        Notes
        -----
        - Do not use held-out test observations during fitting.
        - Any cross-fitting must be performed within the
          training observations.
        - Hyperparameters must come from the saved tuning
          results, not from the test data.
        """
        raise NotImplementedError

    @abstractmethod
    def predict_cate(self, X):
        """
        Predict CATE for new observations.

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Covariates of the observations to evaluate.
            In the Monte Carlo simulation, these are the
            held-out test observations.

        Returns
        -------
        numpy.ndarray
            CATE point estimates with shape (n_test,).

        Notes
        -----
        This method must only generate predictions.
        It must not refit or update the estimator using
        the supplied test observations.
        """
        raise NotImplementedError

    def predict_cate_interval(self, X, alpha=0.05):
        """
        Return confidence intervals for CATE predictions.

        Confidence intervals are not used in the current
        main Monte Carlo experiment.

        Parameters
        ----------
        X : pandas.DataFrame or numpy.ndarray
            Covariates for the observations to evaluate.

        alpha : float, default=0.05
            Significance level. For example, 0.05 requests
            nominal 95% confidence intervals.

        Returns
        -------
        tuple of numpy.ndarray
            (lower, upper), each with shape (n,).

            Returns NaN arrays when confidence intervals
            are not implemented by the estimator.
        """

        if not 0.0 < alpha < 1.0:
            raise ValueError(
                "alpha must be strictly between 0 and 1."
            )

        n = len(X)

        lower = np.full(
            n,
            np.nan,
            dtype=float,
        )

        upper = np.full(
            n,
            np.nan,
            dtype=float,
        )

        return lower, upper
