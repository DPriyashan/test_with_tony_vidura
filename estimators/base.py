
"""
estimators/base.py
------------------

Common interface shared by every CATE estimator in the study:

Classical:
    - AIPW

Causal machine learning:
    - X-Learner
    - R-Learner
    - DR-Learner
    - Causal Forest
    - Double ML

This interface allows fit_estimators.py and metrics.py to treat
all estimators consistently inside the Monte Carlo simulation.
"""

from abc import ABC, abstractmethod

import numpy as np


class CATEEstimator(ABC):
    """Abstract base class for every CATE estimator in the study."""

    # Short machine-readable name used in results tables.
    name: str = "base"

    @abstractmethod
    def fit(self, X, D, Y, ps=None):
        """
        Fit the estimator and return self.

        Parameters
        ----------
        X : pandas.DataFrame
            Covariates given to the estimator. Outcome and CATE models
            use X1-X5 and X8-X12 only; the treatment-only covariates
            X6 and X7 can reach the propensity model only.

        D : numpy.ndarray
            Binary treatment indicators (0/1), shape (n,).

        Y : numpy.ndarray
            Observed outcomes, shape (n,).

        ps : numpy.ndarray or None, default=None
            Propensity scores estimated under the current
            misspecification scenario, shape (n,).

            Estimators must follow the experimental design
            regarding the use of these supplied scores.

        Returns
        -------
        self
            The fitted estimator.
        """
        raise NotImplementedError

    @abstractmethod
    def predict_cate(self, X):
        """
        Predict conditional average treatment effects.

        Parameters
        ----------
        X : pandas.DataFrame
            Covariates for the observations to evaluate.

        Returns
        -------
        numpy.ndarray
            CATE point estimates with shape (n,).
        """
        raise NotImplementedError

    def predict_cate_interval(self, X, alpha=0.05):
        """
        Return confidence intervals for CATE predictions.

        Parameters
        ----------
        X : pandas.DataFrame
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

        lower = np.full(n, np.nan, dtype=float)
        upper = np.full(n, np.nan, dtype=float)

        return lower, upper
