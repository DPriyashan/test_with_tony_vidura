"""
simulation/metrics.py

Performance metrics for Conditional Average Treatment Effect (CATE)
estimation in Monte Carlo simulations.

Per-replicate metrics
---------------------
bias:
    Mean signed CATE estimation error.

abs_bias:
    Absolute bias of the replicate: |mean(cate_hat - cate_true)|.

mse:
    Mean squared CATE estimation error.

rmse:
    Square root of the replicate-level MSE.

pehe:
    Precision in Estimation of Heterogeneous Effect:
    sqrt(mean((cate_hat - cate_true)^2)).

coverage:
    Proportion of true individual CATE values contained in their
    estimated confidence intervals.

ci_width:
    Mean width of the individual-level confidence intervals.

Note:
    Under these definitions, replicate-level RMSE and PEHE are
    mathematically identical.

Across-replicate aggregation
----------------------------
mean_bias:
    Mean of replicate-level bias values.

mean_mse:
    Mean of replicate-level MSE values.

rmse:
    Square root of mean replicate-level MSE.

mean_pehe:
    Mean of replicate-level PEHE values.

mean_coverage:
    Mean of replicate-level coverage values.

mean_ci_width:
    Mean of replicate-level CI widths.

n_replicates:
    Number of replicate rows included in the aggregation.

Monte Carlo uncertainty (to justify the number of replications)
---------------------------------------------------------------
For each performance measure (bias, mse, pehe, rmse) the aggregation also
returns four values, following Morris, White and Crowther (2019):

    mean      the mean performance measure over the R replications
              (mean_bias, mean_mse, mean_pehe; rmse = sqrt(mean_mse))
    sd_*      standard deviation of the replicate-level values (ddof = 1)
    mcse_*    Monte Carlo standard error = sd / sqrt(R)
              (for rmse: delta method, mcse_mse / (2 * rmse))
    mc_lower_*, mc_upper_*
              95% Monte Carlo interval = mean -/+ 1.96 * mcse

The MCSE is the uncertainty in a reported number that is caused only by
using a finite number of replications. It shrinks like 1 / sqrt(R).

Important:
    CI metrics are calculated only when both ci_lower and ci_upper
    are supplied. This module does not generate confidence intervals.
"""

import numpy as np


# ============================================================
# 1. VALIDATION
# ============================================================

def _validate_cate_inputs(cate_true, cate_hat):
    """Return validated one-dimensional float arrays."""

    cate_true = np.asarray(cate_true, dtype=float).ravel()
    cate_hat = np.asarray(cate_hat, dtype=float).ravel()

    if cate_true.size == 0:
        raise ValueError(
            "cate_true and cate_hat must not be empty."
        )

    if cate_true.size != cate_hat.size:
        raise ValueError(
            "cate_true and cate_hat must have the same number "
            "of observations.\n"
            f"cate_true length: {cate_true.size}\n"
            f"cate_hat length: {cate_hat.size}"
        )

    if not np.all(np.isfinite(cate_true)):
        raise ValueError(
            "cate_true contains non-finite values."
        )

    if not np.all(np.isfinite(cate_hat)):
        raise ValueError(
            "cate_hat contains non-finite values."
        )

    return cate_true, cate_hat


def _validate_interval_inputs(cate_true, ci_lower, ci_upper):
    """Validate individual-level confidence interval bounds."""

    ci_lower = np.asarray(ci_lower, dtype=float).ravel()
    ci_upper = np.asarray(ci_upper, dtype=float).ravel()

    if (
        ci_lower.size != cate_true.size
        or ci_upper.size != cate_true.size
    ):
        raise ValueError(
            "ci_lower and ci_upper must have the same number "
            "of observations as cate_true.\n"
            f"cate_true length: {cate_true.size}\n"
            f"ci_lower length: {ci_lower.size}\n"
            f"ci_upper length: {ci_upper.size}"
        )

    if not np.all(np.isfinite(ci_lower)):
        raise ValueError(
            "ci_lower contains non-finite values."
        )

    if not np.all(np.isfinite(ci_upper)):
        raise ValueError(
            "ci_upper contains non-finite values."
        )

    if np.any(ci_lower > ci_upper):
        raise ValueError(
            "ci_lower must not exceed ci_upper."
        )

    return ci_lower, ci_upper


# ============================================================
# 2. INDIVIDUAL METRIC FUNCTIONS
# ============================================================

def bias(cate_true, cate_hat):
    """Calculate mean signed CATE estimation error."""

    cate_true, cate_hat = _validate_cate_inputs(
        cate_true, cate_hat
    )

    return float(np.mean(cate_hat - cate_true))


def mse(cate_true, cate_hat):
    """Calculate mean squared CATE estimation error."""

    cate_true, cate_hat = _validate_cate_inputs(
        cate_true, cate_hat
    )

    return float(np.mean((cate_hat - cate_true) ** 2))


def rmse(cate_true, cate_hat):
    """Calculate root mean squared CATE estimation error."""

    return float(np.sqrt(mse(cate_true, cate_hat)))


def pehe(cate_true, cate_hat):
    """
    Calculate individual-level PEHE.

    Under this definition, PEHE equals RMSE.
    """

    return float(np.sqrt(mse(cate_true, cate_hat)))


def coverage(cate_true, ci_lower, ci_upper):
    """
    Calculate empirical individual-level CATE interval coverage.

    Returns the proportion of true CATE values inside their
    corresponding confidence intervals.
    """

    cate_true = np.asarray(
        cate_true, dtype=float
    ).ravel()

    if cate_true.size == 0:
        raise ValueError(
            "cate_true must not be empty."
        )

    if not np.all(np.isfinite(cate_true)):
        raise ValueError(
            "cate_true contains non-finite values."
        )

    ci_lower, ci_upper = _validate_interval_inputs(
        cate_true, ci_lower, ci_upper
    )

    inside = (
        (cate_true >= ci_lower)
        & (cate_true <= ci_upper)
    )

    return float(np.mean(inside))


def ci_width(ci_lower, ci_upper):
    """Calculate mean individual-level confidence interval width."""

    ci_lower = np.asarray(
        ci_lower, dtype=float
    ).ravel()

    ci_upper = np.asarray(
        ci_upper, dtype=float
    ).ravel()

    if (
        ci_lower.size == 0
        or ci_lower.size != ci_upper.size
    ):
        raise ValueError(
            "ci_lower and ci_upper must be non-empty "
            "and have the same length."
        )

    if (
        not np.all(np.isfinite(ci_lower))
        or not np.all(np.isfinite(ci_upper))
    ):
        raise ValueError(
            "Interval bounds contain non-finite values."
        )

    if np.any(ci_lower > ci_upper):
        raise ValueError(
            "ci_lower must not exceed ci_upper."
        )

    return float(np.mean(ci_upper - ci_lower))


# ============================================================
# 3. PER-REPLICATE METRICS
# ============================================================

def compute_replicate_metrics(
    cate_true,
    cate_hat,
    ci_lower=None,
    ci_upper=None,
):
    """
    Calculate performance metrics for one Monte Carlo replicate.

    Parameters
    ----------
    cate_true : array-like
        True individual-level CATE values.

    cate_hat : array-like
        Estimated individual-level CATE values.

    ci_lower : array-like, optional
        Lower confidence interval bound for each observation.

    ci_upper : array-like, optional
        Upper confidence interval bound for each observation.

    Returns
    -------
    dict
        Always includes:
            bias, mse, rmse, pehe

        When both interval bounds are supplied:
            coverage, ci_width
    """

    if (ci_lower is None) != (ci_upper is None):
        raise ValueError(
            "Provide both ci_lower and ci_upper, or neither."
        )

    cate_true, cate_hat = _validate_cate_inputs(
        cate_true, cate_hat
    )

    error = cate_hat - cate_true
    mse_value = float(np.mean(error ** 2))
    rmse_value = float(np.sqrt(mse_value))

    result = {
        "bias": float(np.mean(error)),
        "abs_bias": float(abs(np.mean(error))),
        "mse": mse_value,
        "rmse": rmse_value,
        "pehe": rmse_value,
    }

    if ci_lower is not None:
        ci_lower, ci_upper = _validate_interval_inputs(
            cate_true, ci_lower, ci_upper
        )

        inside = (
            (cate_true >= ci_lower)
            & (cate_true <= ci_upper)
        )

        result["coverage"] = float(
            np.mean(inside)
        )

        result["ci_width"] = float(
            np.mean(ci_upper - ci_lower)
        )

    return result


# ============================================================
# 4. ACROSS-REPLICATE AGGREGATION
# ============================================================

# Multiplier for a 95% Monte Carlo interval (normal approximation).
Z_95 = 1.959963984540054


def monte_carlo_summary(values):
    """
    Monte Carlo uncertainty of the mean of replicate-level values.

    Returns a dict with:
        mean, sd (ddof = 1), mcse = sd / sqrt(R), and the 95% Monte Carlo
        interval mean -/+ 1.96 * mcse.

    With a single replicate the SD, MCSE and interval are NaN.
    """

    values = np.asarray(values, dtype=float).ravel()
    count = values.size

    mean = float(np.mean(values))

    if count < 2:
        return {
            "mean": mean,
            "sd": np.nan,
            "mcse": np.nan,
            "lower": np.nan,
            "upper": np.nan,
        }

    sd = float(np.std(values, ddof=1))
    mcse = sd / float(np.sqrt(count))

    return {
        "mean": mean,
        "sd": sd,
        "mcse": mcse,
        "lower": mean - Z_95 * mcse,
        "upper": mean + Z_95 * mcse,
    }


def replications_needed(sd, target_mcse):
    """
    Number of replications R that gives a Monte Carlo standard error of
    at most target_mcse, for replicate-level standard deviation sd:

        R = (sd / target_mcse) ** 2
    """

    if target_mcse <= 0:
        raise ValueError("target_mcse must be positive.")

    return int(np.ceil((float(sd) / float(target_mcse)) ** 2))


def aggregate_replicate_metrics(replicate_metrics_df):
    """
    Aggregate replicate-level metrics for one simulation design cell.

    The input DataFrame should contain one row per Monte Carlo
    replicate, for a fixed combination of design settings.

    Required columns
    ----------------
    bias, mse, rmse, pehe

    Optional columns
    ----------------
    coverage, ci_width

    Returns
    -------
    dict
        mean_bias, mean_mse, rmse, mean_pehe, n_replicates

        If CI metrics are available:
            mean_coverage, mean_ci_width
    """

    if replicate_metrics_df is None:
        raise ValueError(
            "replicate_metrics_df cannot be None."
        )

    if replicate_metrics_df.empty:
        raise ValueError(
            "replicate_metrics_df must not be empty."
        )

    required_columns = {
        "bias",
        "mse",
        "rmse",
        "pehe",
    }

    missing_columns = (
        required_columns
        - set(replicate_metrics_df.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing required metric columns: "
            f"{sorted(missing_columns)}"
        )

    def column_values(name):
        values = replicate_metrics_df[
            name
        ].to_numpy(dtype=float)

        if not np.all(np.isfinite(values)):
            raise ValueError(
                f"Metric '{name}' contains non-finite values."
            )

        return values

    bias_values = column_values("bias")
    mse_values = column_values("mse")
    rmse_values = column_values("rmse")
    pehe_values = column_values("pehe")

    # abs_bias is |bias|; computed here if an older file does not have it.
    if "abs_bias" in replicate_metrics_df.columns:
        abs_bias_values = column_values("abs_bias")
    else:
        abs_bias_values = np.abs(bias_values)

    if np.any(mse_values < 0):
        raise ValueError(
            "MSE cannot contain negative values."
        )

    if np.any(rmse_values < 0):
        raise ValueError(
            "RMSE cannot contain negative values."
        )

    if np.any(pehe_values < 0):
        raise ValueError(
            "PEHE cannot contain negative values."
        )

    mean_mse = float(np.mean(mse_values))

    result = {
        "mean_bias": float(
            np.mean(bias_values)
        ),

        # Absolute bias. mean_abs_bias = mean over replications of
        # |bias of the replication|. abs_mean_bias = |mean_bias| (positive and
        # negative errors can cancel across replications here).
        "abs_mean_bias": float(abs(np.mean(bias_values))),
        "mean_abs_bias": float(np.mean(abs_bias_values)),
        "mean_mse": mean_mse,

        # Overall RMSE based on mean replicate-level MSE.
        "rmse": float(np.sqrt(mean_mse)),

        "mean_pehe": float(
            np.mean(pehe_values)
        ),
        "n_replicates": int(
            len(replicate_metrics_df)
        ),
    }

    # ---- Relative RMSE: RMSE divided by the spread of the true CATE ----
    # Outcome settings have very different effect scales, so raw RMSE cannot
    # be compared across settings. A value of 1 means no better than giving
    # everyone the same (average) effect.
    if "sd_cate_true" in replicate_metrics_df.columns:
        sd_true = float(
            np.mean(column_values("sd_cate_true"))
        )
        result["mean_sd_cate_true"] = sd_true
        result["relative_rmse"] = (
            float(result["rmse"] / sd_true) if sd_true > 0 else np.nan
        )

    # ---- Monte Carlo uncertainty: SD, MCSE and 95% Monte Carlo interval ----
    # Bias, MSE and PEHE: the replicate-level values are treated as the
    # "estimates", so MCSE = SD / sqrt(R).
    for label, values in (
        ("bias", bias_values),
        ("abs_bias", abs_bias_values),
        ("mse", mse_values),
        ("pehe", pehe_values),
    ):
        summary = monte_carlo_summary(values)
        result[f"sd_{label}"] = summary["sd"]
        result[f"mcse_{label}"] = summary["mcse"]
        result[f"mc_lower_{label}"] = summary["lower"]
        result[f"mc_upper_{label}"] = summary["upper"]

    # RMSE = sqrt(mean MSE). By the delta method its Monte Carlo standard
    # error is MCSE(MSE) / (2 * RMSE). The SD is that of the replicate-level
    # RMSE values.
    rmse_value = result["rmse"]
    mcse_mse = result["mcse_mse"]

    if np.isfinite(mcse_mse) and rmse_value > 0:
        mcse_rmse = mcse_mse / (2.0 * rmse_value)
        lower_rmse = rmse_value - Z_95 * mcse_rmse
        upper_rmse = rmse_value + Z_95 * mcse_rmse
    else:
        mcse_rmse = lower_rmse = upper_rmse = np.nan

    result["sd_rmse"] = monte_carlo_summary(rmse_values)["sd"]
    result["mcse_rmse"] = mcse_rmse
    result["mc_lower_rmse"] = lower_rmse
    result["mc_upper_rmse"] = upper_rmse

    # Estimators without a CI method have no coverage values (all NaN),
    # so treat an all-empty column as absent for that estimator.
    has_coverage = (
        "coverage" in replicate_metrics_df.columns
        and replicate_metrics_df["coverage"].notna().any()
    )

    has_width = (
        "ci_width" in replicate_metrics_df.columns
        and replicate_metrics_df["ci_width"].notna().any()
    )

    if has_coverage != has_width:
        raise ValueError(
            "Provide both 'coverage' and 'ci_width' columns, "
            "or neither."
        )

    if has_coverage:
        coverage_values = column_values(
            "coverage"
        )

        width_values = column_values(
            "ci_width"
        )

        if np.any(
            (coverage_values < 0)
            | (coverage_values > 1)
        ):
            raise ValueError(
                "Coverage values must lie between 0 and 1."
            )

        if np.any(width_values < 0):
            raise ValueError(
                "CI width cannot contain negative values."
            )

        result["mean_coverage"] = float(
            np.mean(coverage_values)
        )

        result["mean_ci_width"] = float(
            np.mean(width_values)
        )

    return result