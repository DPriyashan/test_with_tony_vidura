"""
simulation/metrics.py

Performance metrics for CATE and propensity-score estimation in Monte Carlo
simulations.

This module calculates:
1. Per-replication CATE metrics.
2. Across-replication CATE summaries and Monte Carlo uncertainty.
3. Train/test CATE metrics for each replication.
4. Optional train/test propensity-score metrics for each replication.
5. Across-replication train/test CATE and propensity-score summaries.

Save this file as:
    project_root/simulation/metrics.py

Important:
- This module calculates metrics; it does not save CSV files itself.
- run_monte_carlo.py must call these functions and save their returned values.
- PEHE and CATE RMSE are identical under the definitions used here.
- Confidence-interval metrics are calculated only when interval bounds are
  supplied by the estimator.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


# ============================================================
# 1. CONSTANTS AND VALIDATION
# ============================================================

Z_95 = 1.959963984540054


def _validate_cate_inputs(cate_true, cate_hat):
    """Convert CATE inputs to finite, non-empty, equal-length 1-D arrays."""
    cate_true = np.asarray(cate_true, dtype=float).ravel()
    cate_hat = np.asarray(cate_hat, dtype=float).ravel()

    if cate_true.size == 0:
        raise ValueError("cate_true and cate_hat must not be empty.")

    if cate_true.size != cate_hat.size:
        raise ValueError(
            "cate_true and cate_hat must have the same length. "
            f"Got {cate_true.size} and {cate_hat.size}."
        )

    if not np.all(np.isfinite(cate_true)):
        raise ValueError("cate_true contains non-finite values.")

    if not np.all(np.isfinite(cate_hat)):
        raise ValueError("cate_hat contains non-finite values.")

    return cate_true, cate_hat


def _validate_interval_inputs(cate_true, ci_lower, ci_upper):
    """Validate individual-level confidence interval bounds."""
    ci_lower = np.asarray(ci_lower, dtype=float).ravel()
    ci_upper = np.asarray(ci_upper, dtype=float).ravel()

    if ci_lower.size != cate_true.size or ci_upper.size != cate_true.size:
        raise ValueError(
            "ci_lower and ci_upper must have the same length as cate_true."
        )

    if not np.all(np.isfinite(ci_lower)):
        raise ValueError("ci_lower contains non-finite values.")

    if not np.all(np.isfinite(ci_upper)):
        raise ValueError("ci_upper contains non-finite values.")

    if np.any(ci_lower > ci_upper):
        raise ValueError("ci_lower must not exceed ci_upper.")

    return ci_lower, ci_upper


def _validate_binary_treatment(D, expected_length=None):
    """Validate a binary treatment vector containing only 0 and 1."""
    D = np.asarray(D).ravel()

    if expected_length is not None and D.size != expected_length:
        raise ValueError(
            f"D must have length {expected_length}; received {D.size}."
        )

    if D.size == 0:
        raise ValueError("D must not be empty.")

    if not np.all(np.isin(D, [0, 1])):
        raise ValueError("D must contain only binary values 0 and 1.")

    return D.astype(int)


def _validate_propensity_scores(e_true, e_hat, D):
    """Validate true/estimated propensity scores and treatment indicator."""
    e_true, e_hat = _validate_cate_inputs(e_true, e_hat)
    D = _validate_binary_treatment(D, expected_length=e_true.size)

    if np.any((e_true < 0) | (e_true > 1)):
        raise ValueError("True propensity scores must lie in [0, 1].")

    if np.any((e_hat < 0) | (e_hat > 1)):
        raise ValueError("Estimated propensity scores must lie in [0, 1].")

    return e_true, e_hat, D


# ============================================================
# 2. INDIVIDUAL CATE METRICS
# ============================================================

def bias(cate_true, cate_hat):
    """Mean signed CATE estimation error: positive means overestimation."""
    true, hat = _validate_cate_inputs(cate_true, cate_hat)
    return float(np.mean(hat - true))


def mse(cate_true, cate_hat):
    """Mean squared CATE estimation error."""
    true, hat = _validate_cate_inputs(cate_true, cate_hat)
    return float(np.mean((hat - true) ** 2))


def rmse(cate_true, cate_hat):
    """Root mean squared CATE estimation error."""
    return float(np.sqrt(mse(cate_true, cate_hat)))


def pehe(cate_true, cate_hat):
    """Precision in Estimation of Heterogeneous Effect; equals RMSE here."""
    return float(np.sqrt(mse(cate_true, cate_hat)))


def coverage(cate_true, ci_lower, ci_upper):
    """Proportion of true individual CATE values inside their intervals."""
    cate_true = np.asarray(cate_true, dtype=float).ravel()

    if cate_true.size == 0 or not np.all(np.isfinite(cate_true)):
        raise ValueError("cate_true must be non-empty and finite.")

    ci_lower, ci_upper = _validate_interval_inputs(
        cate_true, ci_lower, ci_upper
    )

    return float(np.mean(
        (cate_true >= ci_lower) & (cate_true <= ci_upper)
    ))


def ci_width(ci_lower, ci_upper):
    """Mean width of individual-level confidence intervals."""
    ci_lower = np.asarray(ci_lower, dtype=float).ravel()
    ci_upper = np.asarray(ci_upper, dtype=float).ravel()

    if ci_lower.size == 0 or ci_lower.size != ci_upper.size:
        raise ValueError(
            "ci_lower and ci_upper must be non-empty and equal in length."
        )

    if not np.all(np.isfinite(ci_lower)) or not np.all(np.isfinite(ci_upper)):
        raise ValueError("Interval bounds must be finite.")

    if np.any(ci_lower > ci_upper):
        raise ValueError("ci_lower must not exceed ci_upper.")

    return float(np.mean(ci_upper - ci_lower))


# ============================================================
# 3. PER-REPLICATION CATE METRICS
# ============================================================

def compute_replicate_metrics(
    cate_true,
    cate_hat,
    ci_lower=None,
    ci_upper=None,
):
    """Calculate CATE metrics for one replication and one estimator."""
    if (ci_lower is None) != (ci_upper is None):
        raise ValueError("Provide both ci_lower and ci_upper, or neither.")

    true, hat = _validate_cate_inputs(cate_true, cate_hat)
    error = hat - true
    mse_value = float(np.mean(error ** 2))
    rmse_value = float(np.sqrt(mse_value))
    bias_value = float(np.mean(error))

    result = {
        "bias": bias_value,
        "abs_bias": abs(bias_value),
        "mse": mse_value,
        "rmse": rmse_value,
        "pehe": rmse_value,
    }

    if ci_lower is not None:
        lower, upper = _validate_interval_inputs(true, ci_lower, ci_upper)
        result["coverage"] = float(np.mean(
            (true >= lower) & (true <= upper)
        ))
        result["ci_width"] = float(np.mean(upper - lower))

    return result


# ============================================================
# 4. MONTE CARLO SUMMARIES AND LEGACY AGGREGATION
# ============================================================

def monte_carlo_summary(values):
    """
    Return mean, sample SD, MCSE and 95% Monte Carlo interval.

    Non-finite values are rejected here. Use _nan_aware_summary for metrics
    where NaN is a legitimate result (e.g. AUC if a class is absent).
    """
    values = np.asarray(values, dtype=float).ravel()

    if values.size == 0:
        raise ValueError("values must not be empty.")

    if not np.all(np.isfinite(values)):
        raise ValueError("values contains non-finite values.")

    count = values.size
    mean_value = float(np.mean(values))

    if count < 2:
        return {
            "mean": mean_value,
            "sd": np.nan,
            "mcse": np.nan,
            "lower": np.nan,
            "upper": np.nan,
        }

    sd_value = float(np.std(values, ddof=1))
    mcse_value = sd_value / np.sqrt(count)

    return {
        "mean": mean_value,
        "sd": sd_value,
        "mcse": mcse_value,
        "lower": mean_value - Z_95 * mcse_value,
        "upper": mean_value + Z_95 * mcse_value,
    }


def replications_needed(sd, target_mcse):
    """Calculate R = ceil((SD / target MCSE)^2)."""
    sd = float(sd)
    target_mcse = float(target_mcse)

    if not np.isfinite(sd) or sd < 0:
        raise ValueError("sd must be finite and non-negative.")

    if not np.isfinite(target_mcse) or target_mcse <= 0:
        raise ValueError("target_mcse must be finite and positive.")

    return int(np.ceil((sd / target_mcse) ** 2))


def aggregate_replicate_metrics(replicate_metrics_df):
    """Aggregate legacy per-replication CATE metrics for one design cell."""
    if replicate_metrics_df is None or replicate_metrics_df.empty:
        raise ValueError("replicate_metrics_df must not be empty.")

    required = {"bias", "mse", "rmse", "pehe"}
    missing = required - set(replicate_metrics_df.columns)
    if missing:
        raise ValueError(f"Missing required metric columns: {sorted(missing)}")

    def get_values(column):
        values = replicate_metrics_df[column].to_numpy(dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Metric '{column}' contains non-finite values.")
        return values

    bias_values = get_values("bias")
    mse_values = get_values("mse")
    rmse_values = get_values("rmse")
    pehe_values = get_values("pehe")

    if np.any(mse_values < 0) or np.any(rmse_values < 0) or np.any(pehe_values < 0):
        raise ValueError("MSE, RMSE and PEHE cannot be negative.")

    abs_bias_values = (
        get_values("abs_bias")
        if "abs_bias" in replicate_metrics_df.columns
        else np.abs(bias_values)
    )

    mean_mse = float(np.mean(mse_values))
    result = {
        "mean_bias": float(np.mean(bias_values)),
        "abs_mean_bias": float(abs(np.mean(bias_values))),
        "mean_abs_bias": float(np.mean(abs_bias_values)),
        "mean_mse": mean_mse,
        "rmse": float(np.sqrt(mean_mse)),
        "mean_pehe": float(np.mean(pehe_values)),
        "n_replicates": int(len(replicate_metrics_df)),
    }

    if "sd_cate_true" in replicate_metrics_df.columns:
        sd_true_values = get_values("sd_cate_true")
        mean_sd_true = float(np.mean(sd_true_values))
        result["mean_sd_cate_true"] = mean_sd_true
        result["relative_rmse"] = (
            result["rmse"] / mean_sd_true if mean_sd_true > 0 else np.nan
        )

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

    rmse_value = result["rmse"]
    mcse_mse = result["mcse_mse"]

    if np.isfinite(mcse_mse) and rmse_value > 0:
        mcse_rmse = mcse_mse / (2.0 * rmse_value)
        result["mcse_rmse"] = mcse_rmse
        result["mc_lower_rmse"] = rmse_value - Z_95 * mcse_rmse
        result["mc_upper_rmse"] = rmse_value + Z_95 * mcse_rmse
    else:
        result["mcse_rmse"] = np.nan
        result["mc_lower_rmse"] = np.nan
        result["mc_upper_rmse"] = np.nan

    result["sd_rmse"] = monte_carlo_summary(rmse_values)["sd"]

    has_coverage = (
        "coverage" in replicate_metrics_df.columns
        and replicate_metrics_df["coverage"].notna().any()
    )
    has_width = (
        "ci_width" in replicate_metrics_df.columns
        and replicate_metrics_df["ci_width"].notna().any()
    )

    if has_coverage != has_width:
        raise ValueError("Provide both coverage and ci_width, or neither.")

    if has_coverage:
        coverage_values = get_values("coverage")
        width_values = get_values("ci_width")

        if np.any((coverage_values < 0) | (coverage_values > 1)):
            raise ValueError("Coverage values must lie between 0 and 1.")
        if np.any(width_values < 0):
            raise ValueError("CI width cannot be negative.")

        result["mean_coverage"] = float(np.mean(coverage_values))
        result["mean_ci_width"] = float(np.mean(width_values))

    return result


# ============================================================
# 5. TRAIN / TEST CATE METRICS FOR ONE REPLICATION
# ============================================================

def r2_cate(cate_true, cate_hat):
    """CATE R-squared; returns NaN if the true CATE has no variation."""
    true, hat = _validate_cate_inputs(cate_true, cate_hat)
    sst = float(np.sum((true - np.mean(true)) ** 2))
    if sst == 0:
        return float("nan")
    return float(1.0 - np.sum((hat - true) ** 2) / sst)


def sign_accuracy(cate_true, cate_hat, require_sign_change=True):
    """
    Proportion of estimated CATE signs matching true CATE signs.

    If require_sign_change=True, return NaN if all true CATEs are strictly
    positive or all are strictly negative, because the metric then has little
    discriminatory value for sign recovery.
    """
    true, hat = _validate_cate_inputs(cate_true, cate_hat)

    if require_sign_change and (
        np.all(true > 0) or np.all(true < 0)
    ):
        return float("nan")

    return float(np.mean(np.sign(hat) == np.sign(true)))


def spearman_cate(cate_true, cate_hat):
    """Spearman rank correlation between true and estimated individual CATE."""
    true, hat = _validate_cate_inputs(cate_true, cate_hat)

    if np.ptp(true) == 0 or np.ptp(hat) == 0:
        return float("nan")

    value = spearmanr(true, hat).statistic
    return float(value) if np.isfinite(value) else float("nan")


def cate_part_metrics(cate_true, cate_hat, part):
    """Calculate CATE metrics for one data part: 'train' or 'test'."""
    if part not in {"train", "test"}:
        raise ValueError("part must be either 'train' or 'test'.")

    true, hat = _validate_cate_inputs(cate_true, cate_hat)
    error = hat - true
    mse_value = float(np.mean(error ** 2))
    bias_value = float(np.mean(error))

    return {
        f"{part}_bias": bias_value,
        f"{part}_abs_bias": abs(bias_value),
        f"{part}_mse": mse_value,
        f"{part}_rmse": float(np.sqrt(mse_value)),
        f"{part}_pehe": float(np.sqrt(mse_value)),
        f"{part}_r2": r2_cate(true, hat),
        f"{part}_sign_acc": sign_accuracy(true, hat),
        f"{part}_spearman": spearman_cate(true, hat),
        f"{part}_mean_cate_hat": float(np.mean(hat)),
        f"{part}_mean_cate_true": float(np.mean(true)),
        f"{part}_sd_cate_hat": float(np.std(hat)),
        f"{part}_sd_cate_true": float(np.std(true)),
    }


# ============================================================
# 6. TRAIN / TEST PROPENSITY-SCORE METRICS
# ============================================================

def _auc(score, D):
    """AUC for treatment prediction; NaN if D contains only one class."""
    score = np.asarray(score, dtype=float).ravel()
    D = _validate_binary_treatment(D, expected_length=score.size)

    if not np.all(np.isfinite(score)):
        raise ValueError("AUC scores contain non-finite values.")

    if np.unique(D).size < 2:
        return float("nan")

    return float(roc_auc_score(D, score))


def ps_part_metrics(e_true, e_hat, D, part):
    """
    Calculate propensity-score metrics for one part.

    AUC uses the estimated (or true/oracle) propensity score as a score for
    distinguishing treated from untreated observations. AUC is not a measure
    of probability calibration; RMSE and bias against e_true assess closeness
    to the known true propensity scores in the simulation.
    """
    if part not in {"train", "test"}:
        raise ValueError("part must be either 'train' or 'test'.")

    true, hat, D = _validate_propensity_scores(e_true, e_hat, D)
    error = hat - true

    correlation = (
        float(np.corrcoef(true, hat)[0, 1])
        if np.ptp(true) > 0 and np.ptp(hat) > 0
        else float("nan")
    )
    mse_value = float(np.mean(error ** 2))

    return {
        f"ps_{part}_mse_true": mse_value,
        f"ps_{part}_rmse_true": float(np.sqrt(mse_value)),
        f"ps_{part}_bias": float(np.mean(error)),
        f"ps_{part}_correlation": correlation,
        f"ps_{part}_auc": _auc(hat, D),
        f"ps_{part}_auc_oracle": _auc(true, D),
    }


# ============================================================
# 7. COMBINED TRAIN / TEST METRICS FOR ONE REPLICATION
# ============================================================

def compute_train_test_metrics(
    cate_true_train,
    cate_hat_train,
    cate_true_test,
    cate_hat_test,
    e_true_train=None,
    e_hat_train=None,
    D_train=None,
    e_true_test=None,
    e_hat_test=None,
    D_test=None,
):
    """
    Calculate CATE train/test metrics and, optionally, PS train/test metrics.

    Supply all six PS arguments to calculate PS metrics:
        e_true_train, e_hat_train, D_train,
        e_true_test, e_hat_test, D_test

    If none are supplied, only CATE metrics are returned. Supplying only some
    of the PS arguments raises an error to prevent incomplete PS reporting.
    """
    train = cate_part_metrics(cate_true_train, cate_hat_train, "train")
    test = cate_part_metrics(cate_true_test, cate_hat_test, "test")

    result = {
        **train,
        **test,
        "rmse_gap_test_minus_train": (
            test["test_rmse"] - train["train_rmse"]
        ),
    }

    ps_inputs = (
        e_true_train,
        e_hat_train,
        D_train,
        e_true_test,
        e_hat_test,
        D_test,
    )

    if all(value is not None for value in ps_inputs):
        result.update(
            ps_part_metrics(
                e_true_train, e_hat_train, D_train, "train"
            )
        )
        result.update(
            ps_part_metrics(
                e_true_test, e_hat_test, D_test, "test"
            )
        )
    elif any(value is not None for value in ps_inputs):
        raise ValueError(
            "Provide all six propensity-score inputs "
            "(true PS, estimated PS and D for train and test), or none."
        )

    return result


# ============================================================
# 8. TRAIN / TEST MONTE CARLO AGGREGATION
# ============================================================

_CATE_MEASURES = ("bias", "abs_bias", "mse", "r2", "sign_acc", "spearman", "pehe")
_CATE_SPREAD_COLUMNS = (
    "mean_cate_hat",
    "mean_cate_true",
    "sd_cate_hat",
    "sd_cate_true",
)
_PS_MEASURES = ("mse_true", "rmse_true", "bias", "correlation", "auc", "auc_oracle")
_REQUIRED_PART_MEASURES = ("bias", "abs_bias", "mse", "rmse")


def _nan_aware_summary(values):
    """Summarise finite values only; report how many values were used."""
    values = np.asarray(values, dtype=float).ravel()
    valid = values[np.isfinite(values)]

    if valid.size == 0:
        return {
            "mean": np.nan,
            "sd": np.nan,
            "mcse": np.nan,
            "lower": np.nan,
            "upper": np.nan,
            "n_valid": 0,
        }

    summary = monte_carlo_summary(valid)
    summary["n_valid"] = int(valid.size)
    return summary


def _add_summary(result, prefix, label, values, with_n_valid=False):
    """Add mean, SD, MCSE and 95% Monte Carlo interval to result."""
    summary = _nan_aware_summary(values)

    result[f"mean_{prefix}{label}"] = summary["mean"]
    result[f"sd_{prefix}{label}"] = summary["sd"]
    result[f"mcse_{prefix}{label}"] = summary["mcse"]
    result[f"mc_lower_{prefix}{label}"] = summary["lower"]
    result[f"mc_upper_{prefix}{label}"] = summary["upper"]

    if with_n_valid:
        result[f"n_valid_{prefix}{label}"] = summary["n_valid"]


def aggregate_train_test_metrics(replicate_metrics_df, legacy_names=True):
    """
    Aggregate train/test metrics for ONE design cell and ONE estimator.

    Required columns:
        test_bias, test_abs_bias, test_mse, test_rmse

    Optional columns:
        corresponding train metrics, other CATE metrics, and PS metrics.

    Returns one dictionary suitable for conversion to one summary DataFrame row.
    NaN values are allowed for R2, sign accuracy, Spearman and AUC. Their
    summaries use finite replications and include n_valid_* columns.
    """
    if replicate_metrics_df is None or replicate_metrics_df.empty:
        raise ValueError("replicate_metrics_df must not be empty.")

    df = replicate_metrics_df.copy()

    required = {f"test_{m}" for m in _REQUIRED_PART_MEASURES}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required metric columns: {missing}")

    parts = [
        part for part in ("test", "train")
        if f"{part}_mse" in df.columns
    ]

    result = {"n_replicates": int(len(df))}

    # Keep legacy output names based on test metrics so older downstream
    # scripts can continue to read mean_bias, rmse, mean_pehe, etc.
    if legacy_names:
        legacy_view = pd.DataFrame({
            "bias": df["test_bias"],
            "abs_bias": df["test_abs_bias"],
            "mse": df["test_mse"],
            "rmse": df["test_rmse"],
            "pehe": df["test_rmse"],
        })

        if "test_sd_cate_true" in df.columns:
            legacy_view["sd_cate_true"] = df["test_sd_cate_true"]

        for column in ("coverage", "ci_width"):
            if column in df.columns:
                legacy_view[column] = df[column]

        result.update(aggregate_replicate_metrics(legacy_view))

    # CATE summaries for test and, when available, train.
    for part in parts:
        for measure in _REQUIRED_PART_MEASURES:
            values = df[f"{part}_{measure}"].to_numpy(dtype=float)
            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f"{part}_{measure} contains non-finite values."
                )

        if np.any(df[f"{part}_mse"].to_numpy(dtype=float) < 0):
            raise ValueError(f"{part}_mse cannot contain negative values.")

        for measure in _CATE_MEASURES:
            column = f"{part}_{measure}"
            if column in df.columns:
                _add_summary(
                    result,
                    f"{part}_",
                    measure,
                    df[column].to_numpy(dtype=float),
                    with_n_valid=measure in ("r2", "sign_acc", "spearman"),
                )

        # Cell-level RMSE is sqrt(mean replicate MSE), not mean replicate RMSE.
        mean_mse = result[f"mean_{part}_mse"]
        rmse_value = float(np.sqrt(mean_mse))
        result[f"{part}_rmse"] = rmse_value

        mcse_mse = result[f"mcse_{part}_mse"]
        if np.isfinite(mcse_mse) and rmse_value > 0:
            mcse_rmse = mcse_mse / (2.0 * rmse_value)
            result[f"mcse_{part}_rmse"] = mcse_rmse
            result[f"mc_lower_{part}_rmse"] = (
                rmse_value - Z_95 * mcse_rmse
            )
            result[f"mc_upper_{part}_rmse"] = (
                rmse_value + Z_95 * mcse_rmse
            )
        else:
            result[f"mcse_{part}_rmse"] = np.nan
            result[f"mc_lower_{part}_rmse"] = np.nan
            result[f"mc_upper_{part}_rmse"] = np.nan

        result[f"sd_{part}_rmse"] = monte_carlo_summary(
            df[f"{part}_rmse"].to_numpy(dtype=float)
        )["sd"]

        # Means of descriptive CATE summaries.
        for name in _CATE_SPREAD_COLUMNS:
            column = f"{part}_{name}"
            if column in df.columns:
                values = df[column].to_numpy(dtype=float)
                finite = values[np.isfinite(values)]
                result[f"mean_{part}_{name}"] = (
                    float(np.mean(finite)) if finite.size else np.nan
                )

    # PS summaries. These columns exist only if compute_train_test_metrics()
    # was called with all six PS inputs in the simulation runner.
    for part in ("train", "test"):
        for measure in _PS_MEASURES:
            column = f"ps_{part}_{measure}"
            if column in df.columns:
                _add_summary(
                    result,
                    f"ps_{part}_",
                    measure,
                    df[column].to_numpy(dtype=float),
                    with_n_valid=measure in ("auc", "auc_oracle"),
                )

    # Train/test gaps.
    if "train" in parts and "test" in parts:
        result["rmse_gap_test_minus_train"] = (
            result["test_rmse"] - result["train_rmse"]
        )
        result["mse_gap_test_minus_train"] = (
            result["mean_test_mse"] - result["mean_train_mse"]
        )

    # Relative test RMSE, useful when comparing settings with different CATE
    # scales. It is undefined when the true test CATE has zero spread.
    if "mean_test_sd_cate_true" in result:
        sd_true = result["mean_test_sd_cate_true"]
        result["relative_test_rmse"] = (
            result["test_rmse"] / sd_true if sd_true > 0 else np.nan
        )

    return result
