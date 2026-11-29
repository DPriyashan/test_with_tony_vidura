"""
calibrate_ps_coefficients.py

Calibrate TRUE logistic propensity-score coefficients separately for
independent and correlated covariate structures.

The accepted coefficients are fixed across Monte Carlo replications
and sample sizes: 500, 2500, and 5000.

Outputs:
    ps_coefficients.csv
    ps_diagnostics.csv
    ps_calibration_summary.csv
    ps_coefficients.json
    ps_calibration_full.pkl
    figures/
"""

import json
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scipy.optimize import brentq
from scipy.special import expit


# IMPORT COVARIATE GENERATORS

sys.path.append(str(Path(__file__).resolve().parent.parent))

from covariates import (
    generate_independent_covariates,
    generate_correlated_covariates,
)


# SETTINGS

RANDOM_SEED = 42
REFERENCE_N = 50_000
P = 12

MONTE_CARLO_SAMPLE_SIZES = [500, 2500, 5000]

#expected proportion of treated individuals to be 50%
TARGET_PREVALENCE = 0.50                              

MAX_ATTEMPTS = 10_000

# Acceptance criteria
#These two settings define the acceptable range for the mean propensity score when deciding 
# whether to accept a randomly generated set of true propensity-score coefficients.
MIN_TREATMENT_RATE = 0.20
MAX_TREATMENT_RATE = 0.80

#This requires the treated and control groups to have at least some overlap in their observed propensity-score ranges.
MIN_OVERLAP_WIDTH = 0.05

#This limits the proportion of individuals whose propensity scores are considered extreme.
MAX_EXTREME_PROP = 0.15

# Histogram overlap coefficient ranges from 0 to 1.
# This threshold is a design choice to ensure that the treated and control groups
#have a sufficient degree of overlap in their propensity-score distributions.
MIN_HISTOGRAM_OVERLAP = 0.30
HISTOGRAM_BINS = 40

PS_LOWER_PERCENTILE = 0.5
PS_UPPER_PERCENTILE = 99.5


# OUTPUT PATHS

OUTPUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUTPUT_DIR / "figures"

COEFFICIENTS_JSON = OUTPUT_DIR / "ps_coefficients.json"
COEFFICIENTS_CSV = OUTPUT_DIR / "ps_coefficients.csv"
DIAGNOSTICS_CSV = OUTPUT_DIR / "ps_diagnostics.csv"
SUMMARY_CSV = OUTPUT_DIR / "ps_calibration_summary.csv"
CALIBRATION_PKL = OUTPUT_DIR / "ps_calibration_full.pkl"


# RANDOMLY GENERATE SLOPE COEFFICIENTS

def random_slopes(rng):
    """Generate candidate slope coefficients."""

    return {
        "X1": float(rng.uniform(0.10, 0.50)),
        "X2": float(rng.uniform(0.10, 0.50)),
        "X3": float(rng.uniform(0.10, 0.50)),
        "X4": float(rng.uniform(0.10, 0.50)),
        "X5": float(rng.uniform(0.10, 0.40)),

        "X6": float(rng.uniform(0.10, 0.50)),
        "X7": float(rng.uniform(0.10, 0.50)),
        
        "X1_X2": float(rng.uniform(0.05, 0.30)),
        "X3_X6": float(rng.uniform(0.05, 0.30)),
    }


# TRUE LOGISTIC LINEAR PREDICTOR

def calculate_eta(X, beta):
    """
    eta(X) = beta0
             + beta1*X1 + ... + beta7*X7
             + beta12*X1*X2
             + beta36*X3*X6
    """

    required = [f"X{i}" for i in range(1, 8)]
    missing = [col for col in required if col not in X.columns]

    if missing:
        raise ValueError(f"Missing covariate columns: {missing}")

    x1 = X["X1"].to_numpy()
    x2 = X["X2"].to_numpy()
    x3 = X["X3"].to_numpy()
    x4 = X["X4"].to_numpy()
    x5 = X["X5"].to_numpy()
    x6 = X["X6"].to_numpy()
    x7 = X["X7"].to_numpy()

    eta = (
        beta["beta0"]
        + beta["X1"] * x1
        + beta["X2"] * x2
        + beta["X3"] * x3
        + beta["X4"] * x4
        + beta["X5"] * x5
        + beta["X6"] * x6
        + beta["X7"] * x7
        + beta["X1_X2"] * x1 * x2
        + beta["X3_X6"] * x3 * x6
    )

    return np.asarray(eta, dtype=float)


# TRUE PROPENSITY SCORES

def calculate_propensity_score(eta):
    """Unclipped logistic propensity scores."""

    return np.asarray(expit(eta), dtype=float)


# CALIBRATE INTERCEPT

def calibrate_intercept(X_ref, slopes, target=TARGET_PREVALENCE):
    """
    Find beta0 such that mean(expit(beta0 + eta_slopes)) = target.
    """

    beta_without_intercept = {
        **slopes,
        "beta0": 0.0,
    }

    eta_slopes = calculate_eta(X_ref, beta_without_intercept)

    def objective(beta0):
        return float(
            calculate_propensity_score(
                beta0 + eta_slopes
            ).mean() - target
        )

    lower, upper = -30.0, 30.0

    if objective(lower) > 0 or objective(upper) < 0:
        raise RuntimeError(
            "Could not bracket intercept root. "
            "Check the target and covariate distribution."
        )

    return float(brentq(objective, lower, upper))


# GENERATE TREATMENT ASSIGNMENT

def generate_treatment(e, rng):
    """Generate D_i ~ Bernoulli(e_i)."""

    e = np.asarray(e, dtype=float)

    if np.any(~np.isfinite(e)) or np.any((e < 0) | (e > 1)):
        raise ValueError("Propensity scores must lie in [0, 1].")

    return rng.binomial(1, e).astype(int)


# CALCULATE DIAGNOSTICS

def calculate_diagnostics(e, D):
    """Calculate propensity score and overlap diagnostics."""

    e = np.asarray(e, dtype=float)
    D = np.asarray(D, dtype=int)

    if len(e) == 0 or len(e) != len(D):
        raise ValueError("e and D must be non-empty and have equal lengths.")

    if np.any(~np.isfinite(e)):
        raise ValueError("Propensity scores contain non-finite values.")

    if not np.all(np.isin(D, [0, 1])):
        raise ValueError("Treatment must contain only 0 and 1.")

    treated = e[D == 1]
    control = e[D == 0]

    treated_n = len(treated)
    control_n = len(control)

    if treated_n > 0 and control_n > 0:

        overlap_lower = max(treated.min(), control.min())
        overlap_upper = min(treated.max(), control.max())

        overlap_width = max(
            float(overlap_upper - overlap_lower),
            0.0
        )

        bins = np.linspace(0.0, 1.0, HISTOGRAM_BINS + 1)

        treated_hist = (
            np.histogram(treated, bins=bins)[0] / treated_n
        )

        control_hist = (
            np.histogram(control, bins=bins)[0] / control_n
        )

        overlap_coefficient = float(
            np.minimum(treated_hist, control_hist).sum()
        )

    else:
        overlap_lower = np.nan
        overlap_upper = np.nan
        overlap_width = 0.0
        overlap_coefficient = 0.0

    diagnostics = {
        "treatment_rate": float(D.mean()),
        "treated_n": int(treated_n),
        "control_n": int(control_n),
        "ps_min": float(e.min()),
        "ps_max": float(e.max()),
        "ps_p_low": float(
            np.percentile(e, PS_LOWER_PERCENTILE)
        ),
        "ps_p_high": float(
            np.percentile(e, PS_UPPER_PERCENTILE)
        ),
        "ps_mean": float(e.mean()),
        "ps_sd": float(e.std()),
        "overlap_lower": float(overlap_lower),
        "overlap_upper": float(overlap_upper),
        "overlap_width": float(overlap_width),
        "overlap_coefficient": float(overlap_coefficient),
        "extreme_ps_fraction": float(
            np.mean((e < 0.05) | (e > 0.95))
        ),
    }

    return diagnostics


# ACCEPTANCE CRITERIA

def diagnostics_are_acceptable(d):
    """
    Accept only if all predefined conditions are satisfied.

    Note: overlap width alone is not sufficient evidence of positivity.
    The histogram overlap criterion is an additional screening measure.
    """

    return bool(
        MIN_TREATMENT_RATE <= d["ps_mean"] <= MAX_TREATMENT_RATE
        and d["treated_n"] > 0
        and d["control_n"] > 0
        and d["overlap_width"] >= MIN_OVERLAP_WIDTH
        and d["overlap_coefficient"] >= MIN_HISTOGRAM_OVERLAP
        and d["extreme_ps_fraction"] <= MAX_EXTREME_PROP
    )


# INTERACTION DIAGNOSTIC

def interaction_contribution(X, beta):
    """Correlation between full eta and eta without interactions."""

    eta_full = calculate_eta(X, beta)

    beta_main_only = {
        **beta,
        "X1_X2": 0.0,
        "X3_X6": 0.0,
    }

    eta_main = calculate_eta(X, beta_main_only)

    corr = np.corrcoef(eta_full, eta_main)[0, 1]

    return float(corr) if np.isfinite(corr) else np.nan


# CALIBRATE ONE SCENARIO

def calibrate_coefficients(X_ref, seed, structure_label):
    """
    Randomly generate slopes, calibrate intercept, evaluate diagnostics,
    and retain the first acceptable coefficient set.
    """

    rng = np.random.default_rng(seed)

    # A separate reproducible treatment-assignment stream.
    treatment_rng = np.random.default_rng(seed + 1_000_000)

    for attempt in range(1, MAX_ATTEMPTS + 1):

        slopes = random_slopes(rng)

        beta0 = calibrate_intercept(X_ref, slopes)

        beta = {
            "beta0": beta0,
            **slopes,
        }

        eta = calculate_eta(X_ref, beta)
        e = calculate_propensity_score(eta)

        D = generate_treatment(e, treatment_rng)

        diagnostics = calculate_diagnostics(e, D)

        if diagnostics_are_acceptable(diagnostics):

            diagnostics["interaction_corr"] = (
                interaction_contribution(X_ref, beta)
            )

            print(
                f"\nAccepted {structure_label} coefficients "
                f"after {attempt} attempts."
            )

            print(f"Intercept: {beta0:.6f}")
            print(f"Mean PS: {diagnostics['ps_mean']:.6f}")
            print(
                "Histogram overlap: "
                f"{diagnostics['overlap_coefficient']:.4f}"
            )
            print(
                "Extreme PS fraction: "
                f"{diagnostics['extreme_ps_fraction']:.4f}"
            )

            return {
                "coefficients": beta.copy(),
                "diagnostics": diagnostics.copy(),
                "attempt": attempt,
                "reference_ps": e.copy(),
                "reference_treatment": D.copy(),
            }

    raise RuntimeError(
        f"No acceptable coefficient set found for {structure_label} "
        f"after {MAX_ATTEMPTS} attempts. Review thresholds and ranges."
    )


# PRINT RESULTS

def print_dictionary(values, title):

    print(f"\n{title}")
    print("-" * 65)

    for name, value in values.items():

        if isinstance(value, (float, np.floating)):
            print(f"{name:28s} = {value:.5f}")
        else:
            print(f"{name:28s} = {value}")


# PLOTS

def plot_ps_overlap(e, D, diagnostics, label, output_path):

    fig, ax = plt.subplots(figsize=(7.5, 4.8))

    bins = np.linspace(0.0, 1.0, HISTOGRAM_BINS + 1)

    ax.hist(
        e[D == 0],
        bins=bins,
        alpha=0.55,
        edgecolor="white",
        label=f"Control (n={np.sum(D == 0)})",
    )

    ax.hist(
        e[D == 1],
        bins=bins,
        alpha=0.55,
        edgecolor="white",
        label=f"Treated (n={np.sum(D == 1)})",
    )

    lo = diagnostics["overlap_lower"]
    hi = diagnostics["overlap_upper"]

    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        ax.axvspan(
            lo,
            hi,
            alpha=0.12,
            label=f"Range overlap [{lo:.2f}, {hi:.2f}]",
        )

    ax.set_title(
        f"True logistic propensity scores — {label}\n"
        f"Histogram overlap = "
        f"{diagnostics['overlap_coefficient']:.3f}"
    )

    ax.set_xlabel("True propensity score e(X)")
    ax.set_ylabel("Frequency")
    ax.set_xlim(0, 1)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_coefficients(beta, label, output_path):

    fig, ax = plt.subplots(figsize=(9, 4.8))

    ax.bar(list(beta.keys()), list(beta.values()))

    ax.set_title(f"True PS coefficients — {label}")
    ax.set_xlabel("Coefficient")
    ax.set_ylabel("Value")
    ax.axhline(0, linewidth=0.8)
    ax.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_interaction_coefficients(beta, label, output_path):

    names = ["X1_X2", "X3_X6"]
    labels = ["X1 × X2", "X3 × X6"]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.bar(labels, [beta[name] for name in names])

    ax.set_title(f"True PS interaction coefficients — {label}")
    ax.set_ylabel("Coefficient value")
    ax.axhline(0, linewidth=0.8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_coefficient_comparison(beta_ind, beta_corr, output_path):

    names = list(beta_ind.keys())
    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        x - width / 2,
        [beta_ind[name] for name in names],
        width,
        label="Independent",
    )

    ax.bar(
        x + width / 2,
        [beta_corr[name] for name in names],
        width,
        label="Correlated",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_xlabel("Coefficient")
    ax.set_ylabel("Coefficient value")
    ax.set_title("True PS coefficients: independent vs correlated")
    ax.axhline(0, linewidth=0.8)
    ax.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


# MAIN PROGRAM

def main():

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("GENERATING REFERENCE DATA")
    print("=" * 70)

    X_ref_ind = generate_independent_covariates(
        n=REFERENCE_N,
        p=P,
        seed=RANDOM_SEED,
    )

    X_ref_corr, Sigma_ref = generate_correlated_covariates(
        n=REFERENCE_N,
        p=P,
        seed=RANDOM_SEED,
    )

    # Ensure DataFrame input and expected column names.
    if not isinstance(X_ref_ind, pd.DataFrame):
        X_ref_ind = pd.DataFrame(
            X_ref_ind,
            columns=[f"X{i}" for i in range(1, P + 1)],
        )

    if not isinstance(X_ref_corr, pd.DataFrame):
        X_ref_corr = pd.DataFrame(
            X_ref_corr,
            columns=[f"X{i}" for i in range(1, P + 1)],
        )

    # Check covariates required by the true PS model.
    required = [f"X{i}" for i in range(1, 8)]

    for label, X in [
        ("independent", X_ref_ind),
        ("correlated", X_ref_corr),
    ]:

        missing = [name for name in required if name not in X.columns]

        if missing:
            raise ValueError(
                f"{label} generator is missing columns: {missing}"
            )

    print("\nCalibrating independent scenario...")

    result_ind = calibrate_coefficients(
        X_ref_ind,
        RANDOM_SEED,
        "independent",
    )

    print("\nCalibrating correlated scenario...")

    result_corr = calibrate_coefficients(
        X_ref_corr,
        RANDOM_SEED + 1,
        "correlated",
    )

    beta_ind = result_ind["coefficients"]
    beta_corr = result_corr["coefficients"]

    diag_ind = result_ind["diagnostics"]
    diag_corr = result_corr["diagnostics"]

    print_dictionary(beta_ind, "TRUE PS COEFFICIENTS — INDEPENDENT")
    print_dictionary(beta_corr, "TRUE PS COEFFICIENTS — CORRELATED")

    print_dictionary(diag_ind, "DIAGNOSTICS — INDEPENDENT")
    print_dictionary(diag_corr, "DIAGNOSTICS — CORRELATED")

    # -----------------------------------------------------------------
    # SAVE FIGURES
    # -----------------------------------------------------------------

    plot_ps_overlap(
        result_ind["reference_ps"],
        result_ind["reference_treatment"],
        diag_ind,
        "independent covariates",
        FIG_DIR / "ps_overlap_independent.png",
    )

    plot_ps_overlap(
        result_corr["reference_ps"],
        result_corr["reference_treatment"],
        diag_corr,
        "correlated covariates",
        FIG_DIR / "ps_overlap_correlated.png",
    )

    plot_coefficients(
        beta_ind,
        "independent covariates",
        FIG_DIR / "coefficients_true_ps_independent.png",
    )

    plot_coefficients(
        beta_corr,
        "correlated covariates",
        FIG_DIR / "coefficients_true_ps_correlated.png",
    )

    plot_interaction_coefficients(
        beta_ind,
        "independent covariates",
        FIG_DIR / "interaction_coefficients_independent.png",
    )

    plot_interaction_coefficients(
        beta_corr,
        "correlated covariates",
        FIG_DIR / "interaction_coefficients_correlated.png",
    )

    plot_coefficient_comparison(
        beta_ind,
        beta_corr,
        FIG_DIR / "coefficients_comparison.png",
    )

    # -----------------------------------------------------------------
    # SAVE COEFFICIENTS CSV
    # -----------------------------------------------------------------

    coefficient_rows = []

    for structure, beta in [
        ("Independent", beta_ind),
        ("Correlated", beta_corr),
    ]:

        for term, coefficient in beta.items():

            coefficient_rows.append({
                "covariate_structure": structure,
                "term": term,
                "coefficient": float(coefficient),
            })

    pd.DataFrame(coefficient_rows).to_csv(
        COEFFICIENTS_CSV,
        index=False,
    )

    # -----------------------------------------------------------------
    # SAVE DIAGNOSTICS CSV
    # -----------------------------------------------------------------

    pd.DataFrame([
        {"covariate_structure": "Independent", **diag_ind},
        {"covariate_structure": "Correlated", **diag_corr},
    ]).to_csv(DIAGNOSTICS_CSV, index=False)

    # -----------------------------------------------------------------
    # SAVE SUMMARY CSV
    # -----------------------------------------------------------------

    summary = {
        "reference_n": REFERENCE_N,
        "random_seed": RANDOM_SEED,
        "independent_seed": RANDOM_SEED,
        "correlated_seed": RANDOM_SEED + 1,
        "independent_attempt": result_ind["attempt"],
        "correlated_attempt": result_corr["attempt"],
        "target_prevalence": TARGET_PREVALENCE,
        "independent_ps_mean": diag_ind["ps_mean"],
        "correlated_ps_mean": diag_corr["ps_mean"],
        "min_treatment_rate": MIN_TREATMENT_RATE,
        "max_treatment_rate": MAX_TREATMENT_RATE,
        "min_overlap_width": MIN_OVERLAP_WIDTH,
        "min_histogram_overlap": MIN_HISTOGRAM_OVERLAP,
        "max_extreme_ps_fraction": MAX_EXTREME_PROP,
        "ps_lower_percentile": PS_LOWER_PERCENTILE,
        "ps_upper_percentile": PS_UPPER_PERCENTILE,
        "propensity_link": "logistic",
        "propensity_clipping": "none",
        "different_coefficients": True,
        "fixed_coefficients": True,
        "intercept_calibrated": True,
        "interaction_terms": "X1_X2;X3_X6",
        "monte_carlo_sample_sizes": ",".join(
            map(str, MONTE_CARLO_SAMPLE_SIZES)
        ),
    }

    pd.DataFrame([summary]).to_csv(
        SUMMARY_CSV,
        index=False,
    )

    # -----------------------------------------------------------------
    # SAVE JSON
    # -----------------------------------------------------------------

    json_output = {
        "independent": {
            "coefficients": beta_ind,
            "diagnostics": diag_ind,
            "attempt": result_ind["attempt"],
        },
        "correlated": {
            "coefficients": beta_corr,
            "diagnostics": diag_corr,
            "attempt": result_corr["attempt"],
        },
        "calibration": {
            **summary,
            "interaction_terms": [
                "X1_X2",
                "X3_X6",
            ],
            "note": (
                "Slopes were randomly generated, the intercept was "
                "calibrated, and candidate sets were screened against "
                "predefined criteria. Accepted coefficients are fixed "
                "within each covariate structure."
            ),
        },
    }

    with open(COEFFICIENTS_JSON, "w", encoding="utf-8") as file:
        json.dump(
            json_output,
            file,
            indent=2,
            allow_nan=False,
        )

    # -----------------------------------------------------------------
    # SAVE PKL
    # -----------------------------------------------------------------

    # Contains accepted coefficients, diagnostics, attempts, reference PS,
    # treatment draws, covariance matrix, and calibration settings.
    # It does not contain the full reference covariate DataFrames.
    pkl_results = {
        "independent": {
            "coefficients": beta_ind,
            "diagnostics": diag_ind,
            "attempt": result_ind["attempt"],
            "covariate_structure": "independent",
            "reference_ps": result_ind["reference_ps"],
            "reference_treatment": result_ind["reference_treatment"],
        },
        "correlated": {
            "coefficients": beta_corr,
            "diagnostics": diag_corr,
            "attempt": result_corr["attempt"],
            "covariate_structure": "correlated",
            "sigma": np.asarray(Sigma_ref),
            "reference_ps": result_corr["reference_ps"],
            "reference_treatment": result_corr["reference_treatment"],
        },
        "calibration_settings": summary,
    }

    with open(CALIBRATION_PKL, "wb") as file:
        pickle.dump(
            pkl_results,
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    # -----------------------------------------------------------------
    # FINAL SUMMARY
    # -----------------------------------------------------------------

    print("\n" + "=" * 70)
    print("LOGISTIC PS CALIBRATION COMPLETED")
    print("=" * 70)

    print(f"Reference sample size: {REFERENCE_N}")
    print(f"Independent mean PS: {diag_ind['ps_mean']:.6f}")
    print(f"Correlated mean PS: {diag_corr['ps_mean']:.6f}")
    print(f"Independent attempts: {result_ind['attempt']}")
    print(f"Correlated attempts: {result_corr['attempt']}")

    print("\nSaved files:")

    print(f"  {COEFFICIENTS_CSV}")
    print(f"  {DIAGNOSTICS_CSV}")
    print(f"  {SUMMARY_CSV}")
    print(f"  {COEFFICIENTS_JSON}")
    print(f"  {CALIBRATION_PKL}")
    print(f"  {FIG_DIR}")

    print("\nCoefficients are fixed within each scenario.")
    print("Inspect diagnostic CSV files and overlap histograms before")
    print("using the coefficients in the main Monte Carlo study.")


if __name__ == "__main__":
    main()