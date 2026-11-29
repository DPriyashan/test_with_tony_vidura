"""
eda.py

Exploratory data analysis for all generated Monte Carlo datasets.

Design:
    Covariate structures: independent, correlated
    Outcome settings: S1, S2, S3, S4 (see generate_cate.py)
    Sample sizes: 500, 2500, 5000

Total datasets: 2 x 4 x 3 = 24.

For each dataset, this script produces:
    1. Covariate correlation matrix (PNG + CSV)
    2. Pairwise covariate correlations (CSV)
    3. Covariate histograms (12-panel grid)
    4. Covariate boxplots (12-panel grid)
    5. Treatment-wise distributions of observed Y, true CATE and true PS
    6. Treatment-wise descriptive statistics for Y, true CATE and true PS
    7. Descriptive statistics for X1-X12, true PS, true CATE and Y:
       minimum, maximum, mean, median, sample variance and sample SD
       for the full sample, control group and treated group
    8. VIF analysis for X1-X12, including a VIF plot and CSV
    9. Random Forest feature importance for predicting D and Y
   10. Permutation importance for predicting D and Y

Across all datasets, this script produces:
   11. Treatment-wise distribution grids for Y, true CATE and true PS
       (one grid per setting)
   12. Combined descriptive-statistics CSV
   13. Combined VIF CSV
   14. Combined multicollinearity summary CSV

Inputs:
    generate_treatment.py
    generate_cate.py
    ps_coefficients.json
    cate_coefficients.json (if required by generate_cate.py)
    generated_datasets/dataset_<structure>_<setting>_n<n>.csv

The true propensity score is recalculated using the fixed true PS model.
The true CATE is recalculated using the fixed outcome coefficients.
Neither true PS nor true CATE is estimated from the observed outcomes.

Important:
    - VIF is calculated using ONLY X1-X12.
    - VIF thresholds (5 and 10) are descriptive rules of thumb, not strict tests.
    - Random Forest feature importance is exploratory.
    - Permutation importance below is calculated on the training data and
      should not be interpreted as out-of-sample predictive importance.
"""

from pathlib import Path
import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance

from generate_treatment import true_propensity_score
from generate_cate import true_cate


# ============================================================
# 1. CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
GENERATED_DIR = SCRIPT_DIR / "generated_datasets"
EDA_DIR = SCRIPT_DIR / "eda_outputs"

SCENARIOS = ["independent", "correlated"]
CATE_SETTINGS = ["S1", "S2", "S3", "S4"]
SAMPLE_SIZES = [500, 2500, 5000]

P = 12
COVARIATE_COLS = [f"X{i}" for i in range(1, P + 1)]

RNG_SEED = 42
PERMUTATION_REPEATS = 10
N_ESTIMATORS = 300

TREATMENT_COLORS = {
    0: "steelblue",
    1: "darkorange",
}

TREATMENT_LABELS = {
    0: "Control (D=0)",
    1: "Treated (D=1)",
}

# Variables for descriptive statistics.
SUMMARY_VARIABLES = COVARIATE_COLS + ["PS_true", "CATE_true", "Y"]


# ============================================================
# 2. LOAD, VALIDATE AND RECONSTRUCT TRUE PS / CATE
# ============================================================

def load_dataset(scenario, setting, n):
    """Load one dataset, validate it, and add true PS and true CATE."""

    filepath = GENERATED_DIR / f"dataset_{scenario}_{setting}_n{n}.csv"

    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{filepath}\n\n"
            "Check that generate_datasets_by_n.py has run successfully "
            "and that GENERATED_DIR is correct."
        )

    df = pd.read_csv(filepath)

    required_cols = COVARIATE_COLS + ["D", "Y"]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"{filepath.name} is missing required columns: {missing}")

    if df.empty:
        raise ValueError(f"{filepath.name} contains no observations.")

    numeric_cols = COVARIATE_COLS + ["D", "Y"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if not np.isfinite(df[numeric_cols].to_numpy(dtype=float)).all():
        raise ValueError(f"{filepath.name} contains NaN or infinite values.")

    if not set(df["D"].unique()).issubset({0, 1}):
        raise ValueError(f"{filepath.name}: D must contain only 0 and 1.")

    if df["D"].nunique() != 2:
        raise ValueError(
            f"{filepath.name}: both treatment groups D=0 and D=1 are required."
        )

    if len(df) != n:
        warnings.warn(
            f"{filepath.name} has {len(df)} rows; expected n={n}.",
            RuntimeWarning,
        )

    # Recalculate true propensity scores using the known, fixed DGP.
    ps_true = np.asarray(
        true_propensity_score(df[COVARIATE_COLS], scenario), dtype=float
    )

    if (
        not np.isfinite(ps_true).all()
        or np.any((ps_true < 0) | (ps_true > 1))
    ):
        raise ValueError(f"{filepath.name}: invalid true propensity scores.")

    # Recalculate true CATE from the known, fixed outcome DGP.
    cate_true = np.asarray(
        true_cate(df[COVARIATE_COLS], setting), dtype=float
    )

    if not np.isfinite(cate_true).all():
        raise ValueError(f"{filepath.name}: true CATE contains invalid values.")

    # Compare with stored CATE if present, then use recalculated truth.
    if "CATE_true" in df.columns:
        saved_cate = pd.to_numeric(df["CATE_true"], errors="coerce").to_numpy()
        if saved_cate.shape == cate_true.shape and not np.allclose(
            saved_cate, cate_true, rtol=1e-7, atol=1e-8, equal_nan=True
        ):
            warnings.warn(
                f"{filepath.name}: stored CATE_true differs from the value "
                "recalculated from generate_cate.py. Recalculated CATE is used.",
                RuntimeWarning,
            )

    # Compare stored true PS if present, then use recalculated truth.
    if "PS_true" in df.columns:
        saved_ps = pd.to_numeric(df["PS_true"], errors="coerce").to_numpy()
        if saved_ps.shape == ps_true.shape and not np.allclose(
            saved_ps, ps_true, rtol=1e-7, atol=1e-8, equal_nan=True
        ):
            warnings.warn(
                f"{filepath.name}: stored PS_true differs from the value "
                "recalculated from generate_treatment.py. Recalculated PS is used.",
                RuntimeWarning,
            )

    df["PS_true"] = ps_true
    df["CATE_true"] = cate_true

    return df


# ============================================================
# 3. CORRELATION MATRIX
# ============================================================

def plot_correlation_matrix(df, output_dir):
    """Save Pearson correlation matrix as CSV and heatmap PNG."""

    corr = df[COVARIATE_COLS].corr(method="pearson")
    corr.to_csv(output_dir / "correlation_matrix.csv")

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(np.arange(len(COVARIATE_COLS)))
    ax.set_yticks(np.arange(len(COVARIATE_COLS)))
    ax.set_xticklabels(COVARIATE_COLS, rotation=45, ha="right")
    ax.set_yticklabels(COVARIATE_COLS)
    ax.set_title("Pearson Correlation Matrix (X1-X12)")

    for i in range(len(COVARIATE_COLS)):
        for j in range(len(COVARIATE_COLS)):
            value = corr.iloc[i, j]
            if np.isfinite(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7)

    fig.colorbar(image, ax=ax, label="Pearson correlation")
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return corr


# ============================================================
# 4. PAIRWISE CORRELATIONS
# ============================================================

def save_pairwise_correlations(corr, output_dir):
    """Save unique covariate pairs, sorted by absolute correlation."""

    pairs = []
    cols = corr.columns.tolist()

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            value = corr.iloc[i, j]
            pairs.append({
                "variable_1": cols[i],
                "variable_2": cols[j],
                "correlation": float(value),
                "absolute_correlation": float(abs(value)),
            })

    pairs_df = (
        pd.DataFrame(pairs)
        .sort_values("absolute_correlation", ascending=False)
        .reset_index(drop=True)
    )

    pairs_df.to_csv(output_dir / "pairwise_correlations.csv", index=False)
    return pairs_df


# ============================================================
# 5. COVARIATE HISTOGRAMS AND BOXPLOTS
# ============================================================

def plot_histograms(df, output_dir):
    """Plot X1-X12 histograms in a 3x4 grid."""

    fig, axes = plt.subplots(3, 4, figsize=(16, 10))

    for ax, col in zip(axes.flat, COVARIATE_COLS):
        ax.hist(df[col], bins=30, edgecolor="white")
        ax.set_title(col)
        ax.set_xlabel(col)
        ax.set_ylabel("Frequency")
        ax.grid(axis="y", alpha=0.15)

    fig.suptitle("Covariate Histograms (X1-X12)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_dir / "histograms.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_boxplots(df, output_dir):
    """Plot X1-X12 boxplots in a 3x4 grid."""

    fig, axes = plt.subplots(3, 4, figsize=(16, 10))

    for ax, col in zip(axes.flat, COVARIATE_COLS):
        ax.boxplot(df[col].to_numpy(), vert=True)
        ax.set_title(col)
        ax.set_ylabel("Value")
        ax.grid(axis="y", alpha=0.15)

    fig.suptitle("Covariate Boxplots (X1-X12)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_dir / "boxplots.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 6. TREATMENT-WISE OUTCOME, CATE AND TRUE PS DISTRIBUTIONS
# ============================================================

def plot_treatmentwise_distributions(df, output_dir, scenario, setting, n):
    """Create a 2x3 grid of Y, true CATE and true PS distributions."""

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    variables = [
        ("Y", "Observed outcome Y"),
        ("CATE_true", "True CATE"),
        ("PS_true", "True propensity score"),
    ]

    for col_index, (variable, label) in enumerate(variables):
        ax_hist = axes[0, col_index]
        ax_box = axes[1, col_index]

        for d in [0, 1]:
            values = df.loc[df["D"] == d, variable].to_numpy(dtype=float)
            ax_hist.hist(
                values, bins=30, density=True, alpha=0.48,
                color=TREATMENT_COLORS[d], label=TREATMENT_LABELS[d]
            )

        ax_hist.set_title(f"{label}: distribution by treatment")
        ax_hist.set_xlabel(label)
        ax_hist.set_ylabel("Density")
        ax_hist.legend(fontsize=8)
        ax_hist.grid(axis="y", alpha=0.15)

        groups = [
            df.loc[df["D"] == d, variable].to_numpy(dtype=float)
            for d in [0, 1]
        ]
        ax_box.boxplot(groups)
        ax_box.set_xticks([1, 2])
        ax_box.set_xticklabels(["Control (D=0)", "Treated (D=1)"])
        ax_box.set_title(f"{label}: boxplots by treatment")
        ax_box.set_ylabel(label)
        ax_box.grid(axis="y", alpha=0.15)

    fig.suptitle(
        f"Treatment-wise distributions | {scenario} | {setting} | n={n}",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    filepath = output_dir / "treatmentwise_Y_CATE_PS_distributions.png"
    fig.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {filepath.name}")


# ============================================================
# 7. DESCRIPTIVE STATISTICS FOR ALL VARIABLES
# ============================================================

def save_descriptive_statistics(df, output_dir, scenario, setting, n):
    """Save min, max, mean, median, sample variance and sample SD.

    Statistics are calculated for:
        - All individuals
        - Control group (D=0)
        - Treated group (D=1)

    Variables: X1-X12, PS_true, CATE_true and Y.
    """

    groups = {
        "All individuals": df,
        "Control (D=0)": df.loc[df["D"] == 0],
        "Treated (D=1)": df.loc[df["D"] == 1],
    }

    rows = []
    for group_name, group_df in groups.items():
        for variable in SUMMARY_VARIABLES:
            values = group_df[variable].to_numpy(dtype=float)
            count = len(values)

            rows.append({
                "structure": scenario,
                "setting": setting,
                "sample_size": n,
                "group": group_name,
                "variable": variable,
                "count": count,
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "variance": float(np.var(values, ddof=1)) if count > 1 else np.nan,
                "standard_deviation": float(np.std(values, ddof=1)) if count > 1 else np.nan,
            })

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "descriptive_statistics.csv", index=False)
    return summary


def save_treatmentwise_summary(df, output_dir):
    """Save expanded descriptive statistics for Y, true CATE and true PS by D."""

    rows = []
    for d in [0, 1]:
        group = df.loc[df["D"] == d]
        for variable in ["Y", "CATE_true", "PS_true"]:
            values = group[variable].to_numpy(dtype=float)
            rows.append({
                "treatment_group": d,
                "group_label": TREATMENT_LABELS[d],
                "variable": variable,
                "count": len(values),
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "variance": float(np.var(values, ddof=1)) if len(values) > 1 else np.nan,
                "standard_deviation": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
                "q25": float(np.percentile(values, 25)),
                "q75": float(np.percentile(values, 75)),
            })

    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "treatmentwise_summary.csv", index=False)
    return summary


# ============================================================
# 8. MULTICOLLINEARITY: PEARSON CORRELATION AND VIF
# ============================================================

def calculate_vif(df):
    """Calculate VIF for X1-X12 using auxiliary least-squares regressions.

    For each X_j, regress it on the other 11 covariates plus an intercept:
        VIF_j = 1 / (1 - R_j^2).

    Infinite VIF is reported when a variable is perfectly or nearly perfectly
    explained by the remaining covariates. A constant covariate receives NaN.
    """

    X = df[COVARIATE_COLS].to_numpy(dtype=float)
    rows = []

    for j, variable in enumerate(COVARIATE_COLS):
        y = X[:, j]
        tss = float(np.sum((y - np.mean(y)) ** 2))

        if tss <= np.finfo(float).eps:
            rows.append({
                "variable": variable,
                "auxiliary_R_squared": np.nan,
                "VIF": np.nan,
                "assessment": "Constant or near-constant variable",
            })
            continue

        x_other = np.delete(X, j, axis=1)
        design = np.column_stack([np.ones(len(X)), x_other])
        coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
        residuals = y - design @ coefficients
        rss = float(np.sum(residuals ** 2))

        r_squared = 1.0 - rss / tss
        r_squared = float(np.clip(r_squared, 0.0, 1.0))

        if 1.0 - r_squared <= 1e-10:
            vif = np.inf
            assessment = "Perfect or near-perfect multicollinearity"
        else:
            vif = 1.0 / (1.0 - r_squared)
            if vif >= 10:
                assessment = "High VIF (rule of thumb: >= 10)"
            elif vif >= 5:
                assessment = "Potentially elevated VIF (5 to < 10)"
            else:
                assessment = "No major VIF indication (< 5)"

        rows.append({
            "variable": variable,
            "auxiliary_R_squared": r_squared,
            "VIF": float(vif),
            "assessment": assessment,
        })

    return (
        pd.DataFrame(rows)
        .sort_values("VIF", ascending=False, na_position="last")
        .reset_index(drop=True)
    )


def plot_vif(vif_df, output_dir, scenario, setting, n):
    """Plot VIF values, with reference lines at 5 and 10."""

    plot_df = vif_df.copy()
    finite = plot_df.loc[np.isfinite(plot_df["VIF"]), "VIF"]
    max_finite = float(finite.max()) if not finite.empty else 10.0
    cap = max(12.0, max_finite * 1.10)

    display_values = [
        min(float(value), cap) if np.isfinite(value) else cap
        for value in plot_df["VIF"]
    ]

    fig, ax = plt.subplots(figsize=(9, 6))
    positions = np.arange(len(plot_df))
    ax.barh(positions, display_values, color="steelblue", alpha=0.85)
    ax.set_yticks(positions)
    ax.set_yticklabels(plot_df["variable"])
    ax.invert_yaxis()
    ax.axvline(5, color="darkorange", linestyle="--", label="VIF = 5")
    ax.axvline(10, color="red", linestyle="--", label="VIF = 10")

    for position, value in enumerate(plot_df["VIF"]):
        if np.isinf(value):
            ax.text(cap, position, "  ∞", va="center")

    ax.set_xlim(0, cap * 1.15)
    ax.set_xlabel("Variance Inflation Factor (VIF)")
    ax.set_ylabel("Covariate")
    ax.set_title(f"VIF multicollinearity assessment | {scenario} | {setting} | n={n}")
    ax.legend()
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "vif_plot.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_multicollinearity_analysis(df, output_dir, scenario, setting, n):
    """Save individual VIF results and dataset-level diagnostics."""

    vif_df = calculate_vif(df)
    vif_df.to_csv(output_dir / "vif_results.csv", index=False)
    plot_vif(vif_df, output_dir, scenario, setting, n)

    corr = df[COVARIATE_COLS].corr().abs().to_numpy()
    np.fill_diagonal(corr, np.nan)
    max_pairwise = float(np.nanmax(corr))

    valid_vif = vif_df["VIF"].dropna()
    max_vif = float(valid_vif.max()) if not valid_vif.empty else np.nan

    summary = pd.DataFrame([{
        "structure": scenario,
        "setting": setting,
        "sample_size": n,
        "maximum_absolute_pairwise_correlation": max_pairwise,
        "maximum_VIF": max_vif,
        "number_VIF_above_5": int((vif_df["VIF"] > 5).sum()),
        "number_VIF_above_10": int((vif_df["VIF"] > 10).sum()),
        "number_infinite_VIF": int(np.isinf(vif_df["VIF"]).sum()),
    }])

    summary.to_csv(output_dir / "multicollinearity_summary.csv", index=False)
    return vif_df, summary


# ============================================================
# 9. RANDOM FOREST FEATURE IMPORTANCE
# ============================================================

def fit_random_forest(df, target_col, task, seed=RNG_SEED):
    """Fit a Random Forest using X1-X12 to predict D or Y."""

    X = df[COVARIATE_COLS]
    y = df[target_col]

    if task == "classification":
        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            random_state=seed,
            n_jobs=-1,
        )
    elif task == "regression":
        model = RandomForestRegressor(
            n_estimators=N_ESTIMATORS,
            random_state=seed,
            n_jobs=-1,
        )
    else:
        raise ValueError("task must be 'classification' or 'regression'.")

    model.fit(X, y)
    return model, X, y


def plot_feature_importance(df, target_col, output_dir, label, task, seed=RNG_SEED):
    """Save impurity-based Random Forest feature importance."""

    model, X, y = fit_random_forest(df, target_col, task, seed)

    importance_df = pd.DataFrame({
        "variable": COVARIATE_COLS,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    importance_df.to_csv(output_dir / f"feature_importance_{label}.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    plot_df = importance_df.iloc[::-1]
    ax.barh(plot_df["variable"], plot_df["importance"], color="darkorange")
    ax.set_xlabel("Random Forest impurity-based importance")
    ax.set_title(f"Feature importance for predicting {target_col}")
    ax.grid(axis="x", alpha=0.15)
    fig.tight_layout()
    fig.savefig(output_dir / f"feature_importance_{label}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return model, X, y, importance_df


# ============================================================
# 10. PERMUTATION IMPORTANCE
# ============================================================

def plot_permutation_importance(
    model, X, y, output_dir, label, target_col, task, seed=RNG_SEED
):
    """Calculate and plot in-sample permutation importance (exploratory)."""

    if task == "classification":
        scoring = "accuracy"
    elif task == "regression":
        scoring = "r2"
    else:
        raise ValueError("task must be 'classification' or 'regression'.")

    result = permutation_importance(
        estimator=model,
        X=X,
        y=y,
        scoring=scoring,
        n_repeats=PERMUTATION_REPEATS,
        random_state=seed,
        n_jobs=-1,
    )

    permutation_df = pd.DataFrame({
        "variable": COVARIATE_COLS,
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    permutation_df.to_csv(output_dir / f"permutation_importance_{label}.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 6))
    plot_df = permutation_df.iloc[::-1]
    ax.barh(
        plot_df["variable"],
        plot_df["importance_mean"],
        xerr=plot_df["importance_std"],
        color="seagreen",
        alpha=0.8,
    )

    ax.set_xlabel(
        "Mean decrease in accuracy" if task == "classification"
        else "Mean decrease in R-squared"
    )
    ax.set_title(f"Permutation importance for predicting {target_col}")
    ax.grid(axis="x", alpha=0.15)
    fig.tight_layout()
    fig.savefig(output_dir / f"permutation_importance_{label}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return permutation_df


# ============================================================
# 11. RUN EDA FOR ONE DATASET
# ============================================================

def run_eda_for_dataset(scenario, setting, n):
    """Run all EDA tasks and return summaries for one dataset."""

    print(f"\nRunning EDA: structure={scenario}, setting={setting}, n={n}")

    df = load_dataset(scenario, setting, n)
    output_dir = EDA_DIR / f"{scenario}_{setting}_n{n}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Covariate distributions and correlations.
    corr = plot_correlation_matrix(df, output_dir)
    save_pairwise_correlations(corr, output_dir)
    plot_histograms(df, output_dir)
    plot_boxplots(df, output_dir)

    # Treatment-wise distributions.
    plot_treatmentwise_distributions(df, output_dir, scenario, setting, n)
    treatment_summary = save_treatmentwise_summary(df, output_dir)

    # Full descriptive statistics for all X, PS, CATE and Y variables.
    descriptive_summary = save_descriptive_statistics(
        df, output_dir, scenario, setting, n
    )

    # Multicollinearity among X1-X12 only.
    vif_df, multicollinearity_summary = save_multicollinearity_analysis(
        df, output_dir, scenario, setting, n
    )

    # Treatment prediction feature importance.
    print("  Calculating feature importance for treatment D...")
    model_D, X_D, y_D, _ = plot_feature_importance(
        df, "D", output_dir, "treatment_D", "classification"
    )
    plot_permutation_importance(
        model_D, X_D, y_D, output_dir, "treatment_D", "D", "classification"
    )

    # Observed outcome prediction feature importance.
    print("  Calculating feature importance for outcome Y...")
    model_Y, X_Y, y_Y, _ = plot_feature_importance(
        df, "Y", output_dir, "outcome_Y", "regression"
    )
    plot_permutation_importance(
        model_Y, X_Y, y_Y, output_dir, "outcome_Y", "Y", "regression"
    )

    print(f"  Outputs saved to: {output_dir}")

    return descriptive_summary, treatment_summary, vif_df, multicollinearity_summary


# ============================================================
# 12. GLOBAL DISTRIBUTION GRIDS
# ============================================================

def plot_global_distribution_grid(variable, variable_label, setting):
    """Compare a variable's distributions by D across all datasets."""

    # One grid per setting: columns = covariate structures, rows = n.
    column_scenarios = [(scenario, setting) for scenario in SCENARIOS]

    fig, axes = plt.subplots(
        len(SAMPLE_SIZES), len(column_scenarios),
        figsize=(6 * len(column_scenarios), 4.2 * len(SAMPLE_SIZES)),
        squeeze=False,
    )

    for row, n in enumerate(SAMPLE_SIZES):
        for col, (scenario, setting) in enumerate(column_scenarios):
            ax = axes[row, col]
            df = load_dataset(scenario, setting, n)

            # Add/recalculate the true variable for this global plot.
            if variable == "PS_true":
                values_all = np.asarray(
                    true_propensity_score(df[COVARIATE_COLS], scenario),
                    dtype=float,
                )
                df[variable] = values_all
            elif variable == "CATE_true":
                df[variable] = np.asarray(
                    true_cate(df[COVARIATE_COLS], setting), dtype=float
                )

            for d in [0, 1]:
                values = df.loc[df["D"] == d, variable].dropna().to_numpy(dtype=float)
                ax.hist(
                    values, bins=30, density=True, alpha=0.48,
                    color=TREATMENT_COLORS[d], label=TREATMENT_LABELS[d]
                )

            ax.set_title(f"{scenario.capitalize()} - {setting}, n={n}")
            ax.set_xlabel(variable_label)
            ax.set_ylabel("Density")
            ax.grid(axis="y", alpha=0.15)

            if row == 0 and col == 0:
                ax.legend(fontsize=8)

    fig.suptitle(
        f"{variable_label} distributions by treatment | {setting}",
        fontsize=15,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    filepath = EDA_DIR / f"all_datasets_{variable}_by_treatment_{setting}.png"
    fig.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved global comparison grid: {filepath}")


# ============================================================
# 13. MAIN
# ============================================================

def main():
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    total_datasets = len(SCENARIOS) * len(CATE_SETTINGS) * len(SAMPLE_SIZES)

    print("=" * 72)
    print("EXPLORATORY DATA ANALYSIS")
    print(f"Datasets expected: {total_datasets}")
    print(f"Input directory:   {GENERATED_DIR}")
    print(f"Output directory:  {EDA_DIR}")
    print("=" * 72)

    all_descriptive = []
    all_treatmentwise = []
    all_vif = []
    all_multicollinearity = []

    completed = 0

    for scenario in SCENARIOS:
        for setting in CATE_SETTINGS:
            for n in SAMPLE_SIZES:
                descriptive, treatmentwise, vif, multi = run_eda_for_dataset(
                    scenario=scenario,
                    setting=setting,
                    n=n,
                )

                all_descriptive.append(descriptive)
                all_treatmentwise.append(treatmentwise)

                vif_copy = vif.copy()
                vif_copy["structure"] = scenario
                vif_copy["setting"] = setting
                vif_copy["sample_size"] = n
                all_vif.append(vif_copy)

                all_multicollinearity.append(multi)
                completed += 1

    # Global distribution comparisons: observed Y, true CATE and true PS.
    for setting in CATE_SETTINGS:
        plot_global_distribution_grid("Y", "Observed outcome Y", setting)
        plot_global_distribution_grid("CATE_true", "True CATE", setting)
        plot_global_distribution_grid("PS_true", "True propensity score", setting)

    # Combined CSV files across all 24 datasets.
    pd.concat(all_descriptive, ignore_index=True).to_csv(
        EDA_DIR / "descriptive_statistics_all_datasets.csv", index=False
    )

    pd.concat(all_treatmentwise, ignore_index=True).to_csv(
        EDA_DIR / "treatmentwise_statistics_all_datasets.csv", index=False
    )

    pd.concat(all_vif, ignore_index=True).to_csv(
        EDA_DIR / "vif_all_datasets.csv", index=False
    )

    pd.concat(all_multicollinearity, ignore_index=True).to_csv(
        EDA_DIR / "multicollinearity_all_datasets.csv", index=False
    )

    print("\n" + "=" * 72)
    print("EDA COMPLETED SUCCESSFULLY")
    print(f"Datasets processed: {completed}/{total_datasets}")
    print(f"Results saved in: {EDA_DIR}")
    print("Combined outputs:")
    print("  descriptive_statistics_all_datasets.csv")
    print("  treatmentwise_statistics_all_datasets.csv")
    print("  vif_all_datasets.csv")
    print("  multicollinearity_all_datasets.csv")
    print("  all_datasets_<Y|CATE_true|PS_true>_by_treatment_<setting>.png")
    print("=" * 72)


if __name__ == "__main__":
    main()
