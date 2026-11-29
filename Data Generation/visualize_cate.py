"""
visualize_cate.py

Visualize true CATE for all 24 combinations:
3 sample sizes x 2 covariate structures x 4 CATE settings (S1-S4).

Outputs:
    CATE_visualization/
        histograms/
        boxplots/
        cate_summary_statistics.csv
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "CATE_visualization"

HIST_DIR = OUTPUT_DIR / "histograms"
BOX_DIR = OUTPUT_DIR / "boxplots"

for folder in [OUTPUT_DIR, HIST_DIR, BOX_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(BASE_DIR))

from generate_cate import (
    RANDOM_SEED,
    SETTINGS,
    potential_outcome_means,
    true_cate,
)
from covariates import (
    generate_independent_covariates,
    generate_correlated_covariates,
)

SAMPLE_SIZES = [500, 2500, 5000]
N_COVARIATES = 12

STRUCTURES = ["independent", "correlated"]


# --------------------------------------------------
# 2. GENERATE COVARIATES
# --------------------------------------------------

def generate_covariate_sets(n):

    X_ind = generate_independent_covariates(
        n, N_COVARIATES, seed=RANDOM_SEED
    )

    result = generate_correlated_covariates(
        n, N_COVARIATES, seed=RANDOM_SEED
    )

    # Your existing generator returns (X, ...) for correlated data.
    X_cor = result[0] if isinstance(result, tuple) else result

    def ensure_dataframe(X):
        if isinstance(X, pd.DataFrame):
            return X

        return pd.DataFrame(
            X,
            columns=[
                f"X{i}" for i in range(1, N_COVARIATES + 1)
            ],
        )

    return {
        "independent": ensure_dataframe(X_ind),
        "correlated": ensure_dataframe(X_cor),
    }


# --------------------------------------------------
# 3. DESCRIPTIVE STATISTICS
# --------------------------------------------------

def boxplot(ax, groups, labels):
    """ax.boxplot with the label keyword that works in old and new matplotlib."""
    try:
        return ax.boxplot(groups, tick_labels=labels, showfliers=False)
    except TypeError:
        return ax.boxplot(groups, labels=labels, showfliers=False)


def calculate_statistics(tau):

    tau = np.asarray(tau, dtype=float)

    return {
        "count": len(tau),
        "ATE_mean": np.mean(tau),
        "standard_deviation": np.std(tau, ddof=1),
        "variance": np.var(tau, ddof=1),
        "minimum": np.min(tau),
        "Q1": np.quantile(tau, 0.25),
        "median": np.median(tau),
        "Q3": np.quantile(tau, 0.75),
        "maximum": np.max(tau),
        "IQR": (
            np.quantile(tau, 0.75)
            - np.quantile(tau, 0.25)
        ),
    }


# --------------------------------------------------
# 4. HISTOGRAM FOR EACH COMBINATION
# --------------------------------------------------

def plot_histogram(tau, n, structure, setting):

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        tau,
        bins=35,
        edgecolor="black",
        alpha=0.75,
    )

    if setting == "SI3":
        # tau is exactly 0 for most units: log scale shows the rare large effects
        ax.set_yscale("log")

    ax.axvline(
        np.mean(tau),
        linestyle="--",
        linewidth=2,
        label=f"ATE = {np.mean(tau):.3f}",
    )

    ax.set_title(
        f"True CATE Distribution\n"
        f"{setting} | {structure.capitalize()} | n={n}"
    )
    ax.set_xlabel("True CATE, tau(X)")
    ax.set_ylabel("Frequency (log scale)" if setting == "SI3" else "Frequency")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    filename = (
        f"hist_{setting}_{structure}_n{n}.png"
    )

    fig.savefig(
        HIST_DIR / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# --------------------------------------------------
# 5. BOX PLOTS: COMPARE STRUCTURES
# --------------------------------------------------

def plot_structure_boxplots(cate_data, setting):

    fig, axes = plt.subplots(
        1, len(SAMPLE_SIZES),
        figsize=(15, 5),
    )

    for ax, n in zip(axes, SAMPLE_SIZES):

        groups = []
        labels = []

        for structure in STRUCTURES:

            values = cate_data[
                (cate_data["n"] == n)
                & (cate_data["setting"] == setting)
                & (
                    cate_data["structure"]
                    == structure
                )
            ]["tau_true"].to_numpy()

            groups.append(values)
            labels.append(structure.capitalize())

        boxplot(ax, groups, labels)

        ax.set_title(f"Sample size n={n}")
        ax.set_ylabel("True CATE, tau(X)")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"True CATE: Independent vs Correlated — {setting}"
    )

    fig.tight_layout()

    fig.savefig(
        BOX_DIR / f"boxplot_structure_{setting}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# --------------------------------------------------
# 6. BOXPLOTS: COMPARE SAMPLE SIZES
# --------------------------------------------------

def plot_sample_size_boxplots(cate_data, setting):

    fig, axes = plt.subplots(
        1, len(STRUCTURES),
        figsize=(12, 5),
    )

    for ax, structure in zip(axes, STRUCTURES):

        groups = []

        for n in SAMPLE_SIZES:

            values = cate_data[
                (cate_data["n"] == n)
                & (cate_data["setting"] == setting)
                & (
                    cate_data["structure"]
                    == structure
                )
            ]["tau_true"].to_numpy()

            groups.append(values)

        boxplot(ax, groups, [str(n) for n in SAMPLE_SIZES])

        ax.set_title(structure.capitalize())
        ax.set_xlabel("Sample size")
        ax.set_ylabel("True CATE, tau(X)")
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        f"True CATE Across Sample Sizes — {setting}"
    )

    fig.tight_layout()

    fig.savefig(
        BOX_DIR / f"boxplot_sample_sizes_{setting}.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# --------------------------------------------------
# 7. MAIN
# --------------------------------------------------

def main():

    summary_rows = []
    all_cate_rows = []

    for n in SAMPLE_SIZES:

        print(f"\nGenerating covariates for n={n}...")

        covariate_sets = generate_covariate_sets(n)

        for structure, X in covariate_sets.items():

            for setting in SETTINGS:

                mu0, mu1 = potential_outcome_means(
                    X, setting
                )

                tau = true_cate(X, setting)

                # Save summary statistics
                stats = calculate_statistics(tau)

                summary_rows.append({
                    "n": n,
                    "structure": structure,
                    "setting": setting,
                    **stats,
                })

                # Save unit-level covariates and true CATE
                unit_df = X.copy()

                unit_df["n"] = n
                unit_df["structure"] = structure
                unit_df["setting"] = setting
                unit_df["mu0_true"] = mu0
                unit_df["mu1_true"] = mu1
                unit_df["tau_true"] = tau

                all_cate_rows.append(unit_df)

                # Create a histogram for this combination
                plot_histogram(
                    tau, n, structure, setting
                )

                print(
                    f"  Completed: {setting}, "
                    f"{structure}, n={n}"
                )

    # Combine all results
    summary_df = pd.DataFrame(summary_rows)
    cate_df = pd.concat(
        all_cate_rows, ignore_index=True
    )

    # Save the summary statistics (the unit-level values are kept in memory
    # only, for the boxplots; they are not written to a file)
    summary_df.to_csv(
        OUTPUT_DIR / "cate_summary_statistics.csv",
        index=False,
    )

    # Comparison plots
    for setting in SETTINGS:

        plot_structure_boxplots(
            cate_df, setting
        )

        plot_sample_size_boxplots(
            cate_df, setting
        )

    print("\n" + "=" * 65)
    print("CATE VISUALIZATION COMPLETED")
    print("=" * 65)

    print(f"\nOutput folder:\n{OUTPUT_DIR}")

    print("\nSummary statistics:")
    print(summary_df.round(4).to_string(index=False))

    print("\nTotal combinations:", len(summary_df))
    print("Histograms:", HIST_DIR)
    print("Boxplots:", BOX_DIR)


if __name__ == "__main__":
    main()