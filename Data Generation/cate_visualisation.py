"""cate_visualisation.py

ONE script that draws the grid charts of the TRUE CATE for the generated
datasets (settings S1, S2, S3, S4; each is drawn in turn). No estimators or learners are used: only the true
functions mu0(x), mu1(x) and tau(x) = mu1(x) - mu0(x) from generate_cate.py.

Needs only:
    generate_cate.py                      (fixed S1 coefficients, true CATE)
    generated_datasets/dataset_<structure>_<setting>_n<n>.csv
        (made by generate_datasets_by_n.py)

This script makes NO random numbers for the population. The only random
choice is which 40 individuals appear in hte_schematic.png, and that uses its
own fixed seed (SCHEMATIC_SEED), so the same people are always shown.

Run:
    python cate_visualisation.py

Charts saved for each dataset (8 files):
    cate_across_covariates.png   true CATE against every covariate
    cate_vs_covariates.png       same, with a straight-line fit and slope
    variance_share.png           which covariates drive the heterogeneity
    sorted_effects.png           true effects sorted from lowest to highest
    hte_schematic.png            mu0, mu1 and the effect of 40 individuals
    grid_confounders.png         3-panel grid for X1-X5
    grid_treatment_only.png      3-panel grid for X6-X7
    grid_outcome_only.png        3-panel grid for X8-X12

Charts saved across all datasets of one setting (3 files, setting in the
file name; effect_coefficients is made for S1 only, the only setting whose
effect is a list of coefficients):
    sorted_treatment_effects.png
    cate_overview_all_datasets.png
    effect_coefficients.png
"""

from pathlib import Path

import matplotlib

# Save images without opening a window (works in any editor or terminal).
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# The true, fixed S1 coefficients and true mu0, mu1, tau functions.
from generate_cate import S1_COEFFICIENTS, SETTINGS, potential_outcome_means, true_cate


# ============================================================
# 1. CONFIGURATION
# ============================================================

# Step 1a: folders. Datasets are read from, and charts saved next to, this file.
SCRIPT_DIR = Path(__file__).resolve().parent

GENERATED_DIR = SCRIPT_DIR / "generated_datasets"
OUT_DIR = SCRIPT_DIR / "eda_outputs"

# Step 1b: which datasets to draw (2 structures x 3 sample sizes = 6).
STRUCTURES = ["independent", "correlated"]
SAMPLE_SIZES = [500, 2500, 5000]
SETTINGS_TO_PLOT = list(SETTINGS)   # S1, S2, S3, S4
SETTING = "S1"                      # the setting being drawn; main() changes it
SHARE_SEED = 42                     # fixed seed for the variance-share shuffle

# Step 1c: plot settings.
GRID_POINTS = 40            # points on each partial-dependence curve
N_INDIVIDUALS = 40          # individuals drawn in the hte_schematic picture
SCHEMATIC_SEED = 42         # fixed, so the same individuals are always shown

COLOR_CONTROL = "steelblue"
COLOR_TREATED = "darkorange"

# Step 1d: covariate names X1 ... X12.
COVARIATES = [f"X{i}" for i in range(1, 13)]

# Step 1e: covariate roles (from the propensity-score and outcome designs).
ROLES = {
    "confounders":    [f"X{i}" for i in range(1, 6)],      # treatment + outcome
    "treatment_only": [f"X{i}" for i in range(6, 8)],      # effect coefficient 0
    "outcome_only":   [f"X{i}" for i in range(8, 13)],     # outcome only
}

ROLE_TITLES = {
    "confounders":    "Confounders (X1-X5)",
    "treatment_only": "Treatment-only covariates (X6-X7)",
    "outcome_only":   "Outcome-only covariates (X8-X12)",
}

# Step 1f: colour of each role in the charts.
ROLE_COLORS = {
    "confounders":    "#2a78d6",
    "treatment_only": "#eb6834",
    "outcome_only":   "#1baf7a",
}

# Step 1g: S1 ONLY. Effect coefficient of each covariate = beta1 - beta0.
# Covariates that are not in the outcome model (X6, X7) get 0.
EFFECT_COEF = {
    c: S1_COEFFICIENTS["beta1"].get(c, 0.0) - S1_COEFFICIENTS["beta0"].get(c, 0.0)
    for c in COVARIATES
}

# Step 1h: the "strongest" covariate depends on the setting, so it is found
# from the data by strongest_covariate() (see helpers), not fixed here.


# ============================================================
# 2. HELPERS
# ============================================================

def partial_dependence(func, X, col, grid):
    """Average of func(X) when `col` is set to each grid value."""
    # Step 2a: for each grid value, set the whole column to that value ...
    curve = []
    for value in grid:
        X_tmp = X.copy()
        X_tmp[col] = value
        # Step 2b: ... and average the true function over all individuals.
        curve.append(float(np.mean(func(X_tmp))))
    return np.array(curve)


def covariate_grid(x):
    """Evenly spaced values from the smallest to the largest observed x."""
    return np.linspace(x.min(), x.max(), GRID_POINTS)


def mu_curves(X, col, grid):
    """True mu0 and mu1 partial-dependence curves for one covariate."""
    # [0] = mu0 (control mean), [1] = mu1 (treated mean).
    mu0 = partial_dependence(
        lambda Z: potential_outcome_means(Z, SETTING)[0], X, col, grid
    )
    mu1 = partial_dependence(
        lambda Z: potential_outcome_means(Z, SETTING)[1], X, col, grid
    )
    return mu0, mu1


def variance_shares(df):
    """
    Share of the heterogeneity (variance of tau) that each covariate drives.

    Works for ANY tau(x), linear or not, with or without interactions:
    shuffle one covariate across individuals and see how much tau changes
    (Jansen total-effect estimator). A covariate that tau ignores scores 0;
    one that matters only through an interaction (S3) still scores > 0.
    Scores are divided by their sum so the shares add up to 1.
    For S1 (linear, independent covariates) this matches
    (beta1_j - beta0_j)^2 Var(x_j) / Var(tau), apart from shuffle noise.
    The shuffle uses its own fixed seed, so results are reproducible.
    """
    # Step 2c: true tau on the real covariates.
    X = df[COVARIATES]
    tau = true_cate(X, SETTING)
    total_var = tau.var()
    if total_var == 0:
        return {c: 0.0 for c in COVARIATES}

    # Step 2d: shuffle one covariate at a time and measure the change in tau.
    rng = np.random.default_rng(SHARE_SEED)
    score = {}
    for c in COVARIATES:
        X_shuffled = X.copy()
        X_shuffled[c] = rng.permutation(X[c].to_numpy())
        tau_shuffled = true_cate(X_shuffled, SETTING)
        score[c] = 0.5 * np.mean((tau - tau_shuffled) ** 2) / total_var

    # Step 2e: divide by the total so the shares add up to 1.
    total = sum(score.values())
    return {c: v / total for c, v in score.items()}


def strongest_covariate(datasets):
    """Covariate with the largest variance share, from the biggest independent dataset."""
    df = datasets[("independent", max(SAMPLE_SIZES))]
    share = variance_shares(df)
    return max(COVARIATES, key=lambda c: share[c])


def role_of(col):
    """Return the role group (confounder, treatment-only, outcome-only)."""
    for role, cols in ROLES.items():
        if col in cols:
            return role
    return "confounders"


def save(fig, path, dpi=250):
    """Save a figure as PNG and close it to free memory."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 3. TRUE CATE ACROSS ALL COVARIATES (PARTIAL DEPENDENCE)
# ============================================================

def plot_cate_across_covariates(df, structure, n, out_path):
    """
    One panel per covariate (3 x 4 grid, shared y-axis):
      grey dots   = true individual effect tau(X_i) against that covariate
      dashed line = ATE (flat; the same in every panel)
      coloured    = true CATE given this covariate (partial dependence)
    """
    # Step 3a: pull out the covariates, the true effects and the ATE.
    X = df[COVARIATES]
    tau = df["CATE_true"].to_numpy()
    ate = float(tau.mean())
    share = variance_shares(df)

    # Step 3b: create the 3 x 4 grid of panels.
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5), sharey=True)

    # Step 3c: draw one panel per covariate.
    for ax, col in zip(axes.flatten(), COVARIATES):
        x = df[col].to_numpy()
        grid = covariate_grid(x)
        line = partial_dependence(lambda Z: true_cate(Z, SETTING), X, col, grid)
        color = ROLE_COLORS[role_of(col)]

        ax.scatter(x, tau, s=3, alpha=0.25, color="grey")     # each person
        ax.axhline(ate, color="black", linestyle="--", linewidth=1)   # ATE
        ax.axhline(0, color="grey", linewidth=0.6)            # no effect
        ax.plot(grid, line, color=color, linewidth=2.5)       # true CATE curve

        ax.set_title(f"{col}  |  {100 * share[col]:.0f}% of variance")
        ax.set_xlabel(col)

    for ax in axes[:, 0]:
        ax.set_ylabel("True treatment effect")

    # Step 3d: one legend for the whole figure.
    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color="grey", alpha=0.6,
                   label="Individual effects"),
        plt.Line2D([], [], color="black", linestyle="--",
                   label=f"ATE = {ate:.1f}"),
    ] + [
        plt.Line2D([], [], color=ROLE_COLORS[role], linewidth=2.5,
                   label=f"True CATE: {ROLE_TITLES[role]}")
        for role in ROLES
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=False)

    # Step 3e: title and save.
    fig.suptitle(
        f"True CATE across all covariates | {structure} | {SETTING} | n={n}",
        fontsize=14
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    save(fig, out_path, dpi=300)


# ============================================================
# 4. SORTED INDIVIDUAL EFFECTS
# ============================================================

def draw_sorted_effects(ax, tau, title):
    """Sorted true effects against rank, with the ATE and zero line."""
    # Step 4a: sort the effects from lowest to highest.
    tau = np.asarray(tau, dtype=float)
    tau_sorted = np.sort(tau)

    # Step 4b: plot them against rank, with the ATE and the zero line.
    ax.plot(np.arange(1, len(tau) + 1), tau_sorted, color="steelblue",
            linewidth=2, label="True")
    ax.axhline(tau.mean(), color="black", linestyle="--", linewidth=1,
               label=f"ATE = {tau.mean():.1f}")
    ax.axhline(0, color="grey", linewidth=0.8)

    ax.set_title(title)
    ax.set_xlabel("Rank of unit (sorted by true effect)")
    ax.set_ylabel("Treatment effect")
    ax.legend(fontsize=8)


def plot_sorted_effects(df, structure, n, out_path):
    """Sorted effects chart for ONE dataset."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    draw_sorted_effects(
        ax, df["CATE_true"], f"Sorted true effects | {structure} | n={n}"
    )
    fig.tight_layout()
    save(fig, out_path, dpi=300)


def plot_sorted_effects_overview(datasets, out_path):
    """Sorted effects for ALL datasets (rows = structure, columns = n)."""
    fig, axes = plt.subplots(
        len(STRUCTURES),
        len(SAMPLE_SIZES),
        figsize=(5 * len(SAMPLE_SIZES), 4.2 * len(STRUCTURES)),
        squeeze=False
    )

    for r, structure in enumerate(STRUCTURES):
        for c, n in enumerate(SAMPLE_SIZES):
            draw_sorted_effects(
                axes[r, c],
                datasets[(structure, n)]["CATE_true"],
                f"{structure.capitalize()}, n={n}"
            )

    fig.suptitle(
        f"Sorted individual treatment effects (true CATE) | {SETTING}",
        fontsize=14
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, out_path, dpi=300)


# ============================================================
# 5. THREE-PANEL CHART AGAINST ONE COVARIATE
# ============================================================

def draw_three_panels(axes, df, col, legend=True):
    """
    (a) observed outcome with true mu0(x), mu1(x);
    (b) expected potential outcomes mu0 and mu1 of every unit, gap shaded = CATE;
    (c) true individual CATE with the true CATE line.
    """
    # Step 5a: get the data and the covariate values to plot on the x-axis.
    X = df[COVARIATES]
    D = df["D"].to_numpy()
    x = df[col].to_numpy()

    # Step 5b: true mu0 and mu1 curves over a grid, and their gap (the CATE).
    grid = covariate_grid(x)
    mu0_curve, mu1_curve = mu_curves(X, col, grid)
    cate_curve = mu1_curve - mu0_curve

    ax_a, ax_b, ax_c = axes

    # Step 5c, panel (a): observed outcome Y (control and treated) with the
    # true mu0 and mu1 curves on top.
    ax_a.scatter(x[D == 0], df["Y"][D == 0], s=3, alpha=0.3,
                 color=COLOR_CONTROL, label="Control (D=0)")
    ax_a.scatter(x[D == 1], df["Y"][D == 1], s=3, alpha=0.3,
                 color=COLOR_TREATED, label="Treated (D=1)")
    ax_a.plot(grid, mu0_curve, color=COLOR_CONTROL, linewidth=2.5,
              label=r"True $\mu_0(x)$")
    ax_a.plot(grid, mu1_curve, color=COLOR_TREATED, linewidth=2.5,
              label=r"True $\mu_1(x)$")
    ax_a.set_title(f"{col}: observed outcome")
    ax_a.set_ylabel("Outcome Y")

    # Step 5d, panel (b): expected potential outcomes of every unit
    # (mu0 = E[Y(0)|X], mu1 = E[Y(1)|X]); the shaded gap between the two
    # curves is the CATE.
    ax_b.scatter(x, df["mu0_X"], s=3, alpha=0.3, color=COLOR_CONTROL,
                 label=r"$\mu_0(X_i)=E[Y(0)|X_i]$")
    ax_b.scatter(x, df["mu1_X"], s=3, alpha=0.3, color=COLOR_TREATED,
                 label=r"$\mu_1(X_i)=E[Y(1)|X_i]$")
    ax_b.plot(grid, mu0_curve, color=COLOR_CONTROL, linewidth=2.5)
    ax_b.plot(grid, mu1_curve, color=COLOR_TREATED, linewidth=2.5)
    ax_b.fill_between(grid, mu0_curve, mu1_curve, color="grey", alpha=0.25,
                      label="Gap = CATE")
    ax_b.set_title(f"{col}: expected potential outcomes")
    ax_b.set_ylabel(r"Expected potential outcome  E[Y(d) | X]")

    # Step 5e, panel (c): true individual CATE with the true CATE curve
    # (no ATE line).
    ax_c.scatter(x[D == 0], df["CATE_true"][D == 0], s=3, alpha=0.3,
                 color=COLOR_CONTROL, label="Control (D=0)")
    ax_c.scatter(x[D == 1], df["CATE_true"][D == 1], s=3, alpha=0.3,
                 color=COLOR_TREATED, label="Treated (D=1)")
    ax_c.plot(grid, cate_curve, color="black", linewidth=2.5, label="True CATE")
    ax_c.set_title(f"{col}: true CATE")
    ax_c.set_ylabel("True CATE")
    ax_c.set_xlabel(col)

    # Step 5f: legends (only on the first column of a grid, to save space).
    if legend:
        for ax in axes:
            ax.legend(fontsize=7, ncol=2)


def plot_role_grid(df, role, structure, n, out_path):
    """3 rows (panels a, b, c) x one column per covariate in role group."""
    # Step 5g: covariates belonging to this role group.
    cols = ROLES[role]

    # Step 5h: 3 rows x one column per covariate; rows share their y-axis.
    fig, axes = plt.subplots(
        3,
        len(cols),
        figsize=(4.2 * len(cols), 10),
        sharey="row",
        squeeze=False
    )

    # Step 5i: draw the three panels in each column.
    for j, col in enumerate(cols):
        draw_three_panels(axes[:, j], df, col, legend=(j == 0))
        if j > 0:
            # The y-axis is shared, so the label is kept on the first column only.
            for ax in axes[:, j]:
                ax.set_ylabel("")

    fig.suptitle(
        f"{ROLE_TITLES[role]} | {structure} | {SETTING} | n={n}",
        fontsize=14
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, out_path)


# ============================================================
# 6. TRUE CATE VS COVARIATES WITH RELATION CURVES
# ============================================================

def plot_cate_vs_covariates(df, structure, out_path):
    """
    12-panel scatter of true CATE against each covariate with:
      - Raw points (one per individual)
      - Linear marginal fit (np.polyfit) coloured by covariate role
      - Reference ATE line and zero line
    """
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5), sharey=True)
    tau = df["CATE_true"].to_numpy()
    ate = float(tau.mean())

    for ax, c in zip(axes.flatten(), COVARIATES):
        x = df[c].to_numpy()
        role = role_of(c)
        role_color = ROLE_COLORS[role]

        # Step 6a: scatter of the individual true effects.
        ax.scatter(x, tau, s=4, alpha=0.25, color="steelblue", label=r"Units $\tau_i$")

        # Step 6b: straight-line fit of tau on this covariate; the slope
        # shows the strength and direction of its marginal effect.
        slope, intercept = np.polyfit(x, tau, 1)
        grid = np.linspace(x.min(), x.max(), 100)
        fitted_rel = intercept + slope * grid

        ax.plot(
            grid,
            fitted_rel,
            color=role_color,
            linewidth=2.2,
            label=f"Fit (slope={slope:.2f})"
        )

        # Step 6c: reference lines (ATE dashed, zero dotted).
        ax.axhline(ate, color="black", linestyle="--", linewidth=1, alpha=0.8)
        ax.axhline(0, color="grey", linewidth=0.8, linestyle=":")

        ax.set_title(f"{c} ({ROLE_TITLES[role].split()[0]}) | slope={slope:.2f}", fontsize=10)
        ax.set_xlabel(c)
        ax.set_ylabel("True CATE")
        ax.legend(fontsize=7, loc="upper right")

    fig.suptitle(
        f"True CATE vs. Covariates with Relational Fits | {structure.capitalize()} | {SETTING} | n={len(df)}",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, out_path, dpi=300)


def plot_variance_share(df, structure, out_path):
    """Bar chart of variance_shares(df), smallest to largest."""
    # Step 6d: share of the CATE variance due to each covariate, sorted.
    share = variance_shares(df)
    order = sorted(COVARIATES, key=lambda c: share[c])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(order, [share[c] for c in order], color="seagreen")
    ax.set_xlabel("Share of variance of tau(x)")
    ax.set_title(f"Which covariates drive heterogeneity | {structure} | {SETTING}")
    fig.tight_layout()
    save(fig, out_path, dpi=300)


def plot_effect_coefficients(out_path):
    """S1 only: bar chart of beta1_j - beta0_j."""
    # Step 6e: the true effect coefficient of every covariate (X6, X7 = 0).
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(COVARIATES, [EFFECT_COEF[c] for c in COVARIATES], color="steelblue")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Covariate")
    ax.set_ylabel("Effect coefficient (beta1 - beta0)")
    ax.set_title("S1: how each covariate changes the treatment effect")
    fig.tight_layout()
    save(fig, out_path, dpi=300)


# ============================================================
# 7. INDIVIDUAL-LEVEL PICTURE (ONLY PANEL B)
# ============================================================

def plot_hte_schematic(df, structure, n, out_path):
    """
    Expected potential outcomes against individuals: control mean mu0,
    treated mean mu1, and a dashed vertical line per individual whose length
    is that individual's CATE. Draws ONLY the heterogeneous panel (b).
    """
    # Step 7a: pick N_INDIVIDUALS people at random, with a FIXED seed so the
    # same people are shown every time (this does not touch the data).
    rng = np.random.default_rng(SCHEMATIC_SEED)
    idx = rng.choice(len(df), size=min(N_INDIVIDUALS, len(df)), replace=False)

    # Step 7b: order them by control mean so the curves are easy to read.
    sample = df.iloc[idx].sort_values("mu0_X")

    mu0 = sample["mu0_X"].to_numpy()
    mu1 = sample["mu1_X"].to_numpy()
    rank = np.arange(1, len(mu0) + 1)

    fig, ax = plt.subplots(figsize=(9, 5.5))

    # Step 7c: a dashed vertical line for each person; its length = their CATE.
    ax.vlines(
        rank,
        mu0,
        mu1,
        colors="steelblue",
        linestyles="dashed",
        linewidth=1.2,
        label=r"Treatment effect ($\tau_i = \mu_1 - \mu_0$)",
    )

    # Step 7d: control-group curve (mu0).
    ax.plot(
        rank,
        mu0,
        color="dimgrey",
        linewidth=2.2,
        linestyle=":",
        marker="o",
        markersize=3.5,
        label=r"Control group ($D=0$): $\mu_0$",
    )

    # Step 7e: treatment-group curve (mu1).
    ax.plot(
        rank,
        mu1,
        color="steelblue",
        linewidth=2.2,
        linestyle=":",
        marker="o",
        markersize=3.5,
        label=r"Treatment group ($D=1$): $\mu_1$",
    )

    ax.set_title(
        f"Heterogeneous Treatment Effect ({SETTING} data) | {structure.capitalize()} | n={n} ({len(mu0)} individuals)",
        fontsize=12,
    )
    ax.set_xlabel(r"Individuals (ordered by control mean $\mu_0$)")
    ax.set_ylabel(r"Expected potential outcome  E[Y(d) | X]")
    ax.set_xticks([])
    ax.legend(fontsize=9, loc="upper left")

    fig.tight_layout()
    save(fig, out_path, dpi=300)


# ============================================================
# 8. OVERVIEW ACROSS DATASETS
# ============================================================

def plot_cate_overview(datasets, out_path):
    """True CATE against the strongest covariate, all datasets in one figure."""
    STRONGEST = strongest_covariate(datasets)
    fig, axes = plt.subplots(
        len(STRUCTURES),
        len(SAMPLE_SIZES),
        figsize=(5.5 * len(SAMPLE_SIZES), 4.5 * len(STRUCTURES)),
        sharey=True,
        squeeze=False
    )

    for r, structure in enumerate(STRUCTURES):
        for c, n in enumerate(SAMPLE_SIZES):
            df = datasets[(structure, n)]
            ax = axes[r, c]
            D = df["D"].to_numpy()
            x = df[STRONGEST].to_numpy()

            # Step 8a: true CATE curve against the strongest covariate.
            grid = covariate_grid(x)
            line = partial_dependence(
                lambda Z: true_cate(Z, SETTING), df[COVARIATES], STRONGEST, grid
            )

            # Step 8b: individual effects (control and treated), curve, ATE.
            ax.scatter(x[D == 0], df["CATE_true"][D == 0], s=4, alpha=0.3,
                       color=COLOR_CONTROL, label="Control (D=0)")
            ax.scatter(x[D == 1], df["CATE_true"][D == 1], s=4, alpha=0.3,
                       color=COLOR_TREATED, label="Treated (D=1)")
            ax.plot(grid, line, color="black", linewidth=2.5, label="True CATE")
            ax.axhline(df["CATE_true"].mean(), color="black", linestyle="--",
                       linewidth=1, label="ATE")

            ax.set_title(f"{structure.capitalize()}, n={n}")
            ax.set_xlabel(STRONGEST)
            ax.set_ylabel("True CATE")

    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        f"True CATE against {STRONGEST} | all datasets | {SETTING}",
        fontsize=14
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save(fig, out_path, dpi=300)


# ============================================================
# 9. MAIN PIPELINE
# ============================================================

def load_dataset(structure, n):
    """Read one saved dataset CSV (made by generate_datasets_by_n.py)."""
    filepath = GENERATED_DIR / f"dataset_{structure}_{SETTING}_n{n}.csv"
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found: {filepath}\n"
            "Run generate_datasets_by_n.py first."
        )
    return pd.read_csv(filepath)


def main():
    global SETTING

    # Step 9a: make the output folder.
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Step 9b: one full set of charts per CATE setting.
    for setting in SETTINGS_TO_PLOT:
        SETTING = setting
        print(f"\n===== Setting {SETTING} =====")
        datasets = {}

        # Step 9c: loop over the 6 datasets (structure x sample size).
        for structure in STRUCTURES:
            for n in SAMPLE_SIZES:
                df = load_dataset(structure, n)
                datasets[(structure, n)] = df

                folder = OUT_DIR / f"{structure}_{SETTING}_n{n}"
                folder.mkdir(parents=True, exist_ok=True)

                # Step 9d: the charts for this dataset.
                plot_cate_across_covariates(
                    df, structure, n, folder / "cate_across_covariates.png"
                )
                plot_hte_schematic(
                    df, structure, n, folder / "hte_schematic.png"
                )
                plot_sorted_effects(
                    df, structure, n, folder / "sorted_effects.png"
                )
                plot_cate_vs_covariates(
                    df, structure, folder / "cate_vs_covariates.png"
                )
                plot_variance_share(
                    df, structure, folder / "variance_share.png"
                )

                # Step 9e: the three-panel grid for each covariate role group.
                for role in ROLES:
                    plot_role_grid(
                        df, role, structure, n, folder / f"grid_{role}.png"
                    )

                print(f"Saved plots for: {folder}")

        # Step 9f: overview charts that combine all datasets of this setting.
        plot_sorted_effects_overview(
            datasets, OUT_DIR / f"sorted_treatment_effects_{SETTING}.png")
        plot_cate_overview(
            datasets, OUT_DIR / f"cate_overview_all_datasets_{SETTING}.png")

        # Step 9g: S1's effect is a list of coefficients; the others are not.
        if SETTING == "S1":
            plot_effect_coefficients(OUT_DIR / "effect_coefficients_S1.png")

    print(f"\nAll CATE charts saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()