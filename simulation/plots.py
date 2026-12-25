
"""
simulation/plots.py
===================

Train/test visualisation for the CATE propensity-score misspecification study.

Input:
    results/
        metrics/
            cate_train/
            cate_test/
            propensity_train/
            propensity_test/

Output:
    plots/
        independent/
            scenarios/
                S01/
                    train/
                    test/
                S02/
                    train/
                    test/
            all_scenarios/
                train/
                test/
            tables/
                train/
                test/
                all_tables.xlsx
        correlated/
            same structure

DATA USED
---------
The charts and tables are drawn from the replication-level files (one row
per replication and estimator) in the four metric folders above. Boxplots
show the spread over replications; line, bar and heatmap charts use the mean
over replications. all_metrics_long.csv is NOT used.

HOW TO RUN
----------
* Automatically: main.py calls make_all_plots(results_dir, figures_dir) after
  each scenario and again for the "combined" folder.
* By hand (one scenario):
    python -m simulation.plots --results-dir "results\\main_experiments_train_test\\S01_correct" --output-dir "results\\main_experiments_train_test\\S01_correct\\figures"
* By hand (all finished scenarios): same, with the "combined" folder.

NOTES
-----
* Scenario names, titles and axis labels are defined in SCENARIO_NAMES.
* On line charts n is spaced evenly (500, 2500, 5000) and every scenario
  shares the same y-axis per metric, so scenarios can be compared.
* Train errors are not comparable across estimators (AIPW predictions are
  out-of-fold; the others are in-sample). Use test errors for comparisons.

The script does not rerun simulations or modify the original metric files.
"""

from __future__ import annotations

import argparse
import logging
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_RESULTS = (
    PROJECT_ROOT / "results" / "main_experiments_train_test"
)

DEFAULT_OUTPUT = DEFAULT_RESULTS / "plots"

DPI = 300
THESIS_STYLE = True

ESTIMATOR_ORDER = [
    "AIPW",
    "X-Learner",
    "R-Learner",
    "DR-Learner",
    "Causal Forest",
    "Double ML",
]

ESTIMATOR_COLORS = {
    "AIPW": "#2a78d6",
    "X-Learner": "#eda100",
    "R-Learner": "#e87ba4",
    "DR-Learner": "#008300",
    "Causal Forest": "#7a4cc2",
    "Double ML": "#4a4a4a",
}

CATE_METRICS = {
    "rmse": ("CATE RMSE", "RMSE"),
    "mse": ("CATE MSE", "MSE"),
    "bias": ("CATE Bias", "Bias"),
    "abs_bias": ("Absolute CATE Bias", "Absolute Bias"),
    "sign_acc": ("CATE Sign Accuracy", "Sign Accuracy"),
    "spearman": ("CATE Spearman Correlation", "Spearman"),
    "r2": ("CATE R-squared", "R-squared"),
    "pehe": ("PEHE", "PEHE"),
}

PS_METRICS = {
    "rmse_true": ("Propensity Score RMSE", "PS RMSE"),
    "mse_true": ("Propensity Score MSE", "PS MSE"),
    "bias": ("Propensity Score Bias", "PS Bias"),
    "correlation": ("Propensity Score Correlation", "PS Correlation"),
    "auc": ("Propensity Score AUC", "PS AUC"),
}

SCENARIO_NAMES = {
    "S01": "Correct model",
    "S02": "Omit X4",
    "S03": "Omit X7",
    "S04_1": "Omit X1X2",
    "S04_2": "Omit X3X6",
    "S04_3": "Omit all interactions",
    "S05": "Add X8",
    "S06_1": "Add X3, X4",
    "S06_2": "Add X6, X7",
    "S07": "Add X5\u00b2",
    "S08_1": "Random forest PS",
    "S08_2": "SVM PS",
    "S09_1_RF": "RF, omit X4",
    "S09_1_SVM": "SVM, omit X4",
    "S09_2_RF": "RF, omit X1X2",
    "S09_2_SVM": "SVM, omit X1X2",
    "S09_3_RF": "RF, add X5\u00b2",
    "S09_3_SVM": "SVM, add X5\u00b2",
    "S10": "Omit X4, add X8",
    "S10_RF": "RF, omit X4, add X8",
    "S10_SVM": "SVM, omit X4, add X8",
}



# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def _style():
    """Apply consistent thesis plotting style."""

    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": DPI,
        "font.family": "serif" if THESIS_STYLE else "sans-serif",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def _safe_name(value):
    """Convert a value into a safe filename."""

    value = str(value)
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)


def _scenario_sort_key(value):
    """Sort scenarios by their numerical scenario identifiers."""

    value = str(value)
    numbers = re.findall(r"\d+", value)

    if numbers:
        return (
            int(numbers[0]),
            tuple(int(x) for x in numbers[1:]),
            value,
        )

    return (999, (), value)


def _scenario_name(scenario):
    return SCENARIO_NAMES.get(str(scenario), "")


def _scenario_label(scenario):
    """Axis/legend label, e.g. 'S02 Omit X4'."""
    name = _scenario_name(scenario)
    return f"{scenario} {name}".strip()


def _scenario_title(scenario):
    """Title label, e.g. 'S02 (Omit X4)'."""
    name = _scenario_name(scenario)
    return f"{scenario} ({name})" if name else str(scenario)


def _subtitle(structure, setting, part=None):
    text = f"{str(structure).title()} covariates, outcome setting {setting}"
    return text


def _positions(values, sizes):
    """Evenly spaced x positions for sample sizes."""
    index = {n: i for i, n in enumerate(sizes)}
    return [index[v] for v in values]


def _set_n_axis(ax, sizes):
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([f"{int(n)}" for n in sizes])
    ax.set_xlim(-0.3, len(sizes) - 0.7)


def _shared_limits(df, part, structure, setting):
    """Common y-limits per CATE metric, so scenarios are comparable."""
    limits = {}
    sub = df[(df["structure"] == structure) & (df["setting"] == setting)]
    for metric in CATE_METRICS:
        col = f"{part}_{metric}"
        if col not in sub.columns:
            continue
        means = (
            sub.groupby(["misspecification", "n", "estimator"], dropna=False)[col]
            .mean().dropna()
        )
        if means.empty:
            continue
        lo, hi = float(means.min()), float(means.max())
        pad = 0.08 * (hi - lo if hi > lo else abs(hi) or 1.0)
        limits[metric] = (lo - pad, hi + pad)
    return limits


def _estimator_list(df):
    available = set(df["estimator"].dropna().astype(str))

    ordered = [
        estimator
        for estimator in ESTIMATOR_ORDER
        if estimator in available
    ]

    ordered += sorted(available - set(ordered))

    return ordered


def _save(fig, path, title=None, subtitle=None):
    """Save a figure and close it."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if title:
        fig.suptitle(
            title,
            fontsize=12,
            fontweight="bold",
            y=0.99,
        )

    if subtitle:
        fig.text(
            0.5,
            0.94,
            subtitle,
            ha="center",
            fontsize=8,
        )

    fig.tight_layout(
        rect=(0, 0, 1, 0.91 if subtitle else 0.95)
    )

    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)

    return path


def _box(ax, arrays, labels, colors):
    """Draw boxplots with consistent estimator colours."""

    valid_arrays = []
    valid_labels = []
    valid_colors = []

    for values, label, color in zip(arrays, labels, colors):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]

        if len(values) == 0:
            continue

        valid_arrays.append(values)
        valid_labels.append(label)
        valid_colors.append(color)

    if not valid_arrays:
        ax.text(
            0.5, 0.5,
            "No valid observations",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        return

    bp = ax.boxplot(
        valid_arrays,
        patch_artist=True,
        showfliers=False,
    )

    for patch, color in zip(bp["boxes"], valid_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)

    ax.set_xticks(
        range(1, len(valid_labels) + 1)
    )

    ax.set_xticklabels(
        valid_labels,
        rotation=30,
        ha="right",
    )


# ============================================================
# 3. LOAD METRIC FILES
# ============================================================

def _normalise_columns(df, kind, part):
    """Normalise known metric column names."""

    df = df.copy()

    aliases = {
        "sample_size": "n",
        "scenario": "misspecification",
        "ps_scenario": "misspecification",
        "covariate_structure": "structure",
        "outcome_setting": "setting",
        "method": "estimator",
    }

    for old, new in aliases.items():
        if old in df.columns and new not in df.columns:
            df = df.rename(columns={old: new})

    if "misspecification" not in df.columns:
        df["misspecification"] = "Unknown"

    if "structure" not in df.columns:
        df["structure"] = "Unknown"

    if "setting" not in df.columns:
        df["setting"] = "Unknown"

    if "n" not in df.columns:
        df["n"] = np.nan

    if kind == "cate":
        if "estimator" not in df.columns:
            raise ValueError(
                f"Estimator column missing in {part} CATE metrics."
            )

        for metric in CATE_METRICS:
            target = f"{part}_{metric}"

            if target not in df.columns:
                candidates = [
                    metric,
                    f"cate_{metric}",
                    f"{part}_cate_{metric}",
                ]

                for candidate in candidates:
                    if candidate in df.columns:
                        df[target] = df[candidate]
                        break

    else:
        for metric in PS_METRICS:
            target = f"ps_{part}_{metric}"

            if target not in df.columns:
                candidates = [
                    metric,
                    f"ps_{metric}",
                    f"{part}_{metric}",
                ]

                for candidate in candidates:
                    if candidate in df.columns:
                        df[target] = df[candidate]
                        break

    return df


def _read_metric_folder(folder, kind, part):
    """Read and combine all CSV files in a metric folder."""

    folder = Path(folder)

    if not folder.exists():
        logging.warning("Missing metric folder: %s", folder)
        return pd.DataFrame()

    files = sorted(folder.glob("*.csv"))

    if not files:
        logging.warning("No CSV files found in %s", folder)
        return pd.DataFrame()

    frames = []

    for file in files:
        try:
            frame = pd.read_csv(file)

            if frame.empty:
                continue

            frame = _normalise_columns(
                frame,
                kind,
                part,
            )

            if (
                "misspecification" in frame.columns
                and frame["misspecification"].isna().all()
            ):
                match = re.search(
                    r"S\d+(?:_\d+)?",
                    file.stem,
                )

                if match:
                    frame["misspecification"] = match.group(0)

            frames.append(frame)

        except Exception:
            logging.exception(
                "Could not read metric file: %s",
                file,
            )

    if not frames:
        return pd.DataFrame()

    return pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )


def _load(results_dir):
    """Load all four train/test metric datasets."""

    metrics_dir = Path(results_dir) / "metrics"

    data = {}

    for part in ("train", "test"):
        data[f"cate_{part}"] = _read_metric_folder(
            metrics_dir / f"cate_{part}",
            "cate",
            part,
        )

        data[f"ps_{part}"] = _read_metric_folder(
            metrics_dir / f"propensity_{part}",
            "ps",
            part,
        )

    return data


# ============================================================
# 4. AGGREGATION
# ============================================================

def _aggregate_cate(df, metric):
    """Calculate mean metric by scenario, n and estimator."""

    column = f"train_{metric}"

    if column not in df.columns:
        column = f"test_{metric}"

    if column not in df.columns:
        return pd.DataFrame()

    keys = [
        "structure",
        "setting",
        "misspecification",
        "n",
        "estimator",
    ]

    return (
        df.groupby(
            keys,
            dropna=False,
        )[column]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={
            "mean": "value",
            "std": "sd",
        })
    )


def _aggregate_ps(df, metric):
    """Calculate mean PS metric by scenario and sample size."""

    column_candidates = [
        metric,
        f"ps_{metric}",
    ]

    column = next(
        (
            c for c in column_candidates
            if c in df.columns
        ),
        None,
    )

    if column is None:
        return pd.DataFrame()

    keys = [
        "structure",
        "setting",
        "misspecification",
        "n",
    ]

    return (
        df.groupby(
            keys,
            dropna=False,
        )[column]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={
            "mean": "value",
            "std": "sd",
        })
    )


# ============================================================
# 5. INDIVIDUAL SCENARIO CHARTS
# ============================================================

def _scenario_cate_charts(
    df,
    scenario,
    structure,
    setting,
    part,
    output_dir,
    ylims=None,
):
    """Create individual CATE metric charts for one scenario."""

    scenario_df = df[
        (df["structure"] == structure)
        & (df["setting"] == setting)
        & (df["misspecification"] == scenario)
    ].copy()

    if scenario_df.empty:
        return []

    output = (
        output_dir
        / structure
        / "scenarios"
        / _safe_name(scenario)
        / part
    )

    output.mkdir(parents=True, exist_ok=True)

    written = []
    estimators = _estimator_list(scenario_df)

    for metric, (label, _) in CATE_METRICS.items():

        column = f"{part}_{metric}"

        if column not in scenario_df.columns:
            continue

        valid = scenario_df.dropna(
            subset=[column]
        )

        if valid.empty:
            continue

        # ----------------------------------------------------
        # Boxplot by estimator
        # ----------------------------------------------------

        fig, ax = plt.subplots(figsize=(9, 5))

        arrays = [
            valid.loc[
                valid["estimator"] == estimator,
                column,
            ].to_numpy(dtype=float)
            for estimator in estimators
        ]

        colors = [
            ESTIMATOR_COLORS.get(e, "#888888")
            for e in estimators
        ]

        _box(
            ax,
            arrays,
            estimators,
            colors,
        )

        ax.set_ylabel(label)
        ax.set_xlabel("Estimator")

        written.append(
            _save(
                fig,
                output / f"{metric}_boxplot.png",
                f"{_scenario_title(scenario)}: {label} by estimator, {part} set",
                _subtitle(structure, setting),
            )
        )

        # ----------------------------------------------------
        # Sample size line chart
        # ----------------------------------------------------

        summary = (
            valid.groupby(
                ["n", "estimator"],
                dropna=False,
            )[column]
            .mean()
            .reset_index()
        )

        if not summary.empty and summary["n"].notna().any():

            fig, ax = plt.subplots(figsize=(8, 5))
            sizes = sorted(summary["n"].dropna().unique())

            for estimator in estimators:

                values = summary[
                    summary["estimator"] == estimator
                ].sort_values("n")

                if values.empty:
                    continue

                ax.plot(
                    _positions(values["n"], sizes),
                    values[column],
                    marker="o",
                    linewidth=1.7,
                    label=estimator,
                    color=ESTIMATOR_COLORS.get(
                        estimator,
                        "#888888",
                    ),
                )

            _set_n_axis(ax, sizes)
            if ylims and metric in ylims:
                ax.set_ylim(*ylims[metric])
            ax.set_xlabel("Sample size (n)")
            ax.set_ylabel(label)
            ax.legend()

            written.append(
                _save(
                    fig,
                    output / f"{metric}_sample_size_line.png",
                    f"{_scenario_title(scenario)}: {label} by sample size, {part} set",
                    _subtitle(structure, setting),
                )
            )

    return written


def _scenario_ps_charts(
    df,
    scenario,
    structure,
    setting,
    part,
    output_dir,
):
    """Create individual propensity-score metric charts."""

    scenario_df = df[
        (df["structure"] == structure)
        & (df["setting"] == setting)
        & (df["misspecification"] == scenario)
    ].copy()

    if scenario_df.empty:
        return []

    output = (
        output_dir
        / structure
        / "scenarios"
        / _safe_name(scenario)
        / part
    )

    output.mkdir(parents=True, exist_ok=True)

    written = []

    for metric, (label, _) in PS_METRICS.items():

        candidates = [
            f"ps_{part}_{metric}",
            f"ps_{metric}",
            metric,
        ]

        column = next(
            (c for c in candidates if c in scenario_df.columns),
            None,
        )

        if column is None:
            continue

        valid = scenario_df.dropna(
            subset=[column]
        )

        if valid.empty:
            continue

        summary = (
            valid.groupby("n", dropna=False)[column]
            .mean()
            .reset_index()
        )

        fig, ax = plt.subplots(figsize=(8, 5))

        if summary["n"].notna().any():

            summary = summary.sort_values("n")
            sizes = sorted(summary["n"].dropna().unique())

            ax.plot(
                _positions(summary["n"], sizes),
                summary[column],
                marker="o",
                linewidth=1.8,
            )

            _set_n_axis(ax, sizes)
            ax.set_xlabel("Sample size (n)")

        else:

            ax.bar(
                [str(scenario)],
                [summary[column].mean()],
            )

            ax.set_xlabel("PS scenario")

        ax.set_ylabel(label)

        written.append(
            _save(
                fig,
                output / f"{metric}_line.png",
                f"{_scenario_title(scenario)}: {label} by sample size, {part} set",
                _subtitle(structure, setting),
            )
        )

    return written


def _scenario_grid(
    cate_df,
    ps_df,
    scenario,
    structure,
    setting,
    part,
    output_dir,
):
    """Create one combined metric grid for an individual scenario."""

    c = cate_df[
        (cate_df["structure"] == structure)
        & (cate_df["setting"] == setting)
        & (cate_df["misspecification"] == scenario)
    ]

    p = ps_df[
        (ps_df["structure"] == structure)
        & (ps_df["setting"] == setting)
        & (ps_df["misspecification"] == scenario)
    ]

    panels = []

    for metric, (label, _) in CATE_METRICS.items():
        column = f"{part}_{metric}"

        if column in c.columns and c[column].notna().any():
            panels.append(("cate", column, label))

    for metric, (label, _) in PS_METRICS.items():
        candidates = [
            f"ps_{part}_{metric}",
            f"ps_{metric}",
            metric,
        ]

        column = next(
            (x for x in candidates if x in p.columns),
            None,
        )

        if column and p[column].notna().any():
            panels.append(("ps", column, label))

    if not panels:
        return None

    ncols = 3
    nrows = math.ceil(len(panels) / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(15, 4 * nrows),
        squeeze=False,
    )

    for ax, (kind, column, label) in zip(
        axes.ravel(),
        panels,
    ):

        if kind == "cate":

            estimators = _estimator_list(c)

            arrays = [
                c.loc[
                    c["estimator"] == estimator,
                    column,
                ].dropna().to_numpy(dtype=float)
                for estimator in estimators
            ]

            colors = [
                ESTIMATOR_COLORS.get(e, "#888888")
                for e in estimators
            ]

            _box(
                ax,
                arrays,
                estimators,
                colors,
            )

            ax.set_xlabel("Estimator")

        else:

            values = p[column].dropna().to_numpy(dtype=float)

            if len(values):
                ax.hist(
                    values,
                    bins=20,
                    alpha=0.75,
                )

            ax.set_xlabel("Metric value")

        ax.set_title(label)
        ax.set_ylabel("Frequency / metric")

    for ax in axes.ravel()[len(panels):]:
        ax.set_visible(False)

    path = (
        output_dir
        / structure
        / "scenarios"
        / _safe_name(scenario)
        / part
        / f"{scenario}_{part}_metric_grid.png"
    )

    return _save(
        fig,
        path,
        f"{_scenario_title(scenario)}: metric summary, {part} set",
        _subtitle(structure, setting),
    )


# ============================================================
# 6. ALL-SCENARIO COMPARISON CHARTS
# ============================================================

def _all_scenario_cate_charts(
    df,
    metric,
    structure,
    setting,
    part,
    output_dir,
):
    """Compare all PS scenarios for a CATE metric."""

    column = f"{part}_{metric}"

    if column not in df.columns:
        return []

    valid = df[
        (df["structure"] == structure)
        & (df["setting"] == setting)
    ].dropna(subset=[column]).copy()

    if valid.empty:
        return []

    output = (
        output_dir
        / structure
        / "all_scenarios"
        / part
    )

    output.mkdir(parents=True, exist_ok=True)

    written = []

    # --------------------------------------------------------
    # Scenario-wise RMSE / metric comparison
    # --------------------------------------------------------

    summary = (
        valid.groupby(
            ["misspecification", "estimator"],
            dropna=False,
        )[column]
        .mean()
        .reset_index()
    )

    scenarios = sorted(
        summary["misspecification"].unique(),
        key=_scenario_sort_key,
    )

    estimators = _estimator_list(valid)

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(scenarios))
    width = 0.8 / max(len(estimators), 1)

    for i, estimator in enumerate(estimators):

        values = []

        for scenario in scenarios:

            selected = summary[
                (summary["misspecification"] == scenario)
                & (summary["estimator"] == estimator)
            ]

            values.append(
                selected[column].iloc[0]
                if not selected.empty
                else np.nan
            )

        ax.bar(
            x + i * width,
            values,
            width,
            label=estimator,
            color=ESTIMATOR_COLORS.get(
                estimator,
                "#888888",
            ),
        )

    ax.set_xticks(
        x + width * (len(estimators) - 1) / 2
    )

    ax.set_xticklabels(
        [
            _scenario_label(s)
            for s in scenarios
        ],
        rotation=35,
        ha="right",
    )

    ax.set_xlabel("Propensity-score scenario")
    ax.set_ylabel(CATE_METRICS[metric][0])
    ax.legend()

    written.append(
        _save(
            fig,
            output / f"{metric}_scenario_comparison.png",
            f"{CATE_METRICS[metric][0]} across propensity-score scenarios, {part} set",
            _subtitle(structure, setting),
        )
    )

    # --------------------------------------------------------
    # Heatmap: scenario x estimator
    # --------------------------------------------------------

    pivot = summary.pivot_table(
        index="misspecification",
        columns="estimator",
        values=column,
        aggfunc="mean",
    )

    pivot = pivot.reindex(
        index=scenarios,
        columns=estimators,
    )

    if not pivot.empty:

        fig, ax = plt.subplots(
            figsize=(10, max(5, len(scenarios) * 0.55))
        )

        sns.heatmap(
            pivot,
            annot=True,
            fmt=".3f",
            cmap="YlGnBu",
            linewidths=0.4,
            ax=ax,
        )

        ax.set_xlabel("Estimator")
        ax.set_ylabel("PS scenario")

        written.append(
            _save(
                fig,
                output / f"{metric}_heatmap.png",
                f"{CATE_METRICS[metric][0]} across propensity-score scenarios, {part} set",
                _subtitle(structure, setting),
            )
        )

    # --------------------------------------------------------
    # Sample-size line charts
    # --------------------------------------------------------

    sizes = sorted(
        valid["n"].dropna().unique()
    )

    if len(sizes) > 1:

        for scenario in scenarios:

            subset = valid[
                valid["misspecification"] == scenario
            ]

            fig, ax = plt.subplots(figsize=(8, 5))

            for estimator in estimators:

                values = (
                    subset[
                        subset["estimator"] == estimator
                    ]
                    .groupby("n")[column]
                    .mean()
                    .reset_index()
                    .sort_values("n")
                )

                if values.empty:
                    continue

                ax.plot(
                    _positions(values["n"], sizes),
                    values[column],
                    marker="o",
                    label=estimator,
                    color=ESTIMATOR_COLORS.get(
                        estimator,
                        "#888888",
                    ),
                )

            _set_n_axis(ax, sizes)
            ax.set_xlabel("Sample size (n)")
            ax.set_ylabel(CATE_METRICS[metric][0])
            ax.legend()

            written.append(
                _save(
                    fig,
                    output / (
                        f"{metric}_sample_size_"
                        f"{_safe_name(scenario)}.png"
                    ),
                    f"{_scenario_title(scenario)}: {CATE_METRICS[metric][0]} by sample size, {part} set",
                    _subtitle(structure, setting),
                )
            )

    return written


def _all_scenario_ps_charts(
    df,
    metric,
    structure,
    setting,
    part,
    output_dir,
):
    """Compare propensity-score performance across scenarios."""

    candidates = [
        f"ps_{part}_{metric}",
        f"ps_{metric}",
        metric,
    ]

    column = next(
        (c for c in candidates if c in df.columns),
        None,
    )

    if column is None:
        return []

    valid = df[
        (df["structure"] == structure)
        & (df["setting"] == setting)
    ].dropna(subset=[column]).copy()

    if valid.empty:
        return []

    output = (
        output_dir
        / structure
        / "all_scenarios"
        / part
    )

    output.mkdir(parents=True, exist_ok=True)

    summary = (
        valid.groupby(
            "misspecification",
            dropna=False,
        )[column]
        .mean()
        .reset_index()
        .sort_values(
            "misspecification",
            key=lambda s: s.map(
                lambda x: _scenario_sort_key(x)
            ),
        )
    )

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        summary["misspecification"].astype(str),
        summary[column],
    )

    ax.set_xlabel("Propensity-score scenario")
    ax.set_ylabel(PS_METRICS[metric][0])
    ax.tick_params(
        axis="x",
        rotation=35,
    )

    path = _save(
        fig,
        output / f"{metric}_scenario_comparison.png",
        f"{PS_METRICS[metric][0]} across propensity-score scenarios, {part} set",
        _subtitle(structure, setting),
    )

    return [path]


# ============================================================
# 7. ESTIMATOR COMPARISON
# ============================================================

def _estimator_comparison(
    df,
    structure,
    setting,
    part,
    output_dir,
):
    """Create grouped comparison charts for estimator families."""

    written = []

    output = (
        output_dir
        / structure
        / "all_scenarios"
        / part
    )

    output.mkdir(parents=True, exist_ok=True)

    groups = {
        "Meta_Learners": [
            "X-Learner",
            "R-Learner",
            "DR-Learner",
        ],
        "All_Estimators": ESTIMATOR_ORDER,
        "Forest_and_DML": [
            "Causal Forest",
            "Double ML",
        ],
        "AIPW_and_DR": [
            "AIPW",
            "DR-Learner",
        ],
    }

    column = f"{part}_rmse"

    if column not in df.columns:
        return written

    valid = df[
        (df["structure"] == structure)
        & (df["setting"] == setting)
    ].dropna(subset=[column])

    if valid.empty:
        return written

    for group_name, group_estimators in groups.items():

        subset = valid[
            valid["estimator"].isin(group_estimators)
        ]

        if subset.empty:
            continue

        summary = (
            subset.groupby(
                ["misspecification", "estimator"],
            )[column]
            .mean()
            .reset_index()
        )

        scenarios = sorted(
            summary["misspecification"].unique(),
            key=_scenario_sort_key,
        )

        fig, ax = plt.subplots(figsize=(11, 6))

        for estimator in group_estimators:

            values = summary[
                summary["estimator"] == estimator
            ]

            if values.empty:
                continue

            values = (
                values.set_index("misspecification")
                .reindex(scenarios)
                .reset_index()
            )

            ax.plot(
                values["misspecification"],
                values[column],
                marker="o",
                label=estimator,
                color=ESTIMATOR_COLORS.get(
                    estimator,
                    "#888888",
                ),
            )

        ax.set_xlabel("PS scenario")
        ax.set_ylabel("CATE RMSE")
        ax.tick_params(axis="x", rotation=35)
        ax.legend()

        written.append(
            _save(
                fig,
                output / f"estimator_group_{group_name}.png",
                f"CATE RMSE across scenarios: {group_name.replace('_', ' ')}, {part} set",
                _subtitle(structure, setting),
            )
        )

    return written


# ============================================================
# 8. TRAIN VS TEST COMPARISON
# ============================================================

def _train_test_comparison(
    train_df,
    test_df,
    structure,
    setting,
    output_dir,
):
    """Compare train and test CATE RMSE."""

    column_train = "train_rmse"
    column_test = "test_rmse"

    if (
        column_train not in train_df.columns
        or column_test not in test_df.columns
    ):
        return []

    train = train_df[
        (train_df["structure"] == structure)
        & (train_df["setting"] == setting)
    ]

    test = test_df[
        (test_df["structure"] == structure)
        & (test_df["setting"] == setting)
    ]

    if train.empty or test.empty:
        return []

    keys = [
        "misspecification",
        "n",
        "estimator",
    ]

    train_summary = (
        train.groupby(keys)[column_train]
        .mean()
        .reset_index()
        .rename(columns={column_train: "train_rmse_mean"})
    )

    test_summary = (
        test.groupby(keys)[column_test]
        .mean()
        .reset_index()
        .rename(columns={column_test: "test_rmse_mean"})
    )

    merged = train_summary.merge(
        test_summary,
        on=keys,
        how="inner",
    )

    if merged.empty:
        return []

    output = (
        output_dir
        / structure
        / "all_scenarios"
    )

    output.mkdir(parents=True, exist_ok=True)

    written = []

    for scenario in sorted(
        merged["misspecification"].unique(),
        key=_scenario_sort_key,
    ):

        subset = merged[
            merged["misspecification"] == scenario
        ]

        fig, ax = plt.subplots(figsize=(9, 5))

        estimators = _estimator_list(
            subset.rename(
                columns={"estimator": "estimator"}
            )
        )

        x = np.arange(len(estimators))
        width = 0.35

        train_values = []
        test_values = []

        for estimator in estimators:

            row = subset[
                subset["estimator"] == estimator
            ]

            train_values.append(
                row["train_rmse_mean"].mean()
            )

            test_values.append(
                row["test_rmse_mean"].mean()
            )

        ax.bar(
            x - width / 2,
            train_values,
            width,
            label="Train",
        )

        ax.bar(
            x + width / 2,
            test_values,
            width,
            label="Test",
        )

        ax.set_xticks(x)
        ax.set_xticklabels(
            estimators,
            rotation=30,
            ha="right",
        )

        ax.set_ylabel("CATE RMSE")
        ax.legend()

        written.append(
            _save(
                fig,
                output / f"{_safe_name(scenario)}_train_vs_test.png",
                f"{_scenario_title(scenario)}: train vs test CATE RMSE",
                _subtitle(structure, setting),
            )
        )

    return written


# ============================================================
# 9. METRIC TABLES
# ============================================================

def _make_metric_tables(
    cate_df,
    ps_df,
    structure,
    setting,
    part,
    output_dir,
):
    """Save CSV and PNG tables for available metrics."""

    output = (
        output_dir
        / structure
        / "tables"
        / part
    )

    output.mkdir(parents=True, exist_ok=True)

    tables = {}

    for metric, (label, _) in CATE_METRICS.items():

        column = f"{part}_{metric}"

        if column not in cate_df.columns:
            continue

        valid = cate_df[
            (cate_df["structure"] == structure)
            & (cate_df["setting"] == setting)
        ]

        if valid.empty:
            continue

        table = (
            valid.groupby(
                ["misspecification", "n", "estimator"],
                dropna=False,
            )[column]
            .agg(["mean", "std", "count"])
            .reset_index()
        )

        if table.empty:
            continue

        tables[f"CATE_{metric}"] = table

        table.to_csv(
            output / f"{metric}_table.csv",
            index=False,
        )

        _table_png(
            table,
            ["misspecification", "n", "estimator", "mean", "std", "count"],
            output / f"{metric}_table.png",
            f"{label} – {part.title()}",
        )

    for metric, (label, _) in PS_METRICS.items():

        candidates = [
            f"ps_{part}_{metric}",
            f"ps_{metric}",
            metric,
        ]

        column = next(
            (c for c in candidates if c in ps_df.columns),
            None,
        )

        if column is None:
            continue

        valid = ps_df[
            (ps_df["structure"] == structure)
            & (ps_df["setting"] == setting)
        ]

        if valid.empty:
            continue

        table = (
            valid.groupby(
                ["misspecification", "n"],
                dropna=False,
            )[column]
            .agg(["mean", "std", "count"])
            .reset_index()
        )

        if table.empty:
            continue

        tables[f"PS_{metric}"] = table

        table.to_csv(
            output / f"ps_{metric}_table.csv",
            index=False,
        )

        _table_png(
            table,
            ["misspecification", "n", "mean", "std", "count"],
            output / f"ps_{metric}_table.png",
            f"{label} – {part.title()}",
        )

    return tables


def _table_png(table, columns, path, title):
    """Render a DataFrame as a PNG table."""

    available = [
        column
        for column in columns
        if column in table.columns
    ]

    if not available:
        return None

    display = table[available].copy()

    numeric = display.select_dtypes(
        include=[np.number]
    ).columns

    for column in numeric:
        display[column] = display[column].map(
            lambda x: (
                f"{x:.4f}"
                if pd.notna(x)
                else ""
            )
        )

    fig_height = max(
        2.5,
        0.35 * len(display) + 1.5,
    )

    fig, ax = plt.subplots(
        figsize=(12, fig_height)
    )

    ax.axis("off")

    tbl = ax.table(
        cellText=display.values,
        colLabels=display.columns,
        loc="center",
        cellLoc="center",
    )

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)
    tbl.scale(1, 1.35)

    return _save(
        fig,
        path,
        title,
    )


def _best_estimator_table(cate_df, part):
    """Identify the estimator with the lowest average CATE RMSE."""

    column = f"{part}_rmse"

    if column not in cate_df.columns:
        return pd.DataFrame()

    valid = cate_df.dropna(
        subset=[column]
    )

    if valid.empty:
        return pd.DataFrame()

    summary = (
        valid.groupby(
            [
                "structure",
                "setting",
                "misspecification",
                "n",
                "estimator",
            ],
            dropna=False,
        )[column]
        .mean()
        .reset_index()
    )

    best = (
        summary.sort_values(column)
        .groupby(
            [
                "structure",
                "setting",
                "misspecification",
                "n",
            ],
            as_index=False,
        )
        .first()
    )

    return best.rename(
        columns={
            "estimator": "best_estimator",
            column: "best_rmse",
        }
    )


# ============================================================
# 10. EXCEL WORKBOOK
# ============================================================

def _save_excel(
    tables_by_part,
    output_path,
):
    """Save all available train/test tables in one workbook."""

    output_path = Path(output_path)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with pd.ExcelWriter(
        output_path,
        engine="openpyxl",
    ) as writer:

        for part, tables in tables_by_part.items():

            if part == "best_estimators":
                continue

            for name, table in tables.items():

                sheet = f"{part}_{name}"[:31]

                table.to_excel(
                    writer,
                    sheet_name=sheet,
                    index=False,
                )

        for part, best in tables_by_part.get(
            "best_estimators",
            {},
        ).items():

            if not best.empty:
                best.to_excel(
                    writer,
                    sheet_name=f"{part}_best"[:31],
                    index=False,
                )


# ============================================================
# 11. INDEX FILE
# ============================================================

def _write_index(output_dir, written):
    """Write an index of generated chart files."""

    output_dir = Path(output_dir)

    index_file = output_dir / "INDEX.md"

    lines = [
        "# Simulation plots",
        "",
        f"Total generated files: {len(written)}",
        "",
    ]

    for path in sorted(
        set(Path(p) for p in written),
        key=lambda p: str(p),
    ):

        try:
            relative = path.relative_to(output_dir)
        except ValueError:
            relative = path

        lines.append(
            f"- [{relative}]({relative.as_posix()})"
        )

    index_file.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ============================================================
# 12. MAIN PLOTTING FUNCTION
# ============================================================

def make_all_plots(
    results_dir: Path,
    output_dir: Path,
) -> list[Path]:
    """
    Generate all train/test plots and metric tables.

    Parameters
    ----------
    results_dir:
        Results directory containing metrics/cate_train,
        metrics/cate_test, metrics/propensity_train and
        metrics/propensity_test.

    output_dir:
        Root output directory for generated plots.

    Returns
    -------
    list[Path]
        Paths of generated chart and table files.
    """

    _style()

    results_dir = Path(results_dir)
    output_dir = Path(output_dir)

    data = _load(results_dir)

    required = [
        "cate_train",
        "cate_test",
        "ps_train",
        "ps_test",
    ]

    missing = [
        key
        for key in required
        if data[key].empty
    ]

    if missing:
        raise FileNotFoundError(
            "The following metric datasets are empty or missing: "
            + ", ".join(missing)
        )

    written = []

    tables_by_part = {
        "train": {},
        "test": {},
        "best_estimators": {},
    }

    structures = sorted(
        set(data["cate_train"]["structure"])
        | set(data["cate_test"]["structure"])
    )

    settings = sorted(
        set(data["cate_train"]["setting"])
        | set(data["cate_test"]["setting"])
    )

    for structure in structures:

        for setting in settings:

            logging.info(
                "Creating plots: structure=%s, setting=%s",
                structure,
                setting,
            )

            for part in ("train", "test"):

                cate_df = data[f"cate_{part}"]
                ps_df = data[f"ps_{part}"]

                cate_subset = cate_df[
                    (cate_df["structure"] == structure)
                    & (cate_df["setting"] == setting)
                ]

                ps_subset = ps_df[
                    (ps_df["structure"] == structure)
                    & (ps_df["setting"] == setting)
                ]

                if cate_subset.empty and ps_subset.empty:
                    continue

                scenarios = sorted(
                    set(cate_subset["misspecification"])
                    | set(ps_subset["misspecification"]),
                    key=_scenario_sort_key,
                )

                # ------------------------------------------------
                # Individual scenario charts
                # ------------------------------------------------

                ylims = _shared_limits(
                    cate_subset, part, structure, setting
                )

                for scenario in scenarios:

                    written += _scenario_cate_charts(
                        cate_subset,
                        scenario,
                        structure,
                        setting,
                        part,
                        output_dir,
                        ylims,
                    )

                    written += _scenario_ps_charts(
                        ps_subset,
                        scenario,
                        structure,
                        setting,
                        part,
                        output_dir,
                    )

                    grid = _scenario_grid(
                        cate_subset,
                        ps_subset,
                        scenario,
                        structure,
                        setting,
                        part,
                        output_dir,
                    )

                    if grid is not None:
                        written.append(grid)

                # ------------------------------------------------
                # All-scenario CATE comparisons
                # ------------------------------------------------

                for metric in CATE_METRICS:

                    written += _all_scenario_cate_charts(
                        cate_subset,
                        metric,
                        structure,
                        setting,
                        part,
                        output_dir,
                    )

                # ------------------------------------------------
                # All-scenario PS comparisons
                # ------------------------------------------------

                for metric in PS_METRICS:

                    written += _all_scenario_ps_charts(
                        ps_subset,
                        metric,
                        structure,
                        setting,
                        part,
                        output_dir,
                    )

                # ------------------------------------------------
                # Estimator comparisons
                # ------------------------------------------------

                written += _estimator_comparison(
                    cate_subset,
                    structure,
                    setting,
                    part,
                    output_dir,
                )

                # ------------------------------------------------
                # Tables
                # ------------------------------------------------

                tables = _make_metric_tables(
                    cate_subset,
                    ps_subset,
                    structure,
                    setting,
                    part,
                    output_dir,
                )

                tables_by_part[part].update(
                    {
                        f"{structure}_{setting}_{name}": table
                        for name, table in tables.items()
                    }
                )

                best = _best_estimator_table(
                    cate_subset,
                    part,
                )

                if not best.empty:

                    tables_by_part["best_estimators"][
                        f"{structure}_{setting}_{part}"
                    ] = best

                    best_path = (
                        output_dir
                        / structure
                        / "tables"
                        / part
                        / "best_estimators.csv"
                    )

                    best_path.parent.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    best.to_csv(
                        best_path,
                        index=False,
                    )

                written.append(
                    output_dir
                    / structure
                    / "tables"
                    / part
                    / "best_estimators.csv"
                ) if not best.empty else None

            # ----------------------------------------------------
            # Train vs test comparisons
            # ----------------------------------------------------

            written += _train_test_comparison(
                data["cate_train"],
                data["cate_test"],
                structure,
                setting,
                output_dir,
            )

    # ------------------------------------------------------------
    # Excel workbook
    # ------------------------------------------------------------

    for structure in structures:

        structure_tables = {
            "train": {},
            "test": {},
            "best_estimators": {},
        }

        for part in ("train", "test"):

            prefix = f"{structure}_"

            structure_tables[part] = {
                name[len(prefix):]: table
                for name, table in tables_by_part[part].items()
                if name.startswith(prefix)
            }

        def _best(part):
            frames = [
                table
                for key, table in tables_by_part["best_estimators"].items()
                if key.startswith(f"{structure}_") and key.endswith(f"_{part}")
            ]
            return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

        structure_tables["best_estimators"] = {
            "train": _best("train"),
            "test": _best("test"),
        }

        excel_path = (
            output_dir
            / structure
            / "tables"
            / "all_tables.xlsx"
        )

        _save_excel(
            structure_tables,
            excel_path,
        )

        written.append(excel_path)

    _write_index(
        output_dir,
        written,
    )

    logging.info(
        "Plot generation completed. Files generated: %d",
        len(written),
    )

    return written


# ============================================================
# 13. COMMAND LINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Generate train/test CATE and propensity-score plots."
        )
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    results_dir = args.results_dir
    output_dir = args.output_dir

    # The default folder holds one sub-folder per scenario plus "combined".
    # If it has no metrics/ of its own, use the combined results.
    if not any((results_dir / "metrics" / "cate_test").glob("*.csv")):
        combined = results_dir / "combined"
        if (combined / "metrics").is_dir():
            results_dir = combined
            if args.output_dir == DEFAULT_OUTPUT:
                output_dir = combined / "figures"
            print(f"Using combined results: {results_dir}")
        else:
            raise SystemExit(
                f"No metrics folder found in {results_dir}. Use "
                "--results-dir with a scenario folder or the combined folder."
            )

    generated = make_all_plots(
        results_dir,
        output_dir,
    )

    print(
        f"\nPlot generation completed. "
        f"{len(generated)} files generated."
    )

    print(
        f"Output directory: {output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
