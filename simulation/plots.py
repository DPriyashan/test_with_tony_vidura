"""
simulation/plots.py

Figures and tables for the CATE propensity-score misspecification study.

THESIS_STYLE (switch near the top of the file, default True)
    True  : formal axis titles on every chart (x: "PS scenario", "Estimator" or
            "Sample size (n)"; y: the metric name such as "RMSE"), a short
            plain title, reading hints moved into the grey line under the
            title, and 300 dpi images.
    False : the earlier short working labels ("lower is better" etc.), 160 dpi.
    Put the "lower is better" explanation in the figure caption in the thesis.

Reads the aggregated metrics (all_metrics_long.csv) and, for every
covariate structure x outcome setting (e.g. correlated_S1), writes one
clearly organised folder:

    figures/
      INDEX.md                          list of everything written
      <structure>_<setting>/
        1_bar_charts/
          rmse_by_scenario.png          RMSE, one panel per sample size
          rmse_change_vs_S01.png        RMSE difference from S01 (RMSE - RMSE under S01)
          bias_by_scenario.png          mean CATE bias
        2_line_charts/
          rmse_vs_n.png                 RMSE against sample size, one panel per scenario
          bias_vs_n.png
          pehe_vs_n.png
        2_line_charts/ also holds mse_vs_n.png
        2_line_charts/by_scenario/        one image per scenario: a row of five line
                                          charts (bias, abs bias, RMSE, MSE, PEHE)
                                          e.g. S01_metrics_row.png
        2_line_charts/single_charts/      one chart per image: one metric, one scenario
                                          e.g. S01_rmse.png, S01_bias.png
        9_scenario_grids/                 one image per scenario: rows = bias, abs bias,
                                          RMSE, MSE, PEHE; columns = n = 500, 2500, 5000
                                          S01_boxplots.png (box per estimator)
                                          S01_means_with_interval.png (mean + 95% MC interval)
        5_estimator_comparisons/          line charts for chosen estimator groups
          meta_learners/                  X-, R- and DR-Learner only
          all_estimators/                 AIPW, X-, R- and DR-Learner
          forest_and_dml/                 Causal Forest, Double ML, DR, AIPW
          dr_vs_aipw/                     DR-Learner and AIPW only
        6_coverage/                       CI coverage and width (estimators with CIs)
        8_vs_correct_model/               RMSE ratio and paired PEHE/bias change against S01
        7_boxplots_and_error_bars/        boxplots (estimates, PEHE, bias), win rate, RMSE/PEHE error bars
            (each folder: rmse_vs_n, mse_vs_n, pehe_vs_n, bias_vs_n)
        3_heatmaps/
          rmse.png   mse.png   rmse_change_vs_S01.png   bias.png   pehe.png
        4_tables/
          comparison_<metric>.csv       estimator x scenario, stacked by sample size
          comparison_rmse.png           the same RMSE table as a picture (best per column in bold)
          comparison_tables.xlsx        every metric, one sheet each
          best_estimator.csv            lowest-RMSE estimator per sample size and scenario
          all_metrics_long.csv          the raw numbers behind every figure

Run directly:
    python -m simulation.plots [metrics.csv] [figures_dir]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed; works on servers and in workers

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SUMMARY = (
    PROJECT_ROOT / "results" / "main_experiments" / "summary"
    / "all_metrics_long.csv"
)
DEFAULT_FIGURES = PROJECT_ROOT / "results" / "main_experiments" / "figures"


# ============================================================
# STYLE
# ============================================================

# Categorical slots (6 estimators) in fixed order (validated palette; the adjacent-pair
# colour-blind and normal-vision checks pass). Colour follows the estimator,
# never its rank, so filtering scenarios never repaints the others.
ESTIMATOR_ORDER = [
    "AIPW", "X-Learner", "R-Learner", "DR-Learner",
    "Causal Forest", "Double ML",
]

ESTIMATOR_COLOURS = {
    "AIPW": "#2a78d6",        # blue
    "X-Learner": "#eda100",   # yellow
    "R-Learner": "#e87ba4",   # magenta
    "DR-Learner": "#008300",  # green
    "Causal Forest": "#7a4cc2",  # purple
    "Double ML": "#4a4a4a",      # dark grey
}

# Thesis style: formal axis titles on every chart, plain chart titles, higher
# resolution. Set to False to go back to the short working labels.
THESIS_STYLE = True


def _lab(thesis: str, working: str) -> str:
    """Return the thesis wording or the short working wording."""
    return thesis if THESIS_STYLE else working


SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"

CORRECT_SCENARIO_ID = "S01"

# Heat-map colour scales.
# Magnitude (RMSE): one hue, light -> dark (blue ramp steps 100-700).
SEQ_RAMP = [
    "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
    "#256abf", "#184f95", "#0d366b",
]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)

# Polarity (change, bias): blue <-> red around a neutral grey midpoint,
# with the scale centred on zero.
DIV_NEUTRAL = "#f0efec"
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#2a78d6", DIV_NEUTRAL, "#e34948"]
)

# Estimator groups compared in separate line charts (folder name -> members).
ESTIMATOR_GROUPS = {
    "meta_learners": {
        "title": "Meta-learners: X-, R- and DR-Learner",
        "members": ["X-Learner", "R-Learner", "DR-Learner"],
    },
    "all_estimators": {
        "title": "All estimators",
        "members": ["AIPW", "X-Learner", "R-Learner", "DR-Learner",
                    "Causal Forest", "Double ML"],
    },
    "forest_and_dml": {
        "title": "Causal Forest and Double ML versus DR-Learner and AIPW",
        "members": ["Causal Forest", "Double ML", "DR-Learner", "AIPW"],
    },
    "dr_vs_aipw": {
        "title": "DR-Learner versus AIPW",
        "members": ["DR-Learner", "AIPW"],
    },
}

# Line charts drawn for every group: (metric column, file name, heading, zero line)
GROUP_LINE_METRICS = [
    ("rmse", "rmse_vs_n.png", "CATE error (RMSE) as the sample grows", False),
    ("mean_mse", "mse_vs_n.png", "CATE mean squared error (MSE) as the sample grows", False),
    ("mean_pehe", "pehe_vs_n.png", "PEHE as the sample grows", False),
    ("mean_bias", "bias_vs_n.png", "CATE bias as the sample grows", True),
    ("mean_abs_bias", "abs_bias_vs_n.png",
     "Absolute CATE bias as the sample grows", False),
]

STRUCTURE_LABEL = {
    "independent": "independent covariates",
    "correlated": "correlated covariates",
}


def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": TEXT_PRIMARY,
        "axes.labelcolor": TEXT_SECONDARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "figure.dpi": 100,
        "savefig.dpi": 300 if THESIS_STYLE else 160,
    })


# ============================================================
# HELPERS
# ============================================================

# Short readable names for the scenario IDs in build_ps_scenarios.py.
SCENARIO_LABELS = {
    "S01": "correct",
    "S02": "omit X4",
    "S03": "omit X7",
    "S04_1": "omit X1\u00d7X2",
    "S04_2": "omit X3\u00d7X6",
    "S04_3": "no interactions",
    "S05": "add X8",
    "S06_1": "add X3\u00d7X4",
    "S06_2": "add X6\u00d7X7",
    "S07": "add squares",
    "S08_1": "RF model",
    "S08_2": "SVM model",
    "S09_1_RF": "omit X4+RF",
    "S09_1_SVM": "omit X4+SVM",
    "S09_2_RF": "omit X1\u00d7X2+RF",
    "S09_2_SVM": "omit X1\u00d7X2+SVM",
    "S09_3_RF": "squares+RF",
    "S09_3_SVM": "squares+SVM",
}


def _scenario_id(name: str) -> str:
    """Return the scenario ID: 'S04_2' stays 'S04_2'; 'S02_omit_X1' -> 'S02'."""
    match = re.match(r"S\d+(?:_\d+)?(?:_(?:RF|SVM))?", str(name))
    return match.group(0) if match else str(name).split("_")[0]


def _scenario_label(name: str) -> str:
    """Two-line tick label: the scenario ID, then a short readable name."""
    sid = _scenario_id(name)
    label = SCENARIO_LABELS.get(sid)

    if label is not None:
        return f"{sid}\n{label}"

    parts = str(name).split("_", 1)
    if len(parts) == 1:
        return parts[0]
    return f"{parts[0]}\n{parts[1].replace('_', ' ')}"


def _load(summary_csv: Path) -> pd.DataFrame:
    summary_csv = Path(summary_csv)

    if not summary_csv.is_file():
        raise FileNotFoundError(
            f"Metrics file not found: {summary_csv}\n"
            "Run the Monte Carlo simulation first."
        )

    df = pd.read_csv(summary_csv)

    required = {
        "structure", "setting", "n", "misspecification",
        "estimator", "rmse",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Metrics file is missing columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Metrics file is empty.")

    # The runner appends one block per cell; keep the latest if a cell
    # was run twice.
    keys = ["structure", "setting", "n", "misspecification", "estimator"]
    return df.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)


def _estimators_present(df: pd.DataFrame) -> list[str]:
    present = set(df["estimator"])
    ordered = [e for e in ESTIMATOR_ORDER if e in present]
    return ordered + sorted(present - set(ordered))


def _scenarios_present(df: pd.DataFrame) -> list[str]:
    return sorted(df["misspecification"].unique(), key=_scenario_id)


def _colour(estimator: str) -> str:
    return ESTIMATOR_COLOURS.get(estimator, "#7a7975")


def _legend(fig, estimators: list[str]) -> None:
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=_colour(e)) for e in estimators
    ]
    fig.legend(
        handles,
        estimators,
        loc="lower center",
        ncol=len(estimators),
        bbox_to_anchor=(0.5, -0.01),
        handlelength=1.0,
        columnspacing=1.6,
    )


def _finish(fig, title: str, subtitle: str, path: Path,
            xlabel: str = "PS scenario") -> None:
    # Axis title on the x-axis of the bottom row of panels, unless the plot
    # function already set one (for example "Sample size (n)").
    panels = [a for a in fig.axes if a.get_visible()
              and hasattr(a, "get_subplotspec")
              and a.get_subplotspec() is not None]
    for ax in panels:
        spec = ax.get_subplotspec()
        below = [
            other for other in panels
            if other is not ax
            and other.get_subplotspec().colspan == spec.colspan
            and other.get_subplotspec().rowspan.start > spec.rowspan.start
        ]
        if not below and not ax.get_xlabel():
            ax.set_xlabel(xlabel)

    # Thesis style: the reading hint after ';' moves into the grey line under
    # the title, so the title itself stays short and formal.
    if THESIS_STYLE and ";" in title:
        title, note = title.split(";", 1)
        subtitle = f"{subtitle}  |  {note.strip()}"

    # Place the heading by absolute height (inches), so it never overlaps
    # regardless of how tall or wide the figure is.
    height = fig.get_figheight()
    fig.text(0.01, 1 - 0.18 / height, title, ha="left", va="center",
             fontsize=13, fontweight="bold")
    fig.text(0.01, 1 - 0.50 / height, subtitle, ha="left", va="center",
             fontsize=9.5, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0.07, 1, 1 - 0.75 / height))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _grouped_bars(ax, values: pd.DataFrame, estimators: list[str]) -> None:
    """values: rows = scenarios, columns = estimators."""
    n_groups = len(values)
    n_bars = len(estimators)
    width = 0.8 / n_bars
    x = np.arange(n_groups)

    for i, estimator in enumerate(estimators):
        heights = values[estimator].to_numpy(dtype=float)
        ax.bar(
            x - 0.4 + width * (i + 0.5),
            heights,
            width=width,
            color=_colour(estimator),
            edgecolor=SURFACE,   # 2px surface gap between neighbouring bars
            linewidth=1.0,
            zorder=3,
        )


# ============================================================
# BAR AND LINE CHARTS
# ============================================================

METRIC_LABEL = {
    "rmse": _lab("RMSE", "RMSE of estimated CATE (lower is better)"),
    "mean_bias": _lab("Mean bias", "Mean CATE bias (0 = unbiased)"),
    "mean_abs_bias": _lab("Mean absolute bias",
                          "Mean absolute bias |bias| (lower is better)"),
    "mean_pehe": _lab("Mean PEHE", "Mean PEHE (lower is better)"),
    "mean_mse": _lab("Mean squared error",
                     "Mean squared error (lower is better)"),
}


def _wide(sub, n, metric, scenarios, estimators):
    """Rows = scenarios, columns = estimators, for one sample size."""
    return (
        sub[sub["n"] == n]
        .pivot(index="misspecification", columns="estimator", values=metric)
        .reindex(index=scenarios, columns=estimators)
    )


def _plot_bars(sub, metric, estimators, scenarios, sizes, path, subtitle,
               title, zero_line=False):
    if metric not in sub.columns:
        return False

    fig, axes = plt.subplots(
        1, len(sizes), figsize=(5.2 * len(sizes), 4.4), sharey=True,
        squeeze=False,
    )

    for ax, n in zip(axes[0], sizes):
        _grouped_bars(ax, _wide(sub, n, metric, scenarios, estimators),
                      estimators)
        ax.set_title(f"n = {n}")
        ax.set_xticks(np.arange(len(scenarios)))
        ax.set_xticklabels([_scenario_label(s) for s in scenarios],
                           fontsize=8)
        ax.grid(axis="x", visible=False)
        if zero_line:
            ax.axhline(0, color=TEXT_SECONDARY, linewidth=1.0, zorder=4)
        else:
            ax.set_ylim(bottom=0)

    axes[0][0].set_ylabel(METRIC_LABEL[metric])
    _legend(fig, estimators)
    _finish(fig, title, subtitle, path)
    return True


def _plot_rmse_change(sub, estimators, scenarios, sizes, path, subtitle):
    reference = next(
        (s for s in scenarios if _scenario_id(s) == CORRECT_SCENARIO_ID),
        None,
    )
    if reference is None:
        return False

    others = [s for s in scenarios if s != reference]
    if not others:
        return False

    fig, axes = plt.subplots(
        1, len(sizes), figsize=(5.2 * len(sizes), 4.4), sharey=True,
        squeeze=False,
    )

    for ax, n in zip(axes[0], sizes):
        wide = _wide(sub, n, "rmse", scenarios, estimators)
        change = wide.loc[others] - wide.loc[reference]

        _grouped_bars(ax, change, estimators)
        ax.axhline(0, color=TEXT_SECONDARY, linewidth=1.0, zorder=4)
        ax.set_title(f"n = {n}")
        ax.set_xticks(np.arange(len(others)))
        ax.set_xticklabels([_scenario_label(s) for s in others], fontsize=8)
        ax.grid(axis="x", visible=False)

    axes[0][0].set_ylabel(
        _lab(f"RMSE difference from {CORRECT_SCENARIO_ID}",
             f"RMSE minus RMSE under {CORRECT_SCENARIO_ID} (above 0 = worse)")
    )
    _legend(fig, estimators)
    _finish(fig, f"RMSE difference from {CORRECT_SCENARIO_ID} "
                 "by propensity-score model",
            subtitle, path)
    return True


def _plot_metric_vs_n(sub, metric, estimators, scenarios, sizes, path,
                      subtitle, title, zero_line=False, reference=None):
    if len(sizes) < 2 or metric not in sub.columns:
        return False

    cols = min(3, len(scenarios))
    rows = int(np.ceil(len(scenarios) / cols))

    fig, axes = plt.subplots(
        rows, cols, figsize=(4.6 * cols, 3.6 * rows), sharex=True,
        sharey=True, squeeze=False,
    )

    for ax, scenario in zip(axes.ravel(), scenarios):
        for estimator in estimators:
            line = (
                sub[(sub["misspecification"] == scenario)
                    & (sub["estimator"] == estimator)]
                .sort_values("n")
            )
            ax.plot(
                line["n"], line[metric],
                color=_colour(estimator), linewidth=2.0,
                marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5,
                zorder=3,
            )
        if zero_line:
            ax.axhline(0, color=TEXT_SECONDARY, linewidth=1.0, zorder=2)
        if reference is not None:
            # e.g. the nominal 95% coverage level
            ax.axhline(reference, color=TEXT_SECONDARY, linewidth=1.0,
                       linestyle="--", zorder=2)
        ax.set_title(_scenario_label(scenario).replace("\n", "  "))
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(n) for n in sizes])
        ax.minorticks_off()

    for ax in axes.ravel()[len(scenarios):]:
        ax.set_visible(False)

    short = {"rmse": "RMSE", "mean_bias": "Mean bias",
             "mean_abs_bias": "Mean absolute bias",
             "mean_pehe": "Mean PEHE", "mean_mse": "Mean MSE",
             "mean_coverage": _lab("CI coverage",
                                   "CI coverage (dashed = 95%)"),
             "mean_ci_width": "Mean CI width"}.get(metric, metric)
    for ax in axes[:, 0]:
        ax.set_ylabel(short)
    for ax in axes[-1]:
        ax.set_xlabel(_lab("Sample size (n)", "sample size n"))

    _legend(fig, estimators)
    _finish(fig, title, subtitle, path,
            xlabel=_lab("Sample size (n)", "sample size n"))
    return True


# ============================================================
# ONE ROW OF LINE CHARTS PER SCENARIO
# ============================================================

# (column, panel title, draw a zero line?)
SCENARIO_ROW_PANELS = [
    ("mean_bias", "Bias", True),
    ("mean_abs_bias", "Absolute bias", False),
    ("rmse", "RMSE", False),
    ("mean_mse", "MSE", False),
    ("mean_pehe", "PEHE", False),
]


def _plot_scenario_row(sub, scenario, structure, estimators, sizes, path):
    """
    One image for ONE scenario: a single row of five line charts
    (bias, absolute bias, RMSE, MSE, PEHE against sample size n),
    one line per estimator.
    """
    data = sub[sub["misspecification"] == scenario]
    panels = [p for p in SCENARIO_ROW_PANELS
              if p[0] in data.columns and not data[p[0]].isna().all()]

    if len(sizes) < 2 or data.empty or not panels:
        return False

    fig, axes = plt.subplots(
        1, len(panels), figsize=(4.0 * len(panels), 3.9), squeeze=False,
    )

    for ax, (column, label, zero_line) in zip(axes.ravel(), panels):
        for estimator in estimators:
            line = (
                data[data["estimator"] == estimator].sort_values("n")
            )
            ax.plot(
                line["n"], line[column],
                color=_colour(estimator), linewidth=2.0,
                marker="o", markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5,
                zorder=3,
            )
        if zero_line:
            ax.axhline(0, color=TEXT_SECONDARY, linewidth=1.0, zorder=2)
        ax.set_title(label)
        ax.set_ylabel("")
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(n) for n in sizes])
        ax.minorticks_off()
        ax.set_xlabel(_lab("Sample size (n)", "sample size n"))

    title = (f"Scenario {_scenario_id(scenario)}  |  "
             f"{STRUCTURE_LABEL.get(structure, structure)}")

    _legend(fig, estimators)
    _finish(fig, title, "", path,
            xlabel=_lab("Sample size (n)", "sample size n"))
    return True


# File-name part for each metric of the single charts.
SINGLE_CHART_STEMS = {
    "mean_bias": "bias",
    "mean_abs_bias": "abs_bias",
    "rmse": "rmse",
    "mean_mse": "mse",
    "mean_pehe": "pehe",
}


def _plot_single_chart(sub, scenario, structure, column, label, zero_line,
                       estimators, sizes, path):
    """
    ONE image with ONE chart: one metric for one scenario, against sample
    size n, one line per estimator.
    """
    data = sub[sub["misspecification"] == scenario]

    if (len(sizes) < 2 or data.empty or column not in data.columns
            or data[column].isna().all()):
        return False

    fig, ax = plt.subplots(figsize=(8.0, 4.4))

    for estimator in estimators:
        line = data[data["estimator"] == estimator].sort_values("n")
        ax.plot(
            line["n"], line[column],
            color=_colour(estimator), linewidth=2.2,
            marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=1.5,
            zorder=3,
        )

    if zero_line:
        ax.axhline(0, color=TEXT_SECONDARY, linewidth=1.0, zorder=2)

    ax.set_ylabel(label)
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.minorticks_off()
    ax.set_xlabel(_lab("Sample size (n)", "sample size n"))

    title = (f"Scenario {_scenario_id(scenario)}  |  "
             f"{STRUCTURE_LABEL.get(structure, structure)}  |  {label}")

    _legend(fig, estimators)
    _finish(fig, title, "", path,
            xlabel=_lab("Sample size (n)", "sample size n"))
    return True


# ============================================================
# ONE SCENARIO: GRID OF METRICS (rows) x SAMPLE SIZES (columns)
# ============================================================

# (label, summary column, summary name for mc_lower_/mc_upper_,
#  replicate-level column, zero line?)
SCENARIO_GRID_ROWS = [
    ("Bias", "mean_bias", "bias", "bias", True),
    ("Absolute bias", "mean_abs_bias", "abs_bias", "abs_bias", False),
    ("RMSE", "rmse", "rmse", "rmse", False),
    ("MSE", "mean_mse", "mse", "mse", False),
    ("PEHE", "mean_pehe", "pehe", "pehe", False),
]


def _plot_scenario_grid(kind, sub, rep, scenario, structure, estimators,
                        sizes, path, replicates=None):
    """
    ONE image for ONE scenario.

        Title    : Scenario S01
        Subtitle : independent covariates | 1000 replications per cell
        Columns  : sample sizes (n = 500, n = 2500, n = 5000)
        Rows     : bias, absolute bias, RMSE, MSE, PEHE
        Bottom   : one legend for the estimators

    kind = "boxes" : one box per estimator, the metric of every replication
                     (needs the raw replicate files).
    kind = "dots"  : dot = mean over replications, bar = 95% Monte Carlo
                     interval (from the summary file).
    """
    if kind == "boxes":
        data = None if rep is None else rep[rep["misspecification"] == scenario]
    else:
        data = sub[sub["misspecification"] == scenario]

    if data is None or data.empty:
        return False

    rows = []
    for label, mean_col, short, rep_col, zero in SCENARIO_GRID_ROWS:
        if kind == "boxes":
            usable = rep_col in data.columns
        else:
            usable = {mean_col, f"mc_lower_{short}",
                      f"mc_upper_{short}"} <= set(data.columns)
        if usable:
            rows.append((label, mean_col, short, rep_col, zero))

    sizes = [n for n in sizes if (data["n"] == n).any()]
    if not rows or not sizes:
        return False

    fig, axes = plt.subplots(
        len(rows), len(sizes),
        figsize=(4.6 * len(sizes), 2.7 * len(rows)),
        sharey="row", squeeze=False,
    )
    x = np.arange(len(estimators))

    for r, (label, mean_col, short, rep_col, zero) in enumerate(rows):
        for c, n in enumerate(sizes):
            ax = axes[r][c]
            block = data[data["n"] == n]

            if kind == "boxes":
                values = [
                    block.loc[block["estimator"] == e, rep_col].to_numpy()
                    for e in estimators
                ]
                bp = ax.boxplot(
                    values, patch_artist=True, widths=0.6,
                    flierprops={"markersize": 2.5,
                                "markeredgecolor": TEXT_SECONDARY},
                )
                for box, e in zip(bp["boxes"], estimators):
                    box.set_facecolor(_colour(e))
                    box.set_alpha(0.75)
                    box.set_edgecolor(TEXT_PRIMARY)
                for med in bp["medians"]:
                    med.set_color(TEXT_PRIMARY)
                ax.set_xticks(range(1, len(estimators) + 1))
            else:
                part = block.set_index("estimator").reindex(estimators)
                centre = part[mean_col].to_numpy(dtype=float)
                low = part[f"mc_lower_{short}"].to_numpy(dtype=float)
                high = part[f"mc_upper_{short}"].to_numpy(dtype=float)
                for xi, e, m, lo, hi in zip(x, estimators, centre, low, high):
                    ax.errorbar(
                        xi, m, yerr=[[m - lo], [hi - m]], fmt="o",
                        markersize=7, color=_colour(e), ecolor=_colour(e),
                        elinewidth=2, capsize=4, zorder=3,
                    )
                ax.set_xticks(x)
                ax.set_xlim(-0.6, len(estimators) - 0.4)

            if zero:
                ax.axhline(0, color="#e34948", linestyle="--",
                           linewidth=1.6, zorder=1)
            ax.set_xticklabels([])
            ax.grid(axis="x", visible=False)
            if r == 0:
                ax.set_title(f"n = {n}")
            if c == 0:
                ax.set_ylabel(label)

    parts = [STRUCTURE_LABEL.get(structure, structure)]
    if replicates:
        parts.append(f"{replicates} replications per cell")
    subtitle = " | ".join(parts)
    if kind == "dots":
        subtitle += " | dot = mean, bar = 95% Monte Carlo interval"

    _legend(fig, estimators)
    _finish(fig, f"Scenario {_scenario_id(scenario)}", subtitle, path,
            xlabel="")
    return True


# ============================================================
# HEAT MAPS
# ============================================================

def _text_on(rgba) -> str:
    """White ink on dark cells, primary ink on light cells."""
    channels = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        for c in rgba[:3]
    ]
    luminance = (
        0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2]
    )
    return "#ffffff" if luminance < 0.25 else TEXT_PRIMARY


def _heatmap_figure(
    tables, estimators, columns, cmap, norm, fmt, cbar_label,
    title, subtitle, path,
) -> None:
    """tables: {n: DataFrame(rows = estimators, columns = scenarios)}."""
    sizes = list(tables)
    k = len(sizes)
    height = 4.8

    fig = plt.figure(figsize=(5.4 * k, height))
    gs = fig.add_gridspec(
        2, k, height_ratios=[1, 0.05], hspace=0.75, wspace=0.06,
        left=0.10 if k > 1 else 0.16, right=0.99,
        top=1 - 0.95 / height, bottom=0.13,
    )
    axes = [fig.add_subplot(gs[0, i]) for i in range(k)]

    n_rows, n_cols = len(estimators), len(columns)
    mesh = None

    for i, (ax, n) in enumerate(zip(axes, sizes)):
        values = tables[n].reindex(index=estimators, columns=columns)
        data = values.to_numpy(dtype=float)

        mesh = ax.pcolormesh(
            np.arange(n_cols + 1), np.arange(n_rows + 1), data,
            cmap=cmap, norm=norm,
            edgecolors=SURFACE, linewidth=2,   # 2px surface gap
        )
        ax.invert_yaxis()
        ax.set_title(f"n = {n}")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.set_xticks(np.arange(n_cols) + 0.5)
        ax.set_xticklabels([_scenario_label(c) for c in columns], fontsize=8)
        ax.set_yticks(np.arange(n_rows) + 0.5)
        ax.set_yticklabels(estimators if i == 0 else [])
        ax.tick_params(length=0)
        ax.set_xlabel("PS scenario")
        if i == 0:
            ax.set_ylabel("Estimator")

        for r in range(n_rows):
            for c in range(n_cols):
                value = data[r, c]
                if np.isfinite(value):
                    ax.text(
                        c + 0.5, r + 0.5, fmt.format(value),
                        ha="center", va="center", fontsize=8.5,
                        color=_text_on(cmap(norm(value))),
                    )

    # One shared colour bar under the middle panel(s).
    span = slice(k // 2, k // 2 + 1) if k >= 3 else slice(0, k)
    cax = fig.add_subplot(gs[1, span])
    colorbar = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    colorbar.outline.set_visible(False)
    colorbar.set_label(cbar_label, color=TEXT_SECONDARY)
    colorbar.ax.tick_params(length=0, colors=TEXT_SECONDARY)

    if THESIS_STYLE and ";" in title:
        title, note = title.split(";", 1)
        subtitle = f"{subtitle}  |  {note.strip()}"

    fig.text(0.01, 1 - 0.18 / height, title, ha="left", va="center",
             fontsize=13, fontweight="bold")
    fig.text(0.01, 1 - 0.50 / height, subtitle, ha="left", va="center",
             fontsize=9.5, color=TEXT_SECONDARY)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _tables_by_n(sub, value_column, estimators, scenarios, sizes):
    return {
        n: (
            sub[sub["n"] == n]
            .pivot(index="estimator", columns="misspecification",
                   values=value_column)
            .reindex(index=estimators, columns=scenarios)
        )
        for n in sizes
    }


def _symmetric_norm(tables) -> Normalize:
    limit = max(
        float(np.nanmax(np.abs(t.to_numpy(dtype=float))))
        for t in tables.values()
    )
    limit = limit if np.isfinite(limit) and limit > 0 else 1.0
    return Normalize(vmin=-limit, vmax=limit)


def _plot_heatmap_rmse(sub, estimators, scenarios, sizes, path, subtitle):
    tables = _tables_by_n(sub, "rmse", estimators, scenarios, sizes)
    top = max(float(np.nanmax(t.to_numpy(dtype=float)))
              for t in tables.values())

    _heatmap_figure(
        tables, estimators, scenarios, SEQ_CMAP,
        Normalize(vmin=0.0, vmax=top if top > 0 else 1.0), "{:.2f}",
        _lab("RMSE", "RMSE of estimated CATE (lower is better)"),
        "RMSE heat map: estimator by propensity-score model",
        subtitle, path,
    )


def _plot_heatmap_relative(sub, estimators, scenarios, sizes, path, subtitle):
    """RMSE divided by the SD of the true CATE (1 = no better than the mean)."""
    if "relative_rmse" not in sub.columns:
        return False

    tables = _tables_by_n(sub, "relative_rmse", estimators, scenarios, sizes)
    top = max(float(np.nanmax(t.to_numpy(dtype=float)))
              for t in tables.values())

    _heatmap_figure(
        tables, estimators, scenarios, SEQ_CMAP,
        Normalize(vmin=0.0, vmax=top if top > 0 else 1.0), "{:.2f}",
        _lab("Relative RMSE (RMSE / SD of true CATE)",
             "RMSE / SD of true CATE (lower is better; 1 = no better than the mean)"),
        "Relative RMSE heat map: estimator by propensity-score model",
        subtitle, path,
    )
    return True


def _plot_heatmap_change(sub, estimators, scenarios, sizes, path, subtitle):
    reference = next(
        (s for s in scenarios if _scenario_id(s) == CORRECT_SCENARIO_ID),
        None,
    )
    others = [s for s in scenarios if s != reference]

    if reference is None or not others:
        return False

    raw = _tables_by_n(sub, "rmse", estimators, scenarios, sizes)
    tables = {
        n: t[others].sub(t[reference], axis=0) for n, t in raw.items()
    }

    _heatmap_figure(
        tables, estimators, others, DIV_CMAP, _symmetric_norm(tables),
        "{:+.2f}",
        _lab(f"RMSE difference from {CORRECT_SCENARIO_ID}",
             f"RMSE minus RMSE under {CORRECT_SCENARIO_ID} "
             "(blue = better, red = worse)"),
        f"RMSE difference from {CORRECT_SCENARIO_ID} heat map",
        subtitle, path,
    )
    return True


def _plot_heatmap_bias(sub, estimators, scenarios, sizes, path, subtitle):
    if "mean_bias" not in sub.columns:
        return False

    tables = _tables_by_n(sub, "mean_bias", estimators, scenarios, sizes)

    _heatmap_figure(
        tables, estimators, scenarios, DIV_CMAP, _symmetric_norm(tables),
        "{:+.3f}",
        _lab("Mean bias",
             "Mean CATE bias (blue = under-estimates, red = over-estimates)"),
        "Bias heat map: estimator by propensity-score model",
        subtitle, path,
    )
    return True


def _plot_heatmap_abs_bias(sub, estimators, scenarios, sizes, path, subtitle):
    """Heat map of the mean absolute bias (lower is better)."""
    if "mean_abs_bias" not in sub.columns:
        return False

    tables = _tables_by_n(sub, "mean_abs_bias", estimators, scenarios, sizes)
    top = max(float(np.nanmax(t.to_numpy(dtype=float)))
              for t in tables.values())

    _heatmap_figure(
        tables, estimators, scenarios, SEQ_CMAP,
        Normalize(vmin=0.0, vmax=top if top > 0 else 1.0), "{:.3f}",
        _lab("Mean absolute bias", "Mean absolute bias (lower is better)"),
        "Absolute bias heat map: estimator by propensity-score model",
        subtitle, path,
    )
    return True


def _plot_heatmap_pehe(
    sub, estimators, scenarios, sizes, path, subtitle
):
    """Create a PEHE heat map for each available sample size."""

    if "mean_pehe" not in sub.columns:
        print("Skipping PEHE heat map: mean_pehe column not found.")
        return False

    tables = _tables_by_n(
        sub,
        "mean_pehe",
        estimators,
        scenarios,
        sizes,
    )

    finite_values = [
        t.to_numpy(dtype=float)
        for t in tables.values()
        if np.isfinite(t.to_numpy(dtype=float)).any()
    ]

    if not finite_values:
        print("Skipping PEHE heat map: no finite PEHE values.")
        return False

    maximum = max(float(np.nanmax(values)) for values in finite_values)
    maximum = maximum if maximum > 0 else 1.0

    _heatmap_figure(
        tables,
        estimators,
        scenarios,
        SEQ_CMAP,
        Normalize(vmin=0.0, vmax=maximum),
        "{:.3f}",
        _lab("Mean PEHE", "Mean PEHE (lower is better)"),
        "PEHE heat map: estimator by propensity-score model",
        subtitle,
        path,
    )

    return True



def _plot_heatmap_mse(sub, estimators, scenarios, sizes, path, subtitle):
    """Create a mean-MSE heat map for each available sample size."""

    if "mean_mse" not in sub.columns:
        print("Skipping MSE heat map: mean_mse column not found.")
        return False

    tables = _tables_by_n(sub, "mean_mse", estimators, scenarios, sizes)

    finite_values = [
        t.to_numpy(dtype=float)
        for t in tables.values()
        if np.isfinite(t.to_numpy(dtype=float)).any()
    ]

    if not finite_values:
        print("Skipping MSE heat map: no finite MSE values.")
        return False

    maximum = max(float(np.nanmax(values)) for values in finite_values)
    maximum = maximum if maximum > 0 else 1.0

    _heatmap_figure(
        tables, estimators, scenarios, SEQ_CMAP,
        Normalize(vmin=0.0, vmax=maximum), "{:.2f}",
        _lab("Mean squared error",
             "Mean squared error of estimated CATE (lower is better)"),
        "MSE heat map: estimator by propensity-score model",
        subtitle, path,
    )

    return True



# ============================================================
# BOXPLOTS (estimates vs truth) AND ERROR-BAR CHARTS
# ============================================================

def _load_replicates(summary_csv: Path, sub: pd.DataFrame,
                     structure=None, setting=None):
    """
    Replicate-level metrics saved by run_monte_carlo.py (raw/ folders).

    Looks under <results root>/*/raw/**/replicate_metrics.csv, keeps the
    rows that belong to the scenarios and sizes in `sub`. Returns None if
    nothing is found (e.g. results from an older run).
    """
    summary_csv = Path(summary_csv)
    roots = {summary_csv.parents[1], summary_csv.parents[2]}
    files = []
    for root in roots:
        files += list(root.glob("raw/**/replicate_metrics.csv"))
        files += list(root.glob("*/raw/**/replicate_metrics.csv"))

    frames = [pd.read_csv(p) for p in sorted(set(files))]
    if not frames:
        return None

    rep = pd.concat(frames, ignore_index=True)
    if "mean_cate_hat" not in rep.columns:
        return None

    keys = ["structure", "setting", "n", "misspecification", "estimator",
            "replicate"]
    rep = rep.drop_duplicates(subset=keys, keep="last")
    keep_rows = (
        rep["misspecification"].isin(sub["misspecification"].unique())
        & rep["n"].isin(sub["n"].unique())
    )
    # Only this covariate structure and outcome setting.
    if structure is not None:
        keep_rows &= rep["structure"] == structure
    if setting is not None:
        keep_rows &= rep["setting"] == setting
    return rep[keep_rows]


def _plot_boxplot_vs_truth(rep, n, estimators, scenarios, path, subtitle):
    """One box per estimator: average estimated CATE over replications.
    Red dashed line = true average CATE."""
    data = rep[rep["n"] == n]
    if data.empty:
        return False

    cols = min(3, len(scenarios))
    rows = int(np.ceil(len(scenarios) / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(4.8 * cols, 4.0 * rows), sharey=True,
        squeeze=False,
    )

    truth = float(data["mean_cate_true"].mean())

    for ax, scenario in zip(axes.ravel(), scenarios):
        block = data[data["misspecification"] == scenario]
        values = [
            block.loc[block["estimator"] == e, "mean_cate_hat"].to_numpy()
            for e in estimators
        ]
        bp = ax.boxplot(
            values, patch_artist=True, widths=0.6, showfliers=True,
            flierprops={"markersize": 3, "markeredgecolor": TEXT_SECONDARY},
        )
        for box, e in zip(bp["boxes"], estimators):
            box.set_facecolor(_colour(e))
            box.set_alpha(0.75)
            box.set_edgecolor(TEXT_PRIMARY)
        for med in bp["medians"]:
            med.set_color(TEXT_PRIMARY)
        ax.axhline(truth, color="#e34948", linestyle="--", linewidth=1.8,
                   zorder=1)
        ax.set_title(_scenario_label(scenario).replace("\n", "  "))
        ax.set_xticks(range(1, len(estimators) + 1))
        ax.set_xticklabels([])

    for ax in axes.ravel()[len(scenarios):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(_lab("Mean estimated CATE", "average estimated CATE"))

    _legend(fig, estimators)
    _finish(fig, f"Estimates against the truth (n = {n}); "
                 "dashed red line = true average CATE", subtitle, path, xlabel="Estimator")
    return True


def _plot_errorbars(sub, metric, lower, upper, label, n, estimators,
                    scenarios, path, subtitle):
    """Dot = mean of the metric; bar = 95% Monte Carlo interval."""
    data = sub[sub["n"] == n]
    needed = {metric, lower, upper}
    if data.empty or not needed <= set(data.columns):
        return False

    cols = min(3, len(scenarios))
    rows = int(np.ceil(len(scenarios) / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(4.8 * cols, 4.0 * rows), sharey=True,
        squeeze=False,
    )

    for ax, scenario in zip(axes.ravel(), scenarios):
        block = data[data["misspecification"] == scenario].set_index(
            "estimator").reindex(estimators)
        x = np.arange(len(estimators))
        centre = block[metric].to_numpy(dtype=float)
        err = np.vstack([
            centre - block[lower].to_numpy(dtype=float),
            block[upper].to_numpy(dtype=float) - centre,
        ])
        for xi, e, c, lo, hi in zip(x, estimators, centre, err[0], err[1]):
            ax.errorbar(xi, c, yerr=[[lo], [hi]], fmt="o", markersize=7,
                        color=_colour(e), ecolor=_colour(e),
                        elinewidth=2, capsize=5, zorder=3)
        ax.set_title(_scenario_label(scenario).replace("\n", "  "))
        ax.set_xticks(x)
        ax.set_xticklabels([])
        ax.grid(axis="x", visible=False)

    for ax in axes.ravel()[len(scenarios):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(label)

    _legend(fig, estimators)
    _finish(fig, f"{label} with 95% Monte Carlo interval (n = {n})",
            subtitle, path, xlabel="Estimator")
    return True


def _plot_boxplot_metric(rep, metric, label, n, estimators, scenarios, path,
                         subtitle, zero_line=False):
    """One box per estimator: the metric of each replication (e.g. PEHE)."""
    data = rep[rep["n"] == n]
    if data.empty or metric not in data.columns:
        return False

    cols = min(3, len(scenarios))
    rows = int(np.ceil(len(scenarios) / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(4.8 * cols, 4.0 * rows), sharey=True,
        squeeze=False,
    )

    for ax, scenario in zip(axes.ravel(), scenarios):
        block = data[data["misspecification"] == scenario]
        values = [
            block.loc[block["estimator"] == e, metric].to_numpy()
            for e in estimators
        ]
        bp = ax.boxplot(
            values, patch_artist=True, widths=0.6,
            flierprops={"markersize": 3, "markeredgecolor": TEXT_SECONDARY},
        )
        for box, e in zip(bp["boxes"], estimators):
            box.set_facecolor(_colour(e))
            box.set_alpha(0.75)
            box.set_edgecolor(TEXT_PRIMARY)
        for med in bp["medians"]:
            med.set_color(TEXT_PRIMARY)
        if zero_line:
            ax.axhline(0, color="#e34948", linestyle="--", linewidth=1.8,
                       zorder=1)
        ax.set_title(_scenario_label(scenario).replace("\n", "  "))
        ax.set_xticks(range(1, len(estimators) + 1))
        ax.set_xticklabels([])

    for ax in axes.ravel()[len(scenarios):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(label)

    _legend(fig, estimators)
    _finish(fig, f"{label} across replications (n = {n})", subtitle, path, xlabel="Estimator")
    return True


def _plot_win_rate(rep, n, estimators, scenarios, path, subtitle):
    """Share of replications in which each estimator has the lowest PEHE."""
    data = rep[rep["n"] == n]
    if data.empty or "pehe" not in data.columns:
        return False

    cols = min(3, len(scenarios))
    rows = int(np.ceil(len(scenarios) / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(4.8 * cols, 4.0 * rows), sharey=True,
        squeeze=False,
    )

    for ax, scenario in zip(axes.ravel(), scenarios):
        block = data[data["misspecification"] == scenario]
        wide = block.pivot(index="replicate", columns="estimator",
                           values="pehe").reindex(columns=estimators)
        wide = wide.dropna()
        winners = wide.idxmin(axis=1)
        share = (
            winners.value_counts(normalize=True)
            .reindex(estimators).fillna(0.0) * 100
        )
        bars = ax.bar(range(len(estimators)), share.to_numpy(),
                      color=[_colour(e) for e in estimators], width=0.65)
        for bar, value in zip(bars, share.to_numpy()):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1,
                    f"{value:.0f}%", ha="center", va="bottom", fontsize=8.5)
        ax.set_title(_scenario_label(scenario).replace("\n", "  "))
        ax.set_xticks(range(len(estimators)))
        ax.set_xticklabels([])
        ax.set_ylim(0, 105)
        ax.grid(axis="x", visible=False)

    for ax in axes.ravel()[len(scenarios):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(_lab("Replications with lowest PEHE (%)", "replications with lowest PEHE (%)"))

    _legend(fig, estimators)
    _finish(fig, f"Win rate: how often each estimator has the lowest PEHE "
                 f"(n = {n})", subtitle, path, xlabel="Estimator")
    return True


def _reference_and_others(scenarios):
    """The correct-model scenario (S01) and the misspecified ones."""
    reference = next(
        (s for s in scenarios if _scenario_id(s) == CORRECT_SCENARIO_ID), None
    )
    return reference, [s for s in scenarios if s != reference]


def _plot_ratio_vs_correct(sub, n, estimators, scenarios, path, subtitle):
    """RMSE under each misspecified scenario divided by RMSE under S01.
    Dashed line at 1 = same RMSE as under S01."""
    reference, others = _reference_and_others(scenarios)
    data = sub[sub["n"] == n]
    if reference is None or not others or data.empty:
        return False

    base = (data[data["misspecification"] == reference]
            .set_index("estimator")["rmse"].reindex(estimators))

    cols = min(3, len(others))
    rows = int(np.ceil(len(others) / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(4.8 * cols, 4.0 * rows), sharey=True,
        squeeze=False,
    )

    for ax, scenario in zip(axes.ravel(), others):
        block = (data[data["misspecification"] == scenario]
                 .set_index("estimator")["rmse"].reindex(estimators))
        ratio = (block / base).to_numpy(dtype=float)
        bars = ax.bar(range(len(estimators)), ratio,
                      color=[_colour(e) for e in estimators], width=0.65)
        for bar, value in zip(bars, ratio):
            if np.isfinite(value):
                ax.text(bar.get_x() + bar.get_width() / 2, value,
                        f"{value:.2f}", ha="center", va="bottom",
                        fontsize=8.5)
        ax.axhline(1.0, color="#e34948", linestyle="--", linewidth=1.8,
                   zorder=1)
        ax.set_title(_scenario_label(scenario).replace("\n", "  "))
        ax.set_xticks(range(len(estimators)))
        ax.set_xticklabels([])
        ax.grid(axis="x", visible=False)

    for ax in axes.ravel()[len(others):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(_lab(f"RMSE ratio to {CORRECT_SCENARIO_ID}", f"RMSE / RMSE under {CORRECT_SCENARIO_ID}"))

    _legend(fig, estimators)
    _finish(fig, f"RMSE relative to the correct model (n = {n}); "
                 "above the dashed line = worse than correct", subtitle, path, xlabel="Estimator")
    return True


def _plot_paired_difference(rep, metric, label, n, estimators, scenarios,
                            path, subtitle):
    """Per replication: metric under a misspecified scenario minus the same
    metric under S01 (same dataset). Zero line = same as under S01."""
    reference, others = _reference_and_others(scenarios)
    data = rep[rep["n"] == n] if rep is not None else None
    if reference is None or not others or data is None or data.empty:
        return False

    def wide(scenario):
        block = data[data["misspecification"] == scenario]
        return block.pivot(index="replicate", columns="estimator",
                           values=metric).reindex(columns=estimators)

    base = wide(reference)

    cols = min(3, len(others))
    rows = int(np.ceil(len(others) / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(4.8 * cols, 4.0 * rows), sharey=True,
        squeeze=False,
    )

    for ax, scenario in zip(axes.ravel(), others):
        diff = wide(scenario) - base
        values = [diff[e].dropna().to_numpy() for e in estimators]
        bp = ax.boxplot(
            values, patch_artist=True, widths=0.6,
            flierprops={"markersize": 3, "markeredgecolor": TEXT_SECONDARY},
        )
        for box, e in zip(bp["boxes"], estimators):
            box.set_facecolor(_colour(e))
            box.set_alpha(0.75)
            box.set_edgecolor(TEXT_PRIMARY)
        for med in bp["medians"]:
            med.set_color(TEXT_PRIMARY)
        ax.axhline(0, color="#e34948", linestyle="--", linewidth=1.8,
                   zorder=1)
        ax.set_title(_scenario_label(scenario).replace("\n", "  "))
        ax.set_xticks(range(1, len(estimators) + 1))
        ax.set_xticklabels([])

    for ax in axes.ravel()[len(others):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(_lab(f"{label} difference from {CORRECT_SCENARIO_ID}", f"{label} minus {label} under {CORRECT_SCENARIO_ID}"))

    _legend(fig, estimators)
    _finish(fig, f"Change in {label} per replication against the correct "
                 f"model (n = {n}); above zero = worse", subtitle, path, xlabel="Estimator")
    return True

# ============================================================
# COMPARISON TABLES
# ============================================================

TABLE_METRICS = {
    "rmse": "RMSE",
    "mean_bias": "Mean bias",
    "mean_abs_bias": "Mean absolute bias",
    "mean_mse": "Mean MSE",
    "mean_pehe": "Mean PEHE",
    "mean_coverage": "CI coverage",
    "mean_ci_width": "CI width",
}


def _comparison_table(sub, metric, estimators, scenarios, sizes):
    """Rows = (n, estimator); columns = scenarios."""
    blocks = []
    for n in sizes:
        wide = (
            sub[sub["n"] == n]
            .pivot(index="estimator", columns="misspecification",
                   values=metric)
            .reindex(index=estimators, columns=scenarios)
        )
        wide.insert(0, "n", n)
        wide.index.name = "estimator"
        blocks.append(wide.reset_index())
    return pd.concat(blocks, ignore_index=True)


def _best_estimator_table(sub, estimators, scenarios, sizes):
    rows = []
    for n in sizes:
        wide = _wide(sub, n, "rmse", scenarios, estimators)
        for scenario in scenarios:
            values = wide.loc[scenario].dropna()
            if values.empty:
                continue
            rows.append({
                "n": n,
                "misspecification": scenario,
                "best_estimator": values.idxmin(),
                "best_rmse": float(values.min()),
                "worst_estimator": values.idxmax(),
                "worst_rmse": float(values.max()),
            })
    return pd.DataFrame(rows)


def _plot_table_png(sub, metric, estimators, scenarios, sizes, path,
                    subtitle, digits=3):
    """RMSE (or other metric) comparison table as a picture; best per
    column is bold. One block per sample size, stacked."""
    table = _comparison_table(sub, metric, estimators, scenarios, sizes)
    row_h = 0.215
    n_rows = len(table) + len(sizes)
    height = 1.1 + row_h * (n_rows + 2)

    fig = plt.figure(figsize=(1.7 + 1.25 * len(scenarios), height))
    ax = fig.add_axes([0.01, 0.01, 0.98, 1 - 0.95 / height])
    ax.axis("off")

    # Two-line header (ID, then short name) so long names never collide.
    col_labels = ["n", "Estimator"] + [_scenario_label(s) for s in scenarios]
    cells, bold_rows = [], []
    for n in sizes:
        block = table[table["n"] == n]
        values = block[scenarios].to_numpy(dtype=float)
        if metric == "mean_bias":
            values = np.abs(values)
        with np.errstate(all="ignore"):
            best = {
                s: (int(np.nanargmin(values[:, j]))
                    if np.isfinite(values[:, j]).any() else -1)
                for j, s in enumerate(scenarios)
            }
        for i, (_, row) in enumerate(block.iterrows()):
            cells.append(
                [str(n) if i == 0 else "", row["estimator"]]
                + [f"{row[s]:.{digits}f}" if pd.notna(row[s]) else ""
                   for s in scenarios]
            )
            bold_rows.append({s: best[s] == i for s in scenarios})

    tbl = ax.table(cellText=cells, colLabels=col_labels, loc="upper left",
                   cellLoc="center", colLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.25)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor(SURFACE)
        if r == 0:
            cell.set_text_props(fontweight="bold", color=TEXT_PRIMARY)
            cell.set_facecolor("#f0efec")
            cell.set_height(cell.get_height() * 1.9)
        else:
            cell.set_text_props(color=TEXT_PRIMARY)
            if c >= 2 and bold_rows[r - 1][scenarios[c - 2]]:
                cell.set_text_props(fontweight="bold")
                cell.set_facecolor("#cde2fb")
            if c == 0:
                cell.set_text_props(fontweight="bold")

    fig.text(0.01, 1 - 0.18 / height,
             f"{TABLE_METRICS[metric]} comparison table", ha="left",
             va="center", fontsize=13, fontweight="bold")
    fig.text(0.01, 1 - 0.50 / height,
             subtitle + "  |  shaded = "
             + ("estimator closest to zero, per sample size and column"
                if metric == "mean_bias"
                else "best (lowest) estimator, per sample size and column"),
             ha="left", va="center", fontsize=9, color=TEXT_SECONDARY)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return True


def _write_tables(sub, estimators, scenarios, sizes, folder, subtitle):
    written = []
    sheets = {}

    for metric, label in TABLE_METRICS.items():
        if metric not in sub.columns or sub[metric].isna().all():
            continue
        table = _comparison_table(sub, metric, estimators, scenarios, sizes)
        path = folder / f"comparison_{metric}.csv"
        table.to_csv(path, index=False)
        written.append(path)
        sheets[label] = table

    best = _best_estimator_table(sub, estimators, scenarios, sizes)
    path = folder / "best_estimator.csv"
    best.to_csv(path, index=False)
    written.append(path)
    sheets["Best estimator"] = best

    path = folder / "comparison_tables.xlsx"
    try:
        with pd.ExcelWriter(path) as writer:
            for name, table in sheets.items():
                table.to_excel(writer, sheet_name=name[:31], index=False)
        written.append(path)
    except ImportError:
        print("Skipping comparison_tables.xlsx: openpyxl is not installed.")

    # One table image per metric: bias, absolute bias, RMSE, MSE and PEHE.
    # Every image holds all scenarios and all sample sizes in one table.
    for metric in ("mean_bias", "mean_abs_bias", "rmse", "mean_mse",
                   "mean_pehe"):
        if metric not in sub.columns or sub[metric].isna().all():
            continue
        stem = "comparison_rmse" if metric == "rmse" else (
            f"comparison_{metric}")
        path = folder / f"{stem}.png"
        if _plot_table_png(sub, metric, estimators, scenarios, sizes, path,
                           subtitle):
            written.append(path)

    path = folder / "all_metrics_long.csv"
    sub.sort_values(["n", "misspecification", "estimator"]).to_csv(
        path, index=False
    )
    written.append(path)

    return written


# ============================================================
# PUBLIC ENTRY POINT
# ============================================================

def _write_index(figures_dir: Path, written: list[Path]) -> Path:
    lines = ["# Figures and tables", ""]
    current = None
    for path in sorted(written):
        rel = path.relative_to(figures_dir)
        group = str(rel.parent)
        if group != current:
            lines += ["", f"## {group}", ""]
            current = group
        lines.append(f"- {rel.name}")
    index = figures_dir / "INDEX.md"
    index.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return index


def make_all_plots(
    summary_csv: Path | str = DEFAULT_SUMMARY,
    figures_dir: Path | str = DEFAULT_FIGURES,
) -> list[Path]:
    """Create every figure and table; return the files written."""
    _apply_style()

    df = _load(Path(summary_csv))
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []

    for (structure, setting), sub in df.groupby(
        ["structure", "setting"], sort=True
    ):
        estimators = _estimators_present(sub)
        scenarios = _scenarios_present(sub)
        sizes = sorted(int(n) for n in sub["n"].unique())

        replicates = (
            int(sub["n_replicates"].iloc[0])
            if "n_replicates" in sub.columns else None
        )
        # The setting is named only when the results hold more than one,
        # so a single-setting thesis run shows no "setting S2" label.
        parts = [STRUCTURE_LABEL.get(structure, structure)]
        if df["setting"].nunique() > 1:
            parts.append(f"outcome setting {setting}")
        if replicates:
            parts.append(f"{replicates} replications per cell")
        subtitle = ", ".join(parts)

        root = figures_dir / f"{structure}_{setting}"
        bars = root / "1_bar_charts"
        lines = root / "2_line_charts"
        heat = root / "3_heatmaps"
        tables = root / "4_tables"
        for folder in (bars, lines, heat, tables):
            folder.mkdir(parents=True, exist_ok=True)

        def keep(path, ok):
            if ok is not False:
                written.append(path)

        # ---- bar charts ----
        path = bars / "rmse_by_scenario.png"
        keep(path, _plot_bars(
            sub, "rmse", estimators, scenarios, sizes, path, subtitle,
            "CATE error under each propensity-score model"))

        path = bars / "rmse_change_vs_S01.png"
        keep(path, _plot_rmse_change(
            sub, estimators, scenarios, sizes, path, subtitle))

        path = bars / "abs_bias_by_scenario.png"
        keep(path, _plot_bars(
            sub, "mean_abs_bias", estimators, scenarios, sizes, path, subtitle,
            "Absolute CATE bias under each propensity-score model"))

        path = bars / "bias_by_scenario.png"
        keep(path, _plot_bars(
            sub, "mean_bias", estimators, scenarios, sizes, path, subtitle,
            "CATE bias under each propensity-score model", zero_line=True))

        # ---- line charts ----
        path = lines / "rmse_vs_n.png"
        keep(path, _plot_metric_vs_n(
            sub, "rmse", estimators, scenarios, sizes, path, subtitle,
            "CATE error as the sample grows"))

        path = lines / "abs_bias_vs_n.png"
        keep(path, _plot_metric_vs_n(
            sub, "mean_abs_bias", estimators, scenarios, sizes, path, subtitle,
            "Absolute CATE bias as the sample grows"))

        path = lines / "bias_vs_n.png"
        keep(path, _plot_metric_vs_n(
            sub, "mean_bias", estimators, scenarios, sizes, path, subtitle,
            "CATE bias as the sample grows", zero_line=True))

        path = lines / "pehe_vs_n.png"
        keep(path, _plot_metric_vs_n(
            sub, "mean_pehe", estimators, scenarios, sizes, path, subtitle,
            "PEHE as the sample grows"))

        path = lines / "mse_vs_n.png"
        keep(path, _plot_metric_vs_n(
            sub, "mean_mse", estimators, scenarios, sizes, path, subtitle,
            "CATE mean squared error (MSE) as the sample grows"))

        # ---- one row of five line charts for each scenario ----
        row_folder = lines / "by_scenario"
        row_folder.mkdir(parents=True, exist_ok=True)
        for scenario in scenarios:
            path = row_folder / f"{_scenario_id(scenario)}_metrics_row.png"
            keep(path, _plot_scenario_row(
                sub, scenario, structure, estimators, sizes, path))

        # ---- single charts: one metric, one scenario, one image ----
        single_folder = lines / "single_charts"
        single_folder.mkdir(parents=True, exist_ok=True)
        for scenario in scenarios:
            for column, label, zero_line in SCENARIO_ROW_PANELS:
                stem = SINGLE_CHART_STEMS[column]
                path = single_folder / f"{_scenario_id(scenario)}_{stem}.png"
                keep(path, _plot_single_chart(
                    sub, scenario, structure, column, label, zero_line,
                    estimators, sizes, path))

        # ---- line charts for chosen estimator groups ----
        for group_name, group in ESTIMATOR_GROUPS.items():
            members = [e for e in group["members"] if e in estimators]
            if len(members) < 2:
                continue  # nothing to compare

            group_folder = root / "5_estimator_comparisons" / group_name
            group_folder.mkdir(parents=True, exist_ok=True)

            for metric, file_name, heading, zero in GROUP_LINE_METRICS:
                path = group_folder / file_name
                keep(path, _plot_metric_vs_n(
                    sub, metric, members, scenarios, sizes, path,
                    subtitle + "  |  " + group["title"],
                    heading, zero_line=zero))

        # ---- confidence-interval coverage and width ----
        # Only estimators with a confidence-interval method have values.
        if "mean_coverage" in sub.columns:
            with_ci = [
                e for e in estimators
                if sub.loc[sub["estimator"] == e, "mean_coverage"]
                .notna().any()
            ]
            if with_ci:
                ci_folder = root / "6_coverage"
                ci_folder.mkdir(parents=True, exist_ok=True)

                path = ci_folder / "coverage_vs_n.png"
                keep(path, _plot_metric_vs_n(
                    sub, "mean_coverage", with_ci, scenarios, sizes, path,
                    subtitle, "CI coverage probability as the sample grows",
                    reference=0.95))

                path = ci_folder / "ci_width_vs_n.png"
                keep(path, _plot_metric_vs_n(
                    sub, "mean_ci_width", with_ci, scenarios, sizes, path,
                    subtitle, "Mean CI width as the sample grows"))

        # ---- boxplots (estimates vs truth) and error-bar charts ----
        box_folder = root / "7_boxplots_and_error_bars"
        box_folder.mkdir(parents=True, exist_ok=True)

        replicates_df = _load_replicates(
            summary_csv, sub, structure, setting)

        for n_size in sizes:
            if replicates_df is not None:
                path = box_folder / f"boxplot_estimates_vs_truth_n{n_size}.png"
                keep(path, _plot_boxplot_vs_truth(
                    replicates_df, n_size, estimators, scenarios, path,
                    subtitle))

            if replicates_df is not None:
                path = box_folder / f"boxplot_pehe_n{n_size}.png"
                keep(path, _plot_boxplot_metric(
                    replicates_df, "pehe", "PEHE", n_size, estimators,
                    scenarios, path, subtitle))

                path = box_folder / f"boxplot_abs_bias_n{n_size}.png"
                keep(path, _plot_boxplot_metric(
                    replicates_df, "abs_bias", "Absolute bias", n_size,
                    estimators, scenarios, path, subtitle))

                path = box_folder / f"boxplot_bias_n{n_size}.png"
                keep(path, _plot_boxplot_metric(
                    replicates_df, "bias", "Bias", n_size, estimators,
                    scenarios, path, subtitle, zero_line=True))

                path = box_folder / f"win_rate_pehe_n{n_size}.png"
                keep(path, _plot_win_rate(
                    replicates_df, n_size, estimators, scenarios, path,
                    subtitle))

            for metric, lo, hi, label, stem in (
                ("rmse", "mc_lower_rmse", "mc_upper_rmse", "RMSE", "rmse"),
                ("mean_pehe", "mc_lower_pehe", "mc_upper_pehe", "PEHE", "pehe"),
                ("mean_abs_bias", "mc_lower_abs_bias", "mc_upper_abs_bias",
                 "Absolute bias", "abs_bias"),
            ):
                path = box_folder / f"errorbars_{stem}_n{n_size}.png"
                keep(path, _plot_errorbars(
                    sub, metric, lo, hi, label, n_size, estimators,
                    scenarios, path, subtitle))

        # ---- one image per scenario: metrics (rows) x sample sizes ----
        grid_folder = root / "9_scenario_grids"
        grid_folder.mkdir(parents=True, exist_ok=True)
        for scenario in scenarios:
            sid = _scenario_id(scenario)

            path = grid_folder / f"{sid}_boxplots.png"
            keep(path, _plot_scenario_grid(
                "boxes", sub, replicates_df, scenario, structure,
                estimators, sizes, path, replicates))

            path = grid_folder / f"{sid}_means_with_interval.png"
            keep(path, _plot_scenario_grid(
                "dots", sub, replicates_df, scenario, structure,
                estimators, sizes, path, replicates))

        # ---- comparison with the correct model (S01) ----
        ref_scenario, other_scenarios = _reference_and_others(scenarios)
        if ref_scenario is not None and other_scenarios:
            vs_folder = root / "8_vs_correct_model"
            vs_folder.mkdir(parents=True, exist_ok=True)

            for n_size in sizes:
                path = vs_folder / f"rmse_ratio_vs_S01_n{n_size}.png"
                keep(path, _plot_ratio_vs_correct(
                    sub, n_size, estimators, scenarios, path, subtitle))

                path = vs_folder / f"pehe_difference_vs_S01_n{n_size}.png"
                keep(path, _plot_paired_difference(
                    replicates_df, "pehe", "PEHE", n_size, estimators,
                    scenarios, path, subtitle))

                path = vs_folder / f"bias_difference_vs_S01_n{n_size}.png"
                keep(path, _plot_paired_difference(
                    replicates_df, "bias", "bias", n_size, estimators,
                    scenarios, path, subtitle))

        # ---- heat maps ----
        path = heat / "rmse.png"
        _plot_heatmap_rmse(sub, estimators, scenarios, sizes, path, subtitle)
        written.append(path)

        path = heat / "rmse_change_vs_S01.png"
        keep(path, _plot_heatmap_change(
            sub, estimators, scenarios, sizes, path, subtitle))

        path = heat / "relative_rmse.png"
        keep(path, _plot_heatmap_relative(
            sub, estimators, scenarios, sizes, path, subtitle))

        path = heat / "bias.png"
        keep(path, _plot_heatmap_bias(
            sub, estimators, scenarios, sizes, path, subtitle))

        path = heat / "abs_bias.png"
        keep(path, _plot_heatmap_abs_bias(
            sub, estimators, scenarios, sizes, path, subtitle))

        path = heat / "pehe.png"
        keep(path, _plot_heatmap_pehe(
            sub, estimators, scenarios, sizes, path, subtitle))

        path = heat / "mse.png"
        keep(path, _plot_heatmap_mse(
            sub, estimators, scenarios, sizes, path, subtitle))

        # ---- comparison tables ----
        written += _write_tables(
            sub, estimators, scenarios, sizes, tables, subtitle)

    written.append(_write_index(figures_dir, written))
    return written


if __name__ == "__main__":
    summary = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SUMMARY
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_FIGURES

    files = make_all_plots(summary, out)
    print(f"Wrote {len(files)} files to {out}")
    for file in files:
        print("  ", file.relative_to(out))