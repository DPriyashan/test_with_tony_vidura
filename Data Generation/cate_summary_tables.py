"""
cate_summary_tables.py

For each CATE setting (S1, S2, S3, S4) make:
  1. ONE figure: box plots of the true CATE, rows = N (500, 2500, 5000),
     columns = covariate structure (independent, correlated).
  2. ONE figure: histograms of the true CATE, same 3 x 2 layout.
  3. ONE table: Min, Max, Mean, Median, Variance, Std dev of the true CATE,
     rows = N, columns = structure x statistic. It is saved three ways:
     as a CSV, as a sheet in one Excel workbook, and as an image (PNG).

Output folder: CATE_summary/
    boxplots_<setting>.png     the 3 x 2 grid of box plots
    histograms_<setting>.png   the 3 x 2 grid of histograms
    summary_<setting>.csv      the numerical table (two header rows)
    summary_table_<setting>.png  the numerical table as an image
    CATE_summary.xlsx          the numerical tables, one sheet per setting
    summary_all_settings.csv   all four settings in one flat table

The tables are also printed to the screen.

Covariates are generated exactly as in visualize_cate.py (seed = RANDOM_SEED
for each n, the same X for every setting), so the numbers match
cate_summary_statistics.csv. Variance and Std dev use n - 1.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")           # save images without opening a window
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from generate_cate import RANDOM_SEED, SETTINGS, true_cate
from covariates import (
    generate_independent_covariates,
    generate_correlated_covariates,
)

# ============================================================
# 1. SETTINGS
# ============================================================

OUTPUT_DIR = BASE_DIR / "CATE_summary"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_SIZES = [500, 2500, 5000]
STRUCTURES = ["independent", "correlated"]
N_COVARIATES = 12

# Statistic name -> function (same order as the table).
STATS = {
    "Min":      lambda t: t.min(),
    "Max":      lambda t: t.max(),
    "Mean":     lambda t: t.mean(),
    "Median":   lambda t: float(np.median(t)),
    "Variance": lambda t: t.var(ddof=1),
    "Std dev":  lambda t: t.std(ddof=1),
}


# ============================================================
# 2. TRUE CATE FOR EVERY (setting, structure, n)
# ============================================================

def compute_all_tau():
    """Return {(setting, structure, n): array of true CATE values}."""
    tau = {}
    for n in SAMPLE_SIZES:
        X_ind = generate_independent_covariates(n, N_COVARIATES, seed=RANDOM_SEED)
        X_cor = generate_correlated_covariates(n, N_COVARIATES, seed=RANDOM_SEED)[0]
        for setting in SETTINGS:
            tau[(setting, "independent", n)] = true_cate(X_ind, setting)
            tau[(setting, "correlated", n)] = true_cate(X_cor, setting)
    return tau


# ============================================================
# 3. BOX PLOT GRID (3 rows x 2 columns)
# ============================================================

def horizontal_boxplot(ax, values):
    """Horizontal box plot; works in old and new matplotlib."""
    kwargs = dict(
        widths=0.55, showmeans=True,
        flierprops=dict(marker="o", markersize=2, alpha=0.35,
                        markerfacecolor="grey", markeredgecolor="none"),
        boxprops=dict(color="#1f4e79", linewidth=1.3),
        medianprops=dict(color="#c0392b", linewidth=1.6),
        whiskerprops=dict(color="#1f4e79"),
        capprops=dict(color="#1f4e79"),
        meanprops=dict(marker="D", markerfacecolor="white",
                       markeredgecolor="black", markersize=5),
    )
    try:
        ax.boxplot(values, orientation="horizontal", **kwargs)   # new matplotlib
    except TypeError:
        ax.boxplot(values, vert=False, **kwargs)                 # old matplotlib


def plot_boxplot_grid(tau, setting, out_path):
    """Rows = N, columns = structure; ONE shared x-axis for all six plots."""
    all_values = np.concatenate(
        [tau[(setting, s, n)] for s in STRUCTURES for n in SAMPLE_SIZES]
    )
    pad = 0.04 * (all_values.max() - all_values.min())
    xlim = (all_values.min() - pad, all_values.max() + pad)

    fig, axes = plt.subplots(
        len(SAMPLE_SIZES), len(STRUCTURES),
        figsize=(12, 6.2), sharex=True, squeeze=False,
    )

    for r, n in enumerate(SAMPLE_SIZES):
        for c, structure in enumerate(STRUCTURES):
            ax = axes[r, c]
            horizontal_boxplot(ax, tau[(setting, structure, n)])
            ax.axvline(0, color="grey", linewidth=0.7, linestyle=":")
            ax.set_xlim(*xlim)
            ax.set_yticks([])
            ax.grid(axis="x", alpha=0.25)
            if r == 0:
                ax.set_title(structure.capitalize(), fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"N={n}", rotation=0, labelpad=30,
                              fontweight="bold", va="center")
            if r == len(SAMPLE_SIZES) - 1:
                ax.set_xlabel("True CATE, tau(X)")

    fig.suptitle(f"True CATE box plots | {setting}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 3b. HISTOGRAM GRID (3 rows x 2 columns)
# ============================================================

def plot_histogram_grid(tau, setting, out_path):
    """Rows = N, columns = structure; shared x-axis, dashed line = mean."""
    all_values = np.concatenate(
        [tau[(setting, s, n)] for s in STRUCTURES for n in SAMPLE_SIZES]
    )
    pad = 0.02 * (all_values.max() - all_values.min())
    xlim = (all_values.min() - pad, all_values.max() + pad)

    # Same bin edges in every panel, so shapes can be compared directly.
    bins = np.linspace(xlim[0], xlim[1], 41)

    fig, axes = plt.subplots(
        len(SAMPLE_SIZES), len(STRUCTURES),
        figsize=(12, 8), sharex=True, squeeze=False,
    )

    for r, n in enumerate(SAMPLE_SIZES):
        for c, structure in enumerate(STRUCTURES):
            ax = axes[r, c]
            t = tau[(setting, structure, n)]
            # Show proportions (not counts), so different N are comparable.
            ax.hist(t, bins=bins, weights=np.full(len(t), 1.0 / len(t)),
                    color="#2f6fb0", edgecolor="black", alpha=0.75)
            ax.axvline(t.mean(), color="#c0392b", linestyle="--", linewidth=1.8,
                       label=f"Mean = {t.mean():.2f}")
            ax.set_xlim(*xlim)
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=8, loc="upper right")
            if r == 0:
                ax.set_title(structure.capitalize(), fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"N={n}\nProportion", fontweight="bold")
            if r == len(SAMPLE_SIZES) - 1:
                ax.set_xlabel("True CATE, tau(X)")

    fig.suptitle(f"True CATE histograms | {setting}", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 4. NUMERICAL SUMMARY TABLE
# ============================================================

def summary_table(tau, setting):
    """Rows = N, columns = (structure, statistic)."""
    columns = pd.MultiIndex.from_product([
        [s.capitalize() for s in STRUCTURES], list(STATS)
    ])
    rows = []
    for n in SAMPLE_SIZES:
        row = []
        for structure in STRUCTURES:
            t = np.asarray(tau[(setting, structure, n)], dtype=float)
            row += [func(t) for func in STATS.values()]
        rows.append(row)
    return pd.DataFrame(rows, index=[f"N={n}" for n in SAMPLE_SIZES],
                        columns=columns)


# ============================================================
# 4b. TABLE AS AN IMAGE (PNG)
# ============================================================

HEADER_FILL = "#D9E2F3"
SUBHEADER_FILL = "#EEF2F9"


def plot_table_image(table, setting, out_path):
    """Draw the numerical table as a picture, in the same layout as the grids."""
    n_stats = len(STATS)
    n_struct = len(STRUCTURES)
    n_cols = 1 + n_struct * n_stats          # label column + 12 statistic columns
    n_rows = 2 + len(SAMPLE_SIZES)           # 2 header rows + one row per N

    label_w, cell_w, row_h = 1.0, 1.0, 0.45

    fig, ax = plt.subplots(
        figsize=(label_w + cell_w * (n_cols - 1) + 0.4, row_h * n_rows + 0.9)
    )
    ax.set_xlim(0, label_w + cell_w * (n_cols - 1))
    ax.set_ylim(0, row_h * n_rows)
    ax.invert_yaxis()
    ax.axis("off")

    def box(col, row, text, fill=None, bold=False, span=1):
        x = 0 if col == 0 else label_w + cell_w * (col - 1)
        w = label_w if col == 0 else cell_w * span
        ax.add_patch(Rectangle((x, row * row_h), w, row_h, facecolor=fill or "white",
                               edgecolor="#777777", linewidth=0.8))
        ax.text(x + w / 2, row * row_h + row_h / 2, text, ha="center", va="center",
                fontsize=9, fontweight="bold" if bold else "normal")

    # Header row 1: structure names, each spanning its six statistic columns.
    box(0, 0, "", HEADER_FILL)
    for k, structure in enumerate(STRUCTURES):
        box(1 + k * n_stats, 0, structure.capitalize(), HEADER_FILL, bold=True, span=n_stats)

    # Header row 2: statistic names.
    box(0, 1, "", HEADER_FILL)
    for k in range(n_struct):
        for j, name in enumerate(STATS):
            box(1 + k * n_stats + j, 1, name, SUBHEADER_FILL, bold=True)

    # Body: one row per sample size.
    for i, n in enumerate(SAMPLE_SIZES):
        box(0, 2 + i, f"N={n}", HEADER_FILL, bold=True)
        for c, value in enumerate(table.iloc[i].to_numpy()):
            box(1 + c, 2 + i, f"{value:.3f}")

    ax.set_title(f"{setting}: numerical summary of the true CATE", fontsize=12,
                 fontweight="bold", loc="left", pad=8)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 4c. TABLES IN ONE EXCEL WORKBOOK
# ============================================================

def add_excel_sheet(workbook, table, setting):
    """One sheet per setting, same layout as the image table."""
    ws = workbook.create_sheet(title=setting)
    n_stats = len(STATS)

    thin = Side(style="thin", color="999999")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    head_fill = PatternFill("solid", fgColor="D9E2F3")
    sub_fill = PatternFill("solid", fgColor="EEF2F9")
    center = Alignment(horizontal="center", vertical="center")

    def put(row, col, value, fill=None, bold=False, number_format=None):
        cell = ws.cell(row=row, column=col, value=value)
        cell.border = border
        cell.alignment = center
        cell.font = Font(bold=bold)
        if fill:
            cell.fill = fill
        if number_format:
            cell.number_format = number_format
        return cell

    ws.cell(row=1, column=1, value=f"{setting}: numerical summary of the true CATE"
            ).font = Font(bold=True, size=12)

    # Header row 1 (row 3 in the sheet): structure names, merged across columns.
    put(3, 1, "", head_fill)
    for k, structure in enumerate(STRUCTURES):
        first = 2 + k * n_stats
        for c in range(first, first + n_stats):
            put(3, c, None, head_fill)
        ws.cell(row=3, column=first, value=structure.capitalize())
        ws.cell(row=3, column=first).font = Font(bold=True)
        ws.merge_cells(start_row=3, start_column=first,
                       end_row=3, end_column=first + n_stats - 1)

    # Header row 2 (row 4): statistic names.
    put(4, 1, "", head_fill)
    for k in range(len(STRUCTURES)):
        for j, name in enumerate(STATS):
            put(4, 2 + k * n_stats + j, name, sub_fill, bold=True)

    # Body: numbers are stored as numbers (not text), shown with 3 decimals.
    for i, n in enumerate(SAMPLE_SIZES):
        put(5 + i, 1, f"N={n}", head_fill, bold=True)
        for c, value in enumerate(table.iloc[i].to_numpy()):
            put(5 + i, 2 + c, float(value), number_format="0.000")

    ws.column_dimensions["A"].width = 10
    for c in range(2, 2 + len(STRUCTURES) * n_stats):
        ws.column_dimensions[get_column_letter(c)].width = 11


# ============================================================
# 5. MAIN
# ============================================================

def main():
    tau = compute_all_tau()
    flat_rows = []

    workbook = Workbook()
    workbook.remove(workbook.active)       # drop the empty default sheet

    for setting in SETTINGS:
        # Chart
        plot_boxplot_grid(tau, setting, OUTPUT_DIR / f"boxplots_{setting}.png")

        plot_histogram_grid(tau, setting, OUTPUT_DIR / f"histograms_{setting}.png")

        # Table
        table = summary_table(tau, setting)
        table.round(3).to_csv(OUTPUT_DIR / f"summary_{setting}.csv")
        plot_table_image(table, setting, OUTPUT_DIR / f"summary_table_{setting}.png")
        add_excel_sheet(workbook, table, setting)

        print(f"\n{'=' * 70}\n{setting}: numerical summary of the true CATE\n{'=' * 70}")
        print(table.round(3).to_string())

        # Flat version (one row per setting / structure / N) for all settings.
        for n in SAMPLE_SIZES:
            for structure in STRUCTURES:
                t = np.asarray(tau[(setting, structure, n)], dtype=float)
                flat_rows.append({"setting": setting, "structure": structure,
                                  "n": n, **{k: f(t) for k, f in STATS.items()}})

    workbook.save(OUTPUT_DIR / "CATE_summary.xlsx")

    pd.DataFrame(flat_rows).round(4).to_csv(
        OUTPUT_DIR / "summary_all_settings.csv", index=False)

    print(f"\nSaved charts and tables in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
