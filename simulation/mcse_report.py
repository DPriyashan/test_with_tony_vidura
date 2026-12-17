"""
simulation/mcse_report.py

Monte Carlo standard error (MCSE) report, used to justify the number of
Monte Carlo replications.

For each performance measure (RMSE, MSE, PEHE, bias) and every design cell
(structure x outcome setting x sample size x PS scenario x estimator) it
reports the four values recommended by Morris, White and Crowther (2019):

    1. mean performance measure over the R replications
    2. standard deviation of the replicate-level values
    3. Monte Carlo standard error  (SD / sqrt(R); delta method for RMSE)
    4. 95% Monte Carlo interval    (mean -/+ 1.96 * MCSE)

It also reports how many replications would be needed for a chosen MCSE
target, so the number of replications used can be justified.

Input  : all_metrics_long.csv written by run_monte_carlo.py / main.py
         (it must contain the sd_*, mcse_* and mc_lower_* / mc_upper_*
         columns added by metrics.py).
Output : <output_dir>/
             mcse_rmse.csv  mcse_mse.csv  mcse_pehe.csv  mcse_bias.csv
             mcse_summary.csv      worst-case MCSE and replications needed
             mcse_report.txt       short text for the thesis

Run:
    python -m simulation.mcse_report [metrics.csv] [output_dir] [target_mcse]

target_mcse is the largest acceptable Monte Carlo standard error for RMSE
(default 0.05).

WHERE TO SAVE IT
----------------
    project_root/simulation/mcse_report.py

PURPOSE
-------
Shows whether the number of replications is large enough. It reports, for each
design cell, the Monte Carlo standard error of RMSE, MSE, PEHE and bias, and
how many replications would be needed for a chosen target. Used to justify
the number of replications in the thesis.

HOW IT CONNECTS TO THE OTHER SCRIPTS
------------------------------------
  Reads      all_metrics_long.csv (with the sd_*, mcse_*, mc_lower_*, mc_upper_*
             columns that metrics.aggregate_replicate_metrics writes).
  Called by  compare_scenarios.py (step 5) and can be run alone:
             python -m simulation.mcse_report [metrics.csv] [output_dir] [target]
  Writes     mcse_*.csv, mcse_summary.csv and mcse_report.txt.

WHAT THIS CODE DOES NOT DO
--------------------------
  * It does not recompute any metric; it only reads and tabulates.
  * It stops with an error if an old metrics file lacks the MCSE columns.

FUNCTION MAP
------------
  load_metrics            read and check the file
  measure_table           mean, SD, MCSE and 95% interval for one measure
  replications_for_target replications needed for the target RMSE precision
  build_report            writes all tables and the text report
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SUMMARY = (
    PROJECT_ROOT / "results" / "main_experiments" / "combined"
    / "metrics" / "all_metrics_long.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "results" / "main_experiments" / "mcse"
)

DEFAULT_TARGET_MCSE = 0.05

CELL_COLUMNS = [
    "structure", "setting", "n", "misspecification", "estimator",
]

# Output name -> column holding the mean of that measure.
MEASURES = {
    "rmse": "rmse",
    "mse": "mean_mse",
    "pehe": "mean_pehe",
    "bias": "mean_bias",
    "abs_bias": "mean_abs_bias",
}


def load_metrics(path: Path) -> pd.DataFrame:
    """Read the aggregated metrics and check the MCSE columns exist."""

    # Step 1: the file must exist.
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Metrics file not found: {path}\n"
            "Run the Monte Carlo simulation first."
        )

    df = pd.read_csv(path)

    # Step 2: the columns written by metrics.py must be present.
    needed = set(CELL_COLUMNS) | {"n_replicates"}
    for name, mean_col in MEASURES.items():
        needed |= {
            mean_col, f"sd_{name}", f"mcse_{name}",
            f"mc_lower_{name}", f"mc_upper_{name}",
        }

    missing = sorted(needed - set(df.columns))
    if missing:
        raise ValueError(
            "The metrics file has no Monte Carlo uncertainty columns: "
            f"{missing}\nRe-run the simulation with the updated metrics.py."
        )

    # Step 3: if a cell was run twice, keep the latest.
    return df.drop_duplicates(subset=CELL_COLUMNS, keep="last").reset_index(
        drop=True
    )


def measure_table(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """The four recommended values for one measure, one row per cell."""

    # Step 4: mean, SD, MCSE and 95% Monte Carlo interval.
    table = df[CELL_COLUMNS + ["n_replicates"]].copy()
    table["mean"] = df[MEASURES[name]]
    table["sd"] = df[f"sd_{name}"]
    table["mcse"] = df[f"mcse_{name}"]
    table["mc_lower_95"] = df[f"mc_lower_{name}"]
    table["mc_upper_95"] = df[f"mc_upper_{name}"]

    return table.sort_values(
        ["structure", "setting", "n", "misspecification", "estimator"]
    ).reset_index(drop=True)


def replications_for_target(df: pd.DataFrame, target: float) -> pd.DataFrame:
    """
    Replications needed so that the MCSE of RMSE is at most `target`.

    From MCSE(RMSE) = SD(MSE) / (2 * RMSE * sqrt(R)):
        R = (SD(MSE) / (2 * RMSE * target)) ** 2
    """

    # Step 5: worst-case (largest) requirement over every design cell.
    out = df[CELL_COLUMNS + ["n_replicates"]].copy()
    out["rmse"] = df["rmse"]
    out["mcse_rmse"] = df["mcse_rmse"]
    out["replications_needed"] = np.ceil(
        (df["sd_mse"] / (2.0 * df["rmse"] * target)) ** 2
    )

    return out


def build_report(summary_csv, output_dir, target_mcse) -> list[Path]:
    """Write every table and the short text report."""

    summary_csv = Path(summary_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_metrics(summary_csv)
    written = []

    # Step 6: one CSV per measure with the four recommended values.
    for name in MEASURES:
        path = output_dir / f"mcse_{name}.csv"
        measure_table(df, name).to_csv(path, index=False)
        written.append(path)

    # Step 7: summary of the worst cases.
    needed = replications_for_target(df, target_mcse)
    used = int(df["n_replicates"].min())

    summary_rows = []
    for name in MEASURES:
        mcse = df[f"mcse_{name}"]
        worst = df.loc[mcse.idxmax()]
        summary_rows.append({
            "measure": name,
            "replications_used": used,
            "largest_mcse": float(mcse.max()),
            "median_mcse": float(mcse.median()),
            "cell_with_largest_mcse": (
                f"{worst['structure']} | n={int(worst['n'])} | "
                f"{worst['misspecification']} | {worst['estimator']}"
            ),
        })

    summary = pd.DataFrame(summary_rows)
    summary["target_mcse_for_rmse"] = target_mcse
    summary["replications_needed_for_target_rmse"] = int(
        needed["replications_needed"].max()
    )

    path = output_dir / "mcse_summary.csv"
    summary.to_csv(path, index=False)
    written.append(path)

    # Step 8: a short text the thesis can quote.
    rmse_row = summary.loc[summary["measure"] == "rmse"].iloc[0]
    needed_max = int(needed["replications_needed"].max())
    verdict = (
        "The number of replications used meets this target."
        if used >= needed_max
        else "More replications are needed to reach this target."
    )

    text = [
        "MONTE CARLO STANDARD ERROR (MCSE) REPORT",
        "",
        f"Replications used per design cell : {used}",
        f"Design cells                      : {len(df)}",
        "",
        "Largest MCSE over all cells",
        f"  RMSE : {rmse_row['largest_mcse']:.4f}  "
        f"({rmse_row['cell_with_largest_mcse']})",
        f"  MSE  : {summary.loc[summary['measure'] == 'mse', 'largest_mcse'].iloc[0]:.4f}",
        f"  PEHE : {summary.loc[summary['measure'] == 'pehe', 'largest_mcse'].iloc[0]:.4f}",
        f"  Bias : {summary.loc[summary['measure'] == 'bias', 'largest_mcse'].iloc[0]:.4f}",
        "",
        f"Target MCSE for RMSE              : {target_mcse}",
        f"Replications needed for target    : {needed_max} (worst cell)",
        verdict,
        "",
        "Definitions (Morris, White and Crowther, 2019):",
        "  MCSE = SD of the replicate-level values / sqrt(R); for RMSE the",
        "  delta method gives MCSE(MSE) / (2 * RMSE).",
        "  95% Monte Carlo interval = mean -/+ 1.96 * MCSE.",
    ]

    path = output_dir / "mcse_report.txt"
    path.write_text("\n".join(text) + "\n", encoding="utf-8")
    written.append(path)

    return written


if __name__ == "__main__":
    summary_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SUMMARY
    out_path = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUTPUT
    target = float(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_TARGET_MCSE

    files = build_report(summary_path, out_path, target)

    print(f"Wrote {len(files)} files to {out_path}")
    for file in files:
        print("  ", file.name)

    print()
    print((out_path / "mcse_report.txt").read_text(encoding="utf-8"))
