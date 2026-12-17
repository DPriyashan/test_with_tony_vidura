"""
simulation/compare_scenarios.py

Collect the results of all PS scenarios and draw the charts that compare
them (including the comparison with the correct model, S01).

Use it after every scenario has been run with main.py, for example on
different lab computers. Copy each computer's scenario folder into one
results folder first:

    results/main_experiments/
        S01_correct/          metrics/all_metrics_long.csv   raw/...
        S02_omit_X4/          ...
        ...

Run:
    python -m simulation.compare_scenarios [results_root] [target_mcse]

Steps
    1. Find every scenario folder that has metrics/all_metrics_long.csv.
    2. Check that the scenarios are comparable (same sample sizes, same
       number of replications, same datasets, S01 present).
    3. Write the combined metrics file.
    4. Draw all figures and tables from the combined results.
    5. Write the Monte Carlo error (MCSE) report.

Outputs (in <results_root>/combined/):
    metrics/all_metrics_long.csv
    figures/...            (including 8_vs_correct_model/)
    mcse/...

WHERE TO SAVE IT
----------------
    project_root/simulation/compare_scenarios.py

PURPOSE
-------
main.py runs ONE scenario at a time (possibly on different computers). This
script collects the finished scenarios into one place, checks they can really
be compared, and produces the cross-scenario figures, tables and the Monte
Carlo error report.

HOW IT CONNECTS TO THE OTHER SCRIPTS
------------------------------------
  Reads      <results>/<scenario>/metrics/all_metrics_long.csv for every
             scenario folder (written by main.py / run_monte_carlo.py), and the
             raw replicate files for the seed check.
  Calls      simulation/plots.py       make_all_plots  (all figures and tables)
             simulation/mcse_report.py build_report    (Monte Carlo error)
  Called by  you, by hand, after all scenarios have run. main.py does not call it:
             main.py has its own simpler combine step (combine_scenario_results),
             which makes combined/ without these comparability checks.
  Writes     <results>/combined/metrics, figures, mcse

WHAT THIS CODE DOES NOT DO
--------------------------
  * It does not run any simulation.
  * It does not repair differences: if the scenarios used different sample
    sizes, numbers of replications or random seeds (so different datasets),
    it STOPS with an error, because the comparison would not be fair.

FUNCTION MAP
------------
  find_scenario_metrics   step 1: find the scenario result files
  load_scenarios          stack them (the latest copy of a repeated cell wins)
  check_comparable        step 2: same sizes, replications, seeds; S01 present
  compare_scenarios       steps 1-5: combine, draw, report
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "results" / "main_experiments"
DEFAULT_TARGET_MCSE = 0.05

CELL = ["structure", "setting", "n", "misspecification", "estimator"]
CORRECT_SCENARIO = "S01"


def find_scenario_metrics(root: Path) -> list[Path]:
    """Step 1: every scenario folder with a metrics file (not 'combined')."""

    files = sorted(
        p for p in root.glob("*/metrics/all_metrics_long.csv")
        if p.parent.parent.name not in ("combined", "summary")
    )

    if not files:
        raise FileNotFoundError(
            f"No scenario results found under {root}.\n"
            "Expected <root>/<scenario>/metrics/all_metrics_long.csv"
        )

    return files


def load_scenarios(files: list[Path]) -> pd.DataFrame:
    """Read and stack the scenario metric files."""

    frames = []
    for path in files:
        df = pd.read_csv(path)
        df["source_folder"] = path.parent.parent.name
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    # If a cell was run twice, keep the latest.
    return combined.drop_duplicates(subset=CELL, keep="last").reset_index(
        drop=True
    )


def check_comparable(df: pd.DataFrame, root: Path) -> list[str]:
    """
    Step 2: checks that make the scenarios comparable.

    Returns a list of warnings; raises ValueError for problems that make a
    comparison meaningless.
    """

    warnings: list[str] = []
    scenarios = sorted(df["misspecification"].unique())

    # S01 is the baseline of the comparison charts.
    if not any(str(s).startswith(CORRECT_SCENARIO) for s in scenarios):
        warnings.append(
            f"Scenario {CORRECT_SCENARIO} (correct model) is missing: the "
            "comparison-with-the-correct-model charts will not be drawn."
        )

    # Same sample sizes and replications everywhere.
    sizes = df.groupby("misspecification")["n"].apply(
        lambda s: tuple(sorted(s.unique()))
    )
    if sizes.nunique() > 1:
        raise ValueError(
            "Scenarios were run with different sample sizes:\n"
            f"{sizes.to_string()}"
        )

    if "n_replicates" in df.columns:
        reps = df.groupby("misspecification")["n_replicates"].apply(
            lambda s: tuple(sorted(s.unique()))
        )
        if reps.nunique() > 1:
            raise ValueError(
                "Scenarios used different numbers of replications:\n"
                f"{reps.to_string()}"
            )

    # Same datasets: the fit seed of replication r must match across
    # scenarios (it comes from the same random-number stream).
    raw_files = list(root.glob("*/raw/**/replicate_metrics.csv"))
    if raw_files:
        raw = pd.concat(
            (pd.read_csv(p) for p in raw_files), ignore_index=True
        )
        if {"seed", "replicate"} <= set(raw.columns):
            seeds = (
                raw.drop_duplicates(
                    ["structure", "setting", "n", "misspecification",
                     "replicate"]
                )
                .groupby(["structure", "setting", "n", "replicate"])["seed"]
                .nunique()
            )
            if (seeds > 1).any():
                raise ValueError(
                    "The scenarios did not use the same datasets (their "
                    "random seeds differ). Re-run them with the same "
                    "BASE_SEED, sample sizes and number of replications."
                )
        else:
            warnings.append("Raw files have no seeds: dataset check skipped.")
    else:
        warnings.append(
            "No raw/ replicate files found: the boxplots and the paired "
            "comparisons will not be drawn."
        )

    return warnings


def compare_scenarios(root: Path, target_mcse: float) -> Path:
    """Steps 1-5."""

    root = Path(root)
    out = root / "combined"

    files = find_scenario_metrics(root)
    print(f"Found {len(files)} scenario result files:")
    for path in files:
        print("  ", path.parent.parent.name)

    df = load_scenarios(files)
    for message in check_comparable(df, root):
        print("WARNING:", message)

    # Step 3: combined metrics.
    metrics_dir = out / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    combined_csv = metrics_dir / "all_metrics_long.csv"
    df.drop(columns=["source_folder"]).to_csv(combined_csv, index=False)
    print(f"Combined metrics: {combined_csv}")

    # Step 4: figures and tables.
    from simulation.plots import make_all_plots

    written = make_all_plots(combined_csv, out / "figures")
    print(f"Figures and tables: {len(written)} files in {out / 'figures'}")

    # Step 5: Monte Carlo error report.
    try:
        from simulation.mcse_report import build_report

        build_report(combined_csv, out / "mcse", target_mcse)
        print(f"MCSE report: {out / 'mcse'}")
    except (ValueError, FileNotFoundError) as error:
        print("MCSE report skipped:", error)

    return out


if __name__ == "__main__":
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    root_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    target_arg = float(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_TARGET_MCSE

    compare_scenarios(root_arg, target_arg)
