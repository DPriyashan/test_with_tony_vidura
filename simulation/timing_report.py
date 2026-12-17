"""
simulation/timing_report.py

Collect the timing of every finished scenario into ONE table, and project
the time of a full run.

Run after (or during) the simulation:
    python -m simulation.timing_report

Reads  results/main_experiments/*/timing/timing_log.csv
Writes results/main_experiments/combined/timing_summary.csv
       results/main_experiments/combined/timing_by_sample_size.csv

WHERE TO SAVE IT
----------------
    project_root/simulation/timing_report.py

PURPOSE
-------
Collects the run time of every finished scenario into one table and shows the
mean time per replication by sample size, the share spent on tuning, and the
total compute hours. Use it to see how long the full run will take.

HOW IT CONNECTS TO THE OTHER SCRIPTS
------------------------------------
  Reads      results/main_experiments/*/timing/timing_log.csv, written by
             run_monte_carlo.py (_append_timing) for each scenario.
  Called by  main.py at the end of a run (timing_report), or by hand:
             python -m simulation.timing_report
  Writes     results/main_experiments/combined/timing_summary.csv and
             timing_by_sample_size.csv

WHAT THIS CODE DOES NOT DO
--------------------------
  * It does not measure time itself; it only summarises what was logged.
  * It only reflects cells that have finished; with unfinished runs it shows
    the part done so far.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "results" / "main_experiments"


def hours(seconds):
    return round(float(seconds) / 3600, 2)


def main():
    files = sorted(OUTPUT_ROOT.glob("*/timing/timing_log.csv"))

    if not files:
        print(f"No timing_log.csv files found under {OUTPUT_ROOT}")
        return

    frames = []
    for path in files:
        frame = pd.read_csv(path)
        frame.insert(0, "scenario_folder", path.parents[1].name)
        frames.append(frame)

    log = pd.concat(frames, ignore_index=True)
    log["compute_hours"] = log[
        "total_compute_seconds_all_replications"
    ].map(hours)

    out = OUTPUT_ROOT / "combined"
    out.mkdir(parents=True, exist_ok=True)

    log.to_csv(out / "timing_summary.csv", index=False)

    by_n = (
        log.groupby("n")[
            [
                "mean_seconds_per_replication",
                "mean_tuning_seconds",
                "mean_fit_all_seconds",
            ]
        ]
        .mean()
        .round(1)
    )
    by_n["share_tuning_%"] = (
        100 * by_n["mean_tuning_seconds"] / by_n["mean_seconds_per_replication"]
    ).round(0)
    by_n.to_csv(out / "timing_by_sample_size.csv")

    print("\nMean time per replication by sample size (seconds)")
    print(by_n.to_string())

    print("\nCompute time per scenario (hours, all replications finished)")
    per_scenario = log.groupby("scenario_folder")["compute_hours"].sum()
    print(per_scenario.to_string())
    print(f"\nTotal compute time recorded: {per_scenario.sum():.1f} hours")
    print(f"\nSaved: {out / 'timing_summary.csv'}")


if __name__ == "__main__":
    main()
