"""
main.py
=======
Run the CATE propensity-score misspecification study one scenario
at a time and save each scenario's outputs in a separate folder.

Estimators (six): AIPW, X-, R-, DR-Learner, Causal Forest, Double ML.

Random seed (supervisors' Option A)
-----------------------------------
The seed is set ONCE, outside every loop, and is never changed:

    BASE_SEED = 42   ->   rng = np.random.default_rng(42)   (made once inside
                          run_monte_carlo, before its loops)

* One random generator is created and reused for ALL replications, so each
  replication gets NEW data and the whole run can be repeated exactly.
* The population (covariance matrix, true PS coefficients, outcome
  coefficients) is fixed; only the data drawn from it change.
* Within one replication, all six estimators are fitted to the SAME dataset.
* main.py passes the SAME BASE_SEED to every scenario run. Because the data
  are generated before the scenarios are looked at, running the scenarios
  one at a time gives every scenario the SAME datasets, exactly as if they
  had been run together. For this to hold, keep STRUCTURES, SETTINGS,
  SAMPLE_SIZES and N_REPLICATIONS identical in every run.

Expected scenario folders:
results/main_experiments/
    S01_correct/
    S02_omit_X4/
    S03_omit_X7/
    S04_1_omit_X1_X2/
    S04_2_omit_X3_X6/
    S04_3_omit_all_interactions/
    S05_add_X8/
    combined/          (all scenarios together, for cross-scenario figures)

Each scenario has its own config, metrics, figures, logs and checkpoints.

Timing and checkpoints
----------------------
* Wall-clock time is logged for the simulation, saving and figure steps of
  each scenario, and for the whole run. results/main_experiments/
  timing_summary.csv lists the time of every scenario.
* After each scenario a checkpoint (checkpoints/scenario_status.json) is
  written. If the run crashes, run main.py again: finished scenarios are
  skipped and the run continues from the first unfinished one. A scenario that
  was interrupted is re-run from its start with the same seed, so results are
  identical to an uninterrupted run. Set FORCE_RERUN = True to redo everything.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# Step 1a: the folder that contains this file is the project root.
PROJECT_ROOT = Path(__file__).resolve().parent

# Step 1b: folders of the simulation code and the PS scenario definitions.
SIMULATION_DIR = PROJECT_ROOT / "simulation"

MISSPECIFICATION_DIR = PROJECT_ROOT / "misspecification"

# Step 1c: every scenario saves its results below this folder.
OUTPUT_ROOT = PROJECT_ROOT / "results" / "main_experiments"


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

# Step 2a: run size.
# "all"   = full experiment for the selected scenario(s).
# "pilot" = small test run.
RUN_MODE = "all"


# Step 2b: choose the propensity-score scenarios to run.
# Select scenarios by uncommenting the required line.
# Recommended: run only ONE scenario at a time on a limited computer.
# (Every scenario run uses the same seed, so all scenarios see the SAME data.)

SCENARIO_SELECTION = [
    "S01",    # Correct propensity-score model
    "S02",    # Omit confounder X4
    "S03",    # Omit treatment-only variable X7
    "S04_1",  # Omit confounder x confounder interaction (X1_X2)
    "S04_2",  # Omit confounder x treatment-only interaction (X3_X6)
    "S04_3",  # Omit all interactions
    "S05",    # Add irrelevant outcome-only variable X8
]

# Step 2c: output folder name for each scenario ID (IDs come from
# misspecification/build_ps_scenarios.py).
SCENARIO_FOLDERS = {
    "S01": "S01_correct",
    "S02": "S02_omit_X4",
    "S03": "S03_omit_X7",
    "S04_1": "S04_1_omit_X1_X2",
    "S04_2": "S04_2_omit_X3_X6",
    "S04_3": "S04_3_omit_all_interactions",
    "S05": "S05_add_X8",
}


# Step 2d: full experiment settings.
# IMPORTANT: keep these the same in every scenario run, so that the data
# stream (and therefore the datasets) is identical for every scenario.
# Both covariate structures. Keep this list AND its order identical on every
# computer: the datasets are drawn one structure after the other from the one
# seed stream, so a different order or a missing structure changes the data.
STRUCTURES = ["independent", "correlated"]
# Outcome settings (CATE designs, see Data Generation/generate_cate.py):
#   S1 complex linear | S2 tau = 8*x2 | S3 tau = 1 + 2*x2*x5 |
#   S4 tau = x1 + log(1 + exp(x2)).  Each setting multiplies the run time.
# Keep this list AND its order identical on every computer.
SETTINGS = ["S2"]
SAMPLE_SIZES = [500, 2500, 5000]

N_REPLICATIONS = 1000

# Step 2e: used only when RUN_MODE = "pilot".
PILOT_CONFIG = {
    "structures": ["independent", "correlated"],
    "settings": ["S2"],
    "sample_sizes": [500],
    "replications": 5,
}

# Step 2f: THE seed. Set once here, outside every loop, and never changed.
# run_monte_carlo turns it into ONE generator, np.random.default_rng(BASE_SEED),
# that creates all datasets and all estimator seeds.
BASE_SEED = 42

# Step 2g: reduce concurrent resource usage.
N_JOBS = 4

# Step 2g-2: checkpoint control.
# False = skip scenarios already finished with the SAME settings (resume).
# True  = ignore checkpoints and re-run every selected scenario.
FORCE_RERUN = False

# Step 2h: the six estimators compared in the study.
ESTIMATORS = [
    "AIPW",
    "X-Learner",
    "R-Learner",
    "DR-Learner",
    "Causal Forest",
    "Double ML",
]

# Step 2i: confidence-interval coverage is not included in this run. It will be
# run separately later (see CI_NATIVE and CI_BOOTSTRAP_SAMPLES in
# simulation/run_monte_carlo.py, both off by default).
METRICS = ["bias", "mse", "rmse", "pehe"]


# ============================================================
# 3. CREATE SCENARIO-SPECIFIC OUTPUT FOLDERS
# ============================================================

def create_scenario_directories(
    scenario_name: str,
) -> dict[str, Path]:
    """Create separate output directories for one scenario."""

    # Step 3a: the scenario's own root folder.
    scenario_root = OUTPUT_ROOT / scenario_name

    # Step 3b: sub-folders for its config, metrics, figures and logs.
    folders = {
        "root": scenario_root,
        "config": scenario_root / "config",
        "metrics": scenario_root / "metrics",
        "figures": scenario_root / "figures",
        "logs": scenario_root / "logs",
        "checkpoints": scenario_root / "checkpoints",
    }

    # Step 3c: create them (no error if they already exist).
    for path in folders.values():
        path.mkdir(parents=True, exist_ok=True)

    return folders


# ============================================================
# 3b. TIMING AND CHECKPOINT HELPERS
# ============================================================

STATUS_FILE_NAME = "scenario_status.json"


def format_duration(seconds: float) -> str:
    """Return seconds as 'Hh MMm SSs'."""

    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)

    return f"{hours}h {minutes:02d}m {secs:02d}s"


def write_json_atomic(path: Path, data: dict) -> None:
    """Write JSON safely: a crash mid-write cannot corrupt the old file."""

    tmp_path = path.with_suffix(path.suffix + ".tmp")

    with tmp_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)
        file.flush()
        os.fsync(file.fileno())

    os.replace(tmp_path, path)


def design_fingerprint(config: dict, scenario_id: str) -> dict:
    """Everything that decides the data stream and results of a scenario."""

    return {
        "scenario": scenario_id,
        "run_mode": config["run_mode"],
        "structures": config["structures"],
        "settings": config["settings"],
        "sample_sizes": config["sample_sizes"],
        "replications": config["replications"],
        "estimators": config["estimators"],
        "base_seed": config["base_seed"],
    }


def read_status(checkpoint_dir: Path) -> dict | None:
    """Read a scenario's checkpoint; None if missing or unreadable."""

    status_file = checkpoint_dir / STATUS_FILE_NAME

    if not status_file.is_file():
        return None

    try:
        with status_file.open(encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        logging.warning("Unreadable checkpoint %s; ignoring it.", status_file)
        return None


def write_status(
    checkpoint_dir: Path,
    fingerprint: dict,
    status: str,
    **extra,
) -> None:
    """Save the scenario's checkpoint (running / completed / failed)."""

    write_json_atomic(
        checkpoint_dir / STATUS_FILE_NAME,
        {
            "status": status,
            "fingerprint": fingerprint,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            **extra,
        },
    )


def scenario_is_complete(
    folders: dict[str, Path],
    fingerprint: dict,
) -> bool:
    """True if this scenario already finished with the same settings."""

    status = read_status(folders["checkpoints"])

    if status is None:
        return False

    if status.get("status") == "running":
        logging.warning(
            "Previous run of this scenario was interrupted; "
            "it will be re-run from its start."
        )
        return False

    if status.get("status") != "completed":
        return False

    if status.get("fingerprint") != fingerprint:
        logging.warning(
            "Saved results used different settings; re-running this scenario."
        )
        return False

    return (folders["metrics"] / "all_metrics_long.csv").is_file()


def write_timing_summary() -> Path | None:
    """Collect every scenario's timing into one CSV."""

    rows = []

    for scenario_id, folder_name in SCENARIO_FOLDERS.items():
        status = read_status(OUTPUT_ROOT / folder_name / "checkpoints")

        if status is None:
            continue

        rows.append(
            {
                "scenario": scenario_id,
                "folder": folder_name,
                "status": status.get("status"),
                "started_at": status.get("started_at"),
                "finished_at": status.get("finished_at"),
                "simulation_seconds": status.get("simulation_seconds"),
                "figures_seconds": status.get("figures_seconds"),
                "total_seconds": status.get("total_seconds"),
                "total_hms": status.get("total_hms"),
            }
        )

    if not rows:
        return None

    timing_csv = OUTPUT_ROOT / "timing_summary.csv"
    pd.DataFrame(rows).to_csv(timing_csv, index=False)

    logging.info("Timing summary saved to %s", timing_csv)

    return timing_csv


# ============================================================
# 4. LOGGING
# ============================================================

def configure_logging(log_dir: Path) -> Path:
    """Write logs to both the terminal and a scenario-specific file."""

    # Step 4a: one time-stamped log file per run.
    log_file = log_dir / (
        f"experiment_{datetime.now():%Y%m%d_%H%M%S}.log"
    )

    # Step 4b: send every message to the terminal and to the log file.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
        force=True,
    )

    return log_file


# ============================================================
# 5. BUILD AND VALIDATE CONFIGURATION
# ============================================================

def build_config() -> dict:
    """Build the experiment configuration."""

    # Step 5a: choose the pilot or the full settings.
    if RUN_MODE == "pilot":
        selected = {
            "structures": list(PILOT_CONFIG["structures"]),
            "settings": list(PILOT_CONFIG["settings"]),
            "sample_sizes": list(PILOT_CONFIG["sample_sizes"]),
            "replications": PILOT_CONFIG["replications"],
        }

    elif RUN_MODE == "all":
        selected = {
            "structures": list(STRUCTURES),
            "settings": list(SETTINGS),
            "sample_sizes": list(SAMPLE_SIZES),
            "replications": N_REPLICATIONS,
        }

    else:
        raise ValueError("RUN_MODE must be 'pilot' or 'all'.")

    # Step 5b: check the scenario selection.
    if not SCENARIO_SELECTION:
        raise ValueError(
            "No scenarios selected. Uncomment at least one "
            "scenario in SCENARIO_SELECTION."
        )

    if len(set(SCENARIO_SELECTION)) != len(SCENARIO_SELECTION):
        raise ValueError("Duplicate scenario identifiers detected.")

    valid_scenarios = set(SCENARIO_FOLDERS)

    invalid_scenarios = (
        set(SCENARIO_SELECTION) - valid_scenarios
    )

    if invalid_scenarios:
        raise ValueError(
            f"Invalid scenario identifiers: {sorted(invalid_scenarios)}"
        )

    # Step 5c: check the design settings.
    if selected["replications"] < 1:
        raise ValueError("Replications must be at least 1.")

    if not set(selected["structures"]).issubset(
        {"independent", "correlated"}
    ):
        raise ValueError("Invalid data structure selected.")

    if not set(selected["settings"]).issubset({"S1", "S2", "S3", "S4"}):
        raise ValueError("Settings must be chosen from S1, S2, S3, S4.")

    if any(
        isinstance(n, bool) or not isinstance(n, int) or n < 1
        for n in selected["sample_sizes"]
    ):
        raise ValueError("Sample sizes must be positive integers.")

    # Step 5d: the seed must be a plain integer, set once.
    if isinstance(BASE_SEED, bool) or not isinstance(BASE_SEED, int):
        raise ValueError("BASE_SEED must be an integer.")

    # Step 5e: return the full configuration (saved to disk for each scenario).
    return {
        "project_root": str(PROJECT_ROOT),
        "run_mode": RUN_MODE,
        **selected,
        "scenarios": list(SCENARIO_SELECTION),
        "estimators": list(ESTIMATORS),
        "metrics": list(METRICS),
        "base_seed": BASE_SEED,
        "seed_note": (
            "Seed set once outside all loops; one generator is reused for "
            "all replications. Same seed for every scenario run."
        ),
        "n_jobs": N_JOBS,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def save_config(config: dict, config_dir: Path) -> Path:
    """Save the exact configuration for the selected scenario."""

    # Step 5f: write the configuration as a readable JSON file.
    config_file = config_dir / "experiment_config.json"

    with config_file.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)

    logging.info("Configuration saved to %s", config_file)

    return config_file


# ============================================================
# 6. CHECK PROJECT FILES
# ============================================================

def validate_project_paths() -> None:
    """Check required files before starting the simulations."""

    # Step 6a: files the simulation cannot run without.
    required_files = [
        SIMULATION_DIR / "__init__.py",
        SIMULATION_DIR / "run_monte_carlo.py",
        SIMULATION_DIR / "generate_replicate.py",
        SIMULATION_DIR / "fit_estimators.py",
        SIMULATION_DIR / "metrics.py",
        MISSPECIFICATION_DIR / "build_ps_scenarios.py",
        PROJECT_ROOT / "estimators" / "causal_ml" / "_ps_wrapper.py",
    ]

    # Step 6b: stop early, with a clear message, if any file is missing.
    missing = [
        str(path)
        for path in required_files
        if not path.is_file()
    ]

    if missing:
        raise FileNotFoundError(
            "Required project files were not found:\n  - "
            + "\n  - ".join(missing)
        )


# ============================================================
# 7. RUN ONE SCENARIO
# ============================================================

def run_one_scenario(
    config: dict,
    scenario_id: str,
    scenario_name: str,
    scenario_root: Path,
):
    """
    Run the Monte Carlo simulation for one scenario.

    The runner's RESULTS_DIR is redirected to this scenario's folder.
    """

    # Step 7a: make sure the project can be imported.
    project_path = str(PROJECT_ROOT)

    if project_path not in sys.path:
        sys.path.insert(0, project_path)

    # Step 7b: import the module itself so its output directory can be set.
    runner_module = importlib.import_module(
        "simulation.run_monte_carlo"
    )

    # Step 7c: the runner computes its summary and raw-output paths from
    # RESULTS_DIR when it is imported, so changing RESULTS_DIR alone is not
    # enough: redirect every output path to this scenario's folder.
    for name in ("RESULTS_DIR", "SUMMARY_DIR", "RAW_DIR", "SUMMARY_CSV"):
        if not hasattr(runner_module, name):
            raise AttributeError(
                f"simulation.run_monte_carlo does not expose {name}. "
                "Please check run_monte_carlo.py and update its "
                "output-path handling before running this version."
            )

    runner_module.RESULTS_DIR = scenario_root
    runner_module.SUMMARY_DIR = scenario_root / "metrics"
    runner_module.RAW_DIR = scenario_root / "raw"
    runner_module.SUMMARY_CSV = (
        runner_module.SUMMARY_DIR / "all_metrics_long.csv"
    )
    runner_module.SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    runner_module.RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Step 7d: the scenario ID is the key of SCENARIO_DEFINITIONS.
    scenario_key = scenario_id

    # Step 7e: record what is about to run.
    logging.info("Scenario ID: %s", scenario_id)
    logging.info("Resolved scenario: %s", scenario_key)
    logging.info("Scenario output directory: %s", scenario_root)
    logging.info("Structures: %s", config["structures"])
    logging.info("Settings: %s", config["settings"])
    logging.info("Sample sizes: %s", config["sample_sizes"])
    logging.info("Replications: %s", config["replications"])
    logging.info("Estimators: %s", config["estimators"])
    logging.info(
        "Seed (set once, outside all loops): %s", config["base_seed"]
    )
    logging.info("Parallel jobs: %s", config["n_jobs"])

    run_monte_carlo = runner_module.run_monte_carlo

    # Step 7f: run the Monte Carlo study for this one scenario.
    # random_seed is the SAME fixed BASE_SEED for every scenario. Inside,
    # run_monte_carlo creates ONE generator before its loops and reuses it for
    # all replications (nothing is re-seeded), so each replication has new
    # data and all six estimators see the same dataset.
    results = run_monte_carlo(
        sample_sizes=config["sample_sizes"],
        covariate_settings=config["structures"],
        outcome_settings=config["settings"],
        n_replications=config["replications"],
        misspecification_scenarios=[scenario_key],
        random_seed=config["base_seed"],
        n_jobs=config["n_jobs"],
    )

    return results


# ============================================================
# 8. SAVE RESULTS
# ============================================================

def save_returned_results(
    results,
    metrics_dir: Path,
) -> Path | None:
    """Save returned aggregated metrics without deleting prior results."""

    # Step 8a: the runner must return a DataFrame of aggregated metrics.
    if not isinstance(results, pd.DataFrame):
        logging.warning(
            "Runner returned %s instead of a DataFrame. "
            "No returned metrics were saved by main.py.",
            type(results).__name__,
        )
        return None

    if results.empty:
        logging.warning("Runner returned an empty DataFrame.")
        return None

    # Step 8b: save the metrics for this scenario only.
    output_file = metrics_dir / "all_metrics_long.csv"

    # The scenario gets its own file, so other scenarios are unaffected.
    results.to_csv(output_file, index=False)

    logging.info("Metrics saved to %s", output_file)

    return output_file


# ============================================================
# 9. CREATE FIGURES
# ============================================================

def make_figures(
    summary_csv: Path | None,
    figures_dir: Path,
) -> None:
    """Generate plots without interrupting a completed simulation."""

    # Step 9a: nothing to plot without a metrics file.
    if summary_csv is None or not summary_csv.is_file():
        logging.warning(
            "No returned metrics CSV was found. Skipping figure creation."
        )
        return

    # Step 9b: draw the figures and tables; a plotting problem must never
    # destroy finished simulation results.
    try:
        from simulation.plots import make_all_plots

        written = make_all_plots(summary_csv, figures_dir)

        logging.info(
            "Saved %d figure/table files to %s",
            len(written),
            figures_dir,
        )

    except Exception:
        logging.exception(
            "Figure creation failed. The metrics CSV, if saved, "
            "has been retained."
        )


# ============================================================
# 10. COMBINE SCENARIOS
# ============================================================

def combine_scenario_results() -> Path | None:
    """
    Combine every finished scenario into one metrics file and make the
    cross-scenario figures (for example the change in RMSE versus S01).

    Scenarios are run one at a time, so this step reads whatever scenario
    folders already exist and needs at least two of them.
    """

    # Step 10a: collect the metrics of every finished scenario.
    frames = []

    for folder_name in SCENARIO_FOLDERS.values():
        csv_path = OUTPUT_ROOT / folder_name / "metrics" / "all_metrics_long.csv"

        if csv_path.is_file():
            frames.append(pd.read_csv(csv_path))

    # Step 10b: a comparison needs at least two scenarios.
    if len(frames) < 2:
        logging.info(
            "Fewer than two finished scenarios; skipping combined results."
        )
        return None

    # Step 10c: write the combined metrics file.
    combined_dir = OUTPUT_ROOT / "combined"
    (combined_dir / "metrics").mkdir(parents=True, exist_ok=True)

    combined_csv = combined_dir / "metrics" / "all_metrics_long.csv"

    pd.concat(frames, ignore_index=True).to_csv(combined_csv, index=False)

    logging.info("Combined metrics saved to %s", combined_csv)

    # Step 10d: cross-scenario figures and tables.
    make_figures(combined_csv, combined_dir / "figures")

    return combined_csv


# ============================================================
# 11. MAIN
# ============================================================

def main() -> None:
    # Step 11a: build and validate the configuration, check the files.
    config = build_config()
    validate_project_paths()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    # Step 11b: terminal logging for the start-up messages.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    logging.info("=" * 65)
    logging.info("CATE PROPENSITY-SCORE MISSPECIFICATION STUDY")
    logging.info("=" * 65)
    logging.info("Run mode: %s", RUN_MODE)
    logging.info("Selected scenarios: %s", SCENARIO_SELECTION)
    logging.info("Estimators: %s", ESTIMATORS)
    logging.info("Seed set once, outside all loops: %s", BASE_SEED)
    logging.info("Force re-run (ignore checkpoints): %s", FORCE_RERUN)

    # Step 11c: start the overall timer.
    run_start = time.perf_counter()

    try:
        # Step 11d: run each selected scenario separately. The seed is NOT
        # changed between scenarios, so every scenario sees the same datasets.
        for scenario_id in config["scenarios"]:
            # Descriptive folder name for this scenario.
            scenario_name = SCENARIO_FOLDERS[scenario_id]

            # Ensure the folder name is a simple directory name.
            scenario_name = Path(scenario_name).name

            folders = create_scenario_directories(scenario_name)

            configure_logging(folders["logs"])

            scenario_config = {
                **config,
                "scenarios": [scenario_id],
                "resolved_scenario": scenario_name,
                "output_root": str(folders["root"]),
            }

            fingerprint = design_fingerprint(scenario_config, scenario_id)

            # Step 11e: checkpoint resume - skip a scenario that is finished.
            if not FORCE_RERUN and scenario_is_complete(folders, fingerprint):
                done = read_status(folders["checkpoints"]) or {}
                logging.info(
                    "SKIPPING %s: already completed (%s). "
                    "Set FORCE_RERUN = True to run it again.",
                    scenario_name,
                    done.get("total_hms", "time not recorded"),
                )
                continue

            logging.info("")
            logging.info("#" * 65)
            logging.info("STARTING SCENARIO: %s", scenario_name)
            logging.info("#" * 65)

            # Step 11f: save this scenario's configuration.
            save_config(scenario_config, folders["config"])

            # Step 11g: mark the scenario as running (crash marker) and time it.
            started_at = datetime.now().isoformat(timespec="seconds")
            scenario_start = time.perf_counter()

            write_status(
                folders["checkpoints"],
                fingerprint,
                "running",
                started_at=started_at,
            )

            try:
                # Step 11h: run the Monte Carlo study for this scenario.
                sim_start = time.perf_counter()

                results = run_one_scenario(
                    config=scenario_config,
                    scenario_id=scenario_id,
                    scenario_name=scenario_name,
                    scenario_root=folders["root"],
                )

                simulation_seconds = time.perf_counter() - sim_start

                logging.info(
                    "Simulation time for %s: %s",
                    scenario_name,
                    format_duration(simulation_seconds),
                )

                # Step 11i: save its metrics and draw its figures.
                summary_csv = save_returned_results(
                    results,
                    folders["metrics"],
                )

                fig_start = time.perf_counter()

                make_figures(
                    summary_csv,
                    folders["figures"],
                )

                figures_seconds = time.perf_counter() - fig_start

                # Step 11j: save the finished checkpoint with timings.
                total_seconds = time.perf_counter() - scenario_start

                write_status(
                    folders["checkpoints"],
                    fingerprint,
                    "completed" if summary_csv is not None
                    else "finished_without_metrics",
                    started_at=started_at,
                    finished_at=datetime.now().isoformat(timespec="seconds"),
                    simulation_seconds=round(simulation_seconds, 2),
                    figures_seconds=round(figures_seconds, 2),
                    total_seconds=round(total_seconds, 2),
                    total_hms=format_duration(total_seconds),
                )

                logging.info(
                    "SCENARIO COMPLETED: %s | total time %s "
                    "(simulation %s, figures %s)",
                    scenario_name,
                    format_duration(total_seconds),
                    format_duration(simulation_seconds),
                    format_duration(figures_seconds),
                )
                logging.info(
                    "Outputs saved under: %s",
                    folders["root"],
                )

            except Exception as error:
                elapsed = time.perf_counter() - scenario_start

                write_status(
                    folders["checkpoints"],
                    fingerprint,
                    "failed",
                    started_at=started_at,
                    failed_at=datetime.now().isoformat(timespec="seconds"),
                    total_seconds=round(elapsed, 2),
                    total_hms=format_duration(elapsed),
                    error=repr(error),
                )

                logging.exception(
                    "SCENARIO FAILED after %s: %s. "
                    "Previously saved scenario folders are retained. "
                    "Run main.py again to resume from this scenario.",
                    format_duration(elapsed),
                    scenario_name,
                )
                raise

        # Step 11k: combine all finished scenarios for the cross-scenario figures.
        combine_scenario_results()

        logging.info("=" * 65)
        logging.info("ALL SELECTED SCENARIOS COMPLETED")
        logging.info("=" * 65)

    finally:
        # Step 11l: always report the overall time, even after a crash.
        write_timing_summary()

        logging.info(
            "TOTAL RUN TIME (this session): %s",
            format_duration(time.perf_counter() - run_start),
        )


if __name__ == "__main__":
    main()
