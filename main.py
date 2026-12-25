"""
main.py
=======
Run the CATE propensity-score misspecification study one PS scenario at a
time. Each scenario is saved in its own folder.

Important reproducibility condition
-----------------------------------
The same BASE_SEED produces paired datasets across scenario runs only when
run_monte_carlo.py generates data independently of the selected PS scenario
and uses the same ordered design:
    STRUCTURES -> SETTINGS -> SAMPLE_SIZES -> replications.

The runner should create one NumPy Generator per run and reuse it throughout
data generation. Do not create/reseed a generator inside a scenario,
replication, or estimator loop.

This file does not change the data-generation or estimator implementation.
"""

from __future__ import annotations

import ast
import json
import logging
import subprocess
import sys
import time
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent
SIMULATION_DIR = PROJECT_ROOT / "simulation"
MISSPECIFICATION_DIR = PROJECT_ROOT / "misspecification"

OUTPUT_ROOT = PROJECT_ROOT / "results" / "main_experiments_train_test"


# ============================================================
# 2. EXPERIMENT CONFIGURATION
# ============================================================

# Final simulation design. These values must match simulation/tune_all.py.

# Select one or more scenarios. For a resource-limited computer, run one
# scenario at a time. Run S01 first as the reference scenario.
SCENARIO_SELECTION = [
    "S01",
    "S02",
    "S03",
    "S04_1",
    "S04_2",
    "S04_3",
    "S05",
    "S06_1",
    "S06_2",
    "S07",
    "S08_1",
    "S08_2",
    "S09_1_RF",
    "S09_1_SVM",
    "S09_2_RF",
    "S09_2_SVM",
    "S09_3_RF",
    "S09_3_SVM",
    "S10",
    "S10_RF",
    "S10_SVM",
]

SCENARIO_FOLDERS = {
    "S01": "S01_correct",
    "S02": "S02_omit_X4",
    "S03": "S03_omit_X7",
    "S04_1": "S04_1_omit_X1_X2",
    "S04_2": "S04_2_omit_X3_X6",
    "S04_3": "S04_3_omit_all_interactions",
    "S05": "S05_add_X8",
    "S06_1": "S06_1_add_X3_X4",
    "S06_2": "S06_2_add_X6_X7",
    "S07": "S07_add_X5_squared",
    "S08_1": "S08_1_forest_PS",
    "S08_2": "S08_2_svm_PS",
    "S09_1_RF": "S09_1_RF_omit_X4",
    "S09_1_SVM": "S09_1_SVM_omit_X4",
    "S09_2_RF": "S09_2_RF_omit_X1_X2",
    "S09_2_SVM": "S09_2_SVM_omit_X1_X2",
    "S09_3_RF": "S09_3_RF_add_X5_squared",
    "S09_3_SVM": "S09_3_SVM_add_X5_squared",
    "S10": "S10_omit_X4_add_X8",
    "S10_RF": "S10_RF_omit_X4_add_X8",
    "S10_SVM": "S10_SVM_omit_X4_add_X8",
}

# Keep the order identical in every scenario run and on every computer.
STRUCTURES = ["independent", "correlated"]
SETTINGS = ["S2"]
SAMPLE_SIZES = [500, 2500, 5000]

# Main simulation replication count. Set the SAME number in
# simulation/tune_all.py. main.py checks the tuning script and the saved
# tuning files against this value, and stops if they differ.
# (If tuning results are missing, main.py runs tune_all itself; see
# AUTO_RUN_TUNING below.)
N_REPLICATIONS = 100
TUNING_DIR = PROJECT_ROOT / "results" / f"tuning_reps{N_REPLICATIONS}"
BASE_SEED = 42
NOISE_SD = 1.0

# The runner runs as many replications at a time as there are workers
# (CHECKPOINT_EVERY = None in run_monte_carlo.py = automatic batch size).
# N_JOBS=-1 uses all logical cores. N_JOBS here controls the main run only;
# tune_all.py has its own N_JOBS.
N_JOBS = -1

# If the tuning results for this N_REPLICATIONS are missing or unfinished, run
# `python -m simulation.tune_all` first (it resumes where it stopped). It needs
# the same N_REPLICATIONS inside simulation/tune_all.py (checked below).
# Tuning is the slow part (many hours for 1000 replications). Set False to stop
# with an error instead of tuning automatically.
AUTO_RUN_TUNING = True

ESTIMATORS = [
    "AIPW",
    "X-Learner",
    "R-Learner",
    "DR-Learner",
    "Causal Forest",
    "Double ML",
]

# Descriptive list saved in the config. The runner determines the actual
# columns it calculates. Do not use this list to silently filter runner output.
METRICS = [
    "CATE_RMSE",
    "CATE_MSE",
    "CATE_Bias",
    "CATE_Absolute_Bias",
    "CATE_PEHE",
    "CATE_Sign_Accuracy",
    "CATE_Spearman",
    "PS_RMSE",
    "PS_MSE",
    "PS_Bias",
    "PS_Correlation",
    "PS_AUC",
]


class IncompleteTuning(FileNotFoundError):
    """Tuning outputs are missing or unfinished (tune_all can create them)."""


# ============================================================
# 3. OUTPUT DIRECTORIES
# ============================================================

def create_scenario_directories(scenario_name: str) -> dict[str, Path]:
    """Create the scenario's configuration, metrics, figures and log folders."""
    scenario_root = OUTPUT_ROOT / scenario_name

    folders = {
        "root": scenario_root,
        "config": scenario_root / "config",
        "metrics": scenario_root / "metrics",
        "figures": scenario_root / "figures",
        "logs": scenario_root / "logs",
        "raw": scenario_root / "raw",
    }

    for path in folders.values():
        path.mkdir(parents=True, exist_ok=True)

    return folders


def configure_logging(log_dir: Path) -> Path:
    """Log to the terminal and to a time-stamped file."""
    log_file = log_dir / f"experiment_{datetime.now():%Y%m%d_%H%M%S}.log"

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
# 4. CONFIGURATION AND VALIDATION
# ============================================================


def _read_literal_replication_count(py_file: Path) -> int | None:
    """
    Read N_REPLICATIONS from a tuning script without importing or executing it.
    Only simple literal integer assignments are considered.
    """
    try:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"Cannot inspect tuning script {py_file}: {exc}") from exc

    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            names = [
                target.id for target in node.targets
                if isinstance(target, ast.Name)
            ]
            if "N_REPLICATIONS" in names:
                try:
                    found.append(int(ast.literal_eval(node.value)))
                except (ValueError, TypeError):
                    raise ValueError(
                        f"{py_file} defines N_REPLICATIONS using a non-literal "
                        "value. Use a fixed integer so main.py can validate it."
                    )
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "N_REPLICATIONS":
                try:
                    found.append(int(ast.literal_eval(node.value)))
                except (ValueError, TypeError):
                    raise ValueError(
                        f"{py_file} defines N_REPLICATIONS using a non-literal "
                        "value. Use a fixed integer so main.py can validate it."
                    )

    if not found:
        return None
    if len(set(found)) != 1:
        raise ValueError(
            f"{py_file} contains conflicting N_REPLICATIONS assignments: {found}"
        )
    return found[0]


def validate_tuning_script_replications(expected: int) -> list[Path]:
    """
    Inspect all tuning-related Python scripts without running them.
    Every explicit N_REPLICATIONS value must match main.py.
    """
    tuning_scripts = sorted(
        path for path in SIMULATION_DIR.rglob("*.py")
        if any(token in path.stem.lower() for token in ("tune", "tuning"))
        and "__pycache__" not in path.parts
    )

    tune_all = SIMULATION_DIR / "tune_all.py"
    if not tune_all.is_file():
        raise FileNotFoundError(
            f"Required tuning script was not found: {tune_all}"
        )
    if tune_all not in tuning_scripts:
        tuning_scripts.append(tune_all)

    checked = []
    mismatches = []
    for script in sorted(set(tuning_scripts)):
        count = _read_literal_replication_count(script)
        if count is None:
            continue
        checked.append(script)
        if count != expected:
            mismatches.append(f"{script}: N_REPLICATIONS={count}")

    if not checked:
        raise ValueError(
            "No N_REPLICATIONS setting was found in the tuning scripts."
        )
    if mismatches:
        raise ValueError(
            "Replication-count mismatch. main.py uses "
            f"N_REPLICATIONS={expected}, but these tuning scripts differ:\n  "
            + "\n  ".join(mismatches)
        )

    logging.info(
        "Tuning script replication check passed: %s",
        {str(path): expected for path in checked},
    )
    return checked


def validate_existing_tuning_outputs(config: dict[str, Any]) -> None:
    """
    Validate the existing tuning configuration and each selected/split CSV.
    This function only reads files; it never launches a tuning script.
    """
    tuning_dir = Path(config["tuning_directory"])
    if not tuning_dir.is_dir():
        raise IncompleteTuning(
            f"Tuning output directory does not exist: {tuning_dir}"
        )

    config_path = tuning_dir / "tuning_config.json"
    if not config_path.is_file():
        raise IncompleteTuning(
            f"Missing tuning configuration: {config_path}"
        )

    tuning_config = json.loads(config_path.read_text(encoding="utf-8"))
    expected_config = {
        "base_seed": config["base_seed"],
        "structures": config["structures"],
        "settings": config["settings"],
        "sample_sizes": config["sample_sizes"],
        "n_replications": config["replications"],
        "noise_sd": config["noise_sd"],
        "test_size": 0.20,
    }
    differences = {
        key: (tuning_config.get(key), expected)
        for key, expected in expected_config.items()
        if tuning_config.get(key) != expected
    }
    if differences:
        details = "\n".join(
            f"  {key}: tuning={actual!r}; main.py={expected!r}"
            for key, (actual, expected) in differences.items()
        )
        raise ValueError(
            "The existing tuning_config.json does not match main.py:\n"
            + details
        )

    checked_cells = 0
    expected_ids = None

    for structure in config["structures"]:
        for setting in config["settings"]:
            for n in config["sample_sizes"]:
                label = f"{structure}_{setting}_{int(n)}"
                cell_dir = tuning_dir / label
                selected_path = cell_dir / f"{label}_selected.csv"
                split_path = cell_dir / f"{label}_test_rows.csv"

                for path in (selected_path, split_path):
                    if not path.is_file():
                        raise IncompleteTuning(
                            f"Missing tuning output for {label}: {path}"
                        )

                selected = pd.read_csv(selected_path)
                splits = pd.read_csv(split_path)

                for frame, path in (
                    (selected, selected_path),
                    (splits, split_path),
                ):
                    if "replication" not in frame.columns:
                        raise ValueError(
                            f"{path.name} has no 'replication' column."
                        )
                    if len(frame) < config["replications"]:
                        raise IncompleteTuning(
                            f"{path.name} contains {len(frame)} rows; "
                            f"main.py requires {config['replications']} "
                            "(tuning is unfinished)."
                        )
                    if len(frame) != config["replications"]:
                        raise ValueError(
                            f"{path.name} contains {len(frame)} rows; "
                            f"main.py requires {config['replications']}."
                        )
                    if frame["replication"].isna().any():
                        raise ValueError(
                            f"{path.name} contains missing replication IDs."
                        )
                    if frame["replication"].duplicated().any():
                        raise ValueError(
                            f"{path.name} contains duplicate replication IDs."
                        )

                selected_ids = set(selected["replication"].astype(int))
                split_ids = set(splits["replication"].astype(int))
                if selected_ids != split_ids:
                    raise ValueError(
                        f"Replication IDs differ between {selected_path.name} "
                        f"and {split_path.name}."
                    )

                if expected_ids is None:
                    expected_ids = selected_ids
                elif selected_ids != expected_ids:
                    raise ValueError(
                        f"Replication IDs are inconsistent across tuning cells; "
                        f"problem found in {label}."
                    )

                checked_cells += 1

    logging.info(
        "Existing tuning outputs validated: %d design cells, %d replications "
        "per cell. No tuning scripts were executed.",
        checked_cells,
        config["replications"],
    )


def ensure_tuning_available(config: dict[str, Any]) -> None:
    """
    Make sure complete tuning results exist for config["replications"].

    Missing or unfinished results: run `python -m simulation.tune_all` (it
    resumes unfinished work), then validate again. Results that exist but do
    not match this design raise an error; they are never overwritten.
    """
    try:
        validate_existing_tuning_outputs(config)
        return
    except IncompleteTuning as exc:
        reason = str(exc)

    if not AUTO_RUN_TUNING:
        raise IncompleteTuning(
            reason + "\nRun `python -m simulation.tune_all` first, or set "
            "AUTO_RUN_TUNING = True in main.py."
        )

    logging.info("=" * 72)
    logging.info("TUNING RESULTS NOT AVAILABLE: %s", reason)
    logging.info(
        "Running simulation.tune_all now for %d replications per cell. "
        "This can take many hours; if it stops, run main.py again and it "
        "resumes.", config["replications"],
    )
    logging.info("=" * 72)

    result = subprocess.run(
        [sys.executable, "-m", "simulation.tune_all"],
        cwd=str(PROJECT_ROOT),
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"simulation.tune_all stopped with exit code {result.returncode}. "
            "Fix the problem and run main.py again (tuning resumes)."
        )

    validate_existing_tuning_outputs(config)   # must be complete now


def build_config() -> dict[str, Any]:
    """Build and validate the final design used by tune_all.py and the runner."""
    if not isinstance(N_REPLICATIONS, int) or N_REPLICATIONS <= 0:
        raise ValueError("N_REPLICATIONS must be a positive integer.")
    if STRUCTURES != ["independent", "correlated"]:
        raise ValueError("STRUCTURES and their order must match tune_all.py.")
    if SETTINGS != ["S2"]:
        raise ValueError("SETTINGS must match the tuning design: ['S2'].")
    if SAMPLE_SIZES != [500, 2500, 5000]:
        raise ValueError("SAMPLE_SIZES and their order must match tune_all.py.")
    if BASE_SEED != 42:
        raise ValueError("BASE_SEED must match tune_all.py (42).")
    if NOISE_SD != 1.0:
        raise ValueError("NOISE_SD must match tune_all.py (1.0).")
    if N_JOBS == 0 or N_JOBS < -1:
        raise ValueError("N_JOBS must be -1 or a positive integer.")

    if not SCENARIO_SELECTION:
        raise ValueError("Select at least one PS scenario.")
    if len(SCENARIO_SELECTION) != len(set(SCENARIO_SELECTION)):
        raise ValueError("Duplicate scenario IDs were selected.")

    invalid = sorted(set(SCENARIO_SELECTION) - set(SCENARIO_FOLDERS))
    if invalid:
        raise ValueError(f"Unknown PS scenario IDs: {invalid}")

    return {
        "project_root": str(PROJECT_ROOT),
        "output_root": str(OUTPUT_ROOT),
        "structures": list(STRUCTURES),
        "settings": list(SETTINGS),
        "sample_sizes": list(SAMPLE_SIZES),
        "replications": int(N_REPLICATIONS),
        "scenarios": list(SCENARIO_SELECTION),
        "estimators": list(ESTIMATORS),
        "metrics_requested": list(METRICS),
        "base_seed": int(BASE_SEED),
        "noise_sd": float(NOISE_SD),
        "n_jobs": int(N_JOBS),
        "tuning_directory": str(TUNING_DIR),
        "seed_note": (
            "Each PS scenario starts from BASE_SEED=42 and uses the same ordered "
            "design. This reproduces the same generated datasets and splits "
            "across scenarios, verified by the runner's saved fingerprints."
        ),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


def save_config(config: dict[str, Any], config_dir: Path) -> Path:
    config_file = config_dir / "experiment_config.json"
    config_file.write_text(
        json.dumps(config, indent=4),
        encoding="utf-8",
    )
    logging.info("Configuration saved: %s", config_file)
    return config_file


def validate_project_paths() -> None:
    required_files = [
        SIMULATION_DIR / "__init__.py",
        SIMULATION_DIR / "run_monte_carlo.py",
        SIMULATION_DIR / "generate_replicate.py",
        SIMULATION_DIR / "fit_estimators.py",
        SIMULATION_DIR / "metrics.py",
        MISSPECIFICATION_DIR / "build_ps_scenarios.py",
    ]

    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required project files are missing:\n  - " + "\n  - ".join(missing)
        )


# ============================================================
# 6. RUN ONE SCENARIO
# ============================================================

def run_one_scenario(
    config: dict[str, Any],
    scenario_id: str,
    scenario_root: Path,
):
    """Run one PS scenario using the shared tuning files and exact design."""
    project_path = str(PROJECT_ROOT)
    if project_path not in sys.path:
        sys.path.insert(0, project_path)

    from simulation import run_monte_carlo as runner

    required_path_attributes = ("RESULTS_DIR", "SUMMARY_DIR", "RAW_DIR", "SUMMARY_CSV")
    missing_attributes = [
        name for name in required_path_attributes if not hasattr(runner, name)
    ]
    if missing_attributes:
        raise AttributeError(
            "simulation.run_monte_carlo is missing required output-path "
            f"attributes: {missing_attributes}."
        )

    # Redirect every output path used by the runner before starting.
    runner.RESULTS_DIR = scenario_root
    runner.SUMMARY_DIR = scenario_root / "metrics"
    runner.RAW_DIR = scenario_root / "raw"
    runner.SUMMARY_CSV = runner.SUMMARY_DIR / "all_metrics_long.csv"

    runner.SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    runner.RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Confirm main.py and tune_all.py are using the same final design.
    expected_runner_values = {
        # Replication count is passed directly to run_monte_carlo below.
        # The runner intentionally has no separate N_REPLICATES constant.
        "BASE_SEED": config["base_seed"],
        "NOISE_SD": config["noise_sd"],
        "SAMPLE_SIZES": config["sample_sizes"],
        "COVARIATE_SCENARIOS": config["structures"],
        "OUTCOME_SETTINGS": config["settings"],
    }
    for attribute, expected in expected_runner_values.items():
        actual = getattr(runner, attribute, None)
        if actual != expected:
            raise ValueError(
                f"Runner configuration mismatch for {attribute}: "
                f"runner={actual!r}, main.py={expected!r}."
            )

    logging.info("Scenario ID: %s", scenario_id)
    logging.info("Output folder: %s", scenario_root)
    logging.info("Structures: %s", config["structures"])
    logging.info("Settings: %s", config["settings"])
    logging.info("Sample sizes: %s", config["sample_sizes"])
    logging.info("Replications per cell: %s", config["replications"])
    logging.info("Base seed: %s", config["base_seed"])
    logging.info("Tuning directory: %s", config["tuning_directory"])

    return runner.run_monte_carlo(
        sample_sizes=config["sample_sizes"],
        covariate_settings=config["structures"],
        outcome_settings=config["settings"],
        n_replications=config["replications"],
        misspecification_scenarios=[scenario_id],
        random_seed=config["base_seed"],
        n_jobs=config["n_jobs"],
        noise_sd=config["noise_sd"],
    )


# ============================================================
# 7. SAVE RESULTS AND PLOTS
# ============================================================

def verify_scenario_outputs(scenario_root: Path) -> Path:
    """Check that the runner wrote its summary and train/test metric files."""
    summary_csv = scenario_root / "metrics" / "all_metrics_long.csv"
    if not summary_csv.is_file():
        raise FileNotFoundError(
            "The Monte Carlo runner did not create its expected summary CSV: "
            f"{summary_csv}"
        )

    required_dirs = (
        scenario_root / "metrics" / "cate_train",
        scenario_root / "metrics" / "cate_test",
        scenario_root / "metrics" / "propensity_train",
        scenario_root / "metrics" / "propensity_test",
    )
    missing = [str(path) for path in required_dirs if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "The runner did not create all required train/test metric folders:\n"
            + "\n".join(missing)
        )
    return summary_csv


def _has_train_test_metric_folders(results_dir: Path) -> bool:
    expected = (
        results_dir / "metrics" / "cate_train",
        results_dir / "metrics" / "cate_test",
        results_dir / "metrics" / "propensity_train",
        results_dir / "metrics" / "propensity_test",
    )
    return all(path.is_dir() for path in expected)


def make_figures(results_dir: Path, figures_dir: Path) -> None:
    """
    Draw all charts and tables for one results folder.

    results_dir is either one scenario folder (e.g. S01_correct) or the
    "combined" folder. plots.py reads the replication-level files in
        results_dir/metrics/cate_train
        results_dir/metrics/cate_test
        results_dir/metrics/propensity_train
        results_dir/metrics/propensity_test
    (one row per replication and estimator). It does NOT read
    all_metrics_long.csv, so we pass the FOLDER, not a CSV path.

    A plotting error is logged but never stops the simulation: the metric
    files are already saved, and the charts can be redrawn later with
        python -m simulation.plots --results-dir <folder> --output-dir <folder>\\figures
    """
    if not _has_train_test_metric_folders(results_dir):
        logging.warning(
            "Skipping plots for %s: expected metric folders were not found "
            "under metrics/ (cate_train, cate_test, propensity_train, "
            "propensity_test).",
            results_dir,
        )
        return

    try:
        from simulation.plots import make_all_plots

        figures_dir.mkdir(parents=True, exist_ok=True)
        # Pass the results FOLDER (plots.py finds the metric folders itself).
        written = make_all_plots(results_dir, figures_dir)
        logging.info(
            "Plotting completed for %s; %d files written.",
            results_dir, len(written),
        )
    except Exception:
        logging.exception(
            "Plot generation failed for %s; metrics are retained.", results_dir
        )


# ============================================================
# 8. COMBINE FINISHED SCENARIOS
# ============================================================

def combine_scenario_results() -> Path | None:
    """Combine replication-level summaries and metric files across scenarios."""
    frames = []
    included_scenarios = []

    combined_dir = OUTPUT_ROOT / "combined"
    combined_metrics = combined_dir / "metrics"
    combined_metrics.mkdir(parents=True, exist_ok=True)

    metric_subfolders = (
        "cate_train",
        "cate_test",
        "propensity_train",
        "propensity_test",
    )
    for subfolder in metric_subfolders:
        (combined_metrics / subfolder).mkdir(parents=True, exist_ok=True)

    for scenario_id, folder_name in SCENARIO_FOLDERS.items():
        scenario_root = OUTPUT_ROOT / folder_name
        csv_path = scenario_root / "metrics" / "all_metrics_long.csv"
        if not csv_path.is_file():
            continue

        try:
            frame = pd.read_csv(csv_path)
        except Exception:
            logging.exception("Could not read scenario metrics: %s", csv_path)
            continue

        if frame.empty:
            logging.warning("Empty scenario summary: %s", csv_path)
            continue

        if "misspecification" not in frame.columns:
            frame["misspecification"] = scenario_id
        elif frame["misspecification"].isna().all():
            frame["misspecification"] = scenario_id

        frames.append(frame)
        included_scenarios.append(scenario_id)

        # Copy each replication-level metric file into the corresponding
        # combined folder. Filenames already include the PS scenario ID.
        for subfolder in metric_subfolders:
            source_dir = scenario_root / "metrics" / subfolder
            if not source_dir.is_dir():
                continue
            for source_file in source_dir.glob("*.csv"):
                destination = combined_metrics / subfolder / source_file.name
                shutil.copy2(source_file, destination)

    if not frames:
        logging.warning("No completed scenario summaries were found to combine.")
        return None

    combined_csv = combined_metrics / "all_metrics_long.csv"
    pd.concat(frames, ignore_index=True, sort=False).to_csv(
        combined_csv, index=False
    )

    logging.info(
        "Combined replication-level results saved: %s (scenarios: %s)",
        combined_csv,
        included_scenarios,
    )

    make_figures(combined_dir, combined_dir / "figures")
    return combined_csv


# ============================================================
# 9. MAIN
# ============================================================

def main() -> None:
    config = build_config()
    validate_project_paths()

    # Check the tuning script settings, then make sure complete tuning results
    # exist (tune_all is run automatically only if they are missing/unfinished).
    validate_tuning_script_replications(config["replications"])
    ensure_tuning_available(config)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )

    logging.info("=" * 72)
    logging.info("CATE PROPENSITY-SCORE MISSPECIFICATION STUDY")
    logging.info("=" * 72)
    logging.info("Scenarios: %s", config["scenarios"])
    logging.info("Structures: %s", config["structures"])
    logging.info("Settings: %s", config["settings"])
    logging.info("Sample sizes: %s", config["sample_sizes"])
    logging.info("Replications per cell: %s", config["replications"])
    logging.info("Base seed: %s", config["base_seed"])
    logging.info("Noise SD: %s", config["noise_sd"])
    logging.info("Workers: %s", config["n_jobs"])
    logging.info(
        "Tuning results: %s",
        Path(config["tuning_directory"]),
    )

    for scenario_id in config["scenarios"]:
        scenario_name = SCENARIO_FOLDERS[scenario_id]
        folders = create_scenario_directories(scenario_name)
        configure_logging(folders["logs"])

        logging.info("")
        logging.info("#" * 72)
        logging.info("STARTING SCENARIO: %s (%s)", scenario_name, scenario_id)
        logging.info("#" * 72)

        scenario_config = {
            **config,
            "scenarios": [scenario_id],
            "resolved_scenario": scenario_name,
            "scenario_output": str(folders["root"]),
        }
        save_config(scenario_config, folders["config"])

        try:
            from simulation.run_details import record_run_details
            record_run_details(folders["config"], scenario_config)
        except Exception:
            logging.exception("Run-details recording failed; continuing.")

        started = time.time()
        try:
            # Each scenario starts with the same BASE_SEED and identical
            # design order. The runner verifies dataset and split fingerprints
            # against tune_all.py's saved tuning/split records.
            run_one_scenario(
                config=scenario_config,
                scenario_id=scenario_id,
                scenario_root=folders["root"],
            )

            summary_csv = verify_scenario_outputs(folders["root"])
            make_figures(folders["root"], folders["figures"])

            elapsed_minutes = (time.time() - started) / 60
            logging.info(
                "SCENARIO COMPLETED: %s; elapsed=%.1f minutes; CSV=%s",
                scenario_name,
                elapsed_minutes,
                summary_csv,
            )
        except Exception:
            logging.exception("SCENARIO FAILED: %s", scenario_name)
            raise

    combined_csv = combine_scenario_results()
    logging.info("Combined CSV: %s", combined_csv)

    logging.info("=" * 72)
    logging.info("ALL SELECTED SCENARIOS COMPLETED")
    logging.info("=" * 72)


if __name__ == "__main__":
    main()
