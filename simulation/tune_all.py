"""
simulation/tune_all.py

Tune the Random Forest grid separately for EVERY Monte Carlo replication and
save, for each dataset, everything the main run needs:

    * the best forest settings (trees, min_samples_leaf, max_features),
    * the seeds (base seed, fit_seed, split_seed),
    * the 80/20 train/test split (the test row numbers are SAVED),
    * fingerprints of the data and of the split (to check the main run later),
    * how long each replication and each cell took.

All run settings are in the USER CONFIGURATION section below.
Run from the project root:   python -m simulation.tune_all

Relation to other scripts
-------------------------
    simulation/run_monte_carlo.py   generate_cell_datasets(), prepare_covariates(),
                                    OUTCOME_COLUMNS  (imported, not re-implemented)
    simulation/tuning.py            DEFAULT_GRID (the 36 candidate settings)
    simulation/split.py             make_split(): the ONE stratified 80/20 split,
                                    split_fingerprint(): hash of the test rows
    main run (next step)            reads the files written here

IMPORTANT
---------
The datasets are produced by ONE generator, np.random.default_rng(BASE_SEED),
drawn cell after cell in a fixed order. The main run must use the SAME seed,
cell order and N_REPLICATIONS, otherwise its datasets differ from the ones
tuned here (the data_sha256 column is how you check this).
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# STANDARD PYTHON LIBRARY IMPORTS
# ---------------------------------------------------------------------------
import hashlib                  # SHA-256 fingerprints of the generated data.
import json                     # Reads/writes the run-configuration JSON file.
import os                       # File replacement, CPU count.
import platform                 # Python version for the results log.
import socket                   # Computer name for the results log.
import sys                      # Adds the project root to the import path.
import time                     # Measures tuning and cell run times.
from datetime import datetime, timezone   # UTC timestamps.
from itertools import product   # Iterates over structure / setting / size cells.
from pathlib import Path        # Builds file and folder paths safely.

# ---------------------------------------------------------------------------
# THIRD-PARTY LIBRARY IMPORTS
# ---------------------------------------------------------------------------
import numpy as np               # Arrays and the random-number generator.
import pandas as pd              # CV tables, CSV and Excel output.
import sklearn                   # Version number for the results log.
from sklearn.ensemble import RandomForestRegressor  # The forest being tuned.
from sklearn.model_selection import (
    GridSearchCV,                # Scores every parameter combination by CV.
    KFold,                       # Shuffled cross-validation folds.
    ParameterGrid,               # Counts the combinations in DEFAULT_GRID.
)

# ---------------------------------------------------------------------------
# PROJECT-SPECIFIC IMPORTS
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from simulation.run_monte_carlo import (      # same data and covariates as the main study
    OUTCOME_COLUMNS,
    generate_cell_datasets,
    prepare_covariates,
)
from simulation.tuning import DEFAULT_GRID    # edit the grid in simulation/tuning.py
from simulation.split import (                # the ONE shared 80/20 split
    TEST_SIZE,
    make_split,
    split_fingerprint,
)


# =============================================================================
# 1. USER CONFIGURATION — CHANGE THE SETTINGS IN THIS SECTION ONLY
# =============================================================================

# --------------------------- Monte Carlo design -----------------------------
STRUCTURES = ["independent", "correlated"]  # Covariate structures to simulate.
SETTINGS = ["S2"]                           # Outcome-generating settings.
SAMPLE_SIZES = [500, 2500, 5000]            # Total sample size in each dataset.

# --------------------------- Simulation control -----------------------------
NOISE_SD = 1.0       # Standard deviation of the outcome error term.
BASE_SEED = 42       # Must match the main Monte Carlo run's seed and RNG order.
N_REPLICATIONS = 1000  # Datasets per design cell. USE 1000 FOR THE FINAL RUN, and
                     # the same number in the main run (the data stream depends on it).

# ------------------------ Which cells THIS computer tunes -------------------
# None = tune every cell. To share the work between computers, list the cells
# this computer should tune as (structure, setting, n), for example
#     CELLS_TO_RUN = [("independent", "S2", 500), ("independent", "S2", 2500)]
# The datasets of the skipped cells are still generated (fast) so that the
# random stream stays in order; they are just not tuned. Copy the result
# folders of all computers into one place afterwards.
CELLS_TO_RUN = None

# ------------------------ Random Forest / computing -------------------------
CV_FOLDS = 5         # Number of cross-validation folds used by GridSearchCV.
N_JOBS = -1          # Parallel workers for GridSearchCV (-1 = all cores).
                     # Each forest uses 1 core, so memory stays modest. Lower it
                     # (for example 2) if the computer runs out of memory.

# ------------------------------- Output --------------------------------------
OUTPUT_DIR = PROJECT_ROOT / "results" / f"tuning_reps{N_REPLICATIONS}"
CONFIG_PATH = OUTPUT_DIR / "tuning_config.json"     # derived from OUTPUT_DIR
TIMING_PATH = OUTPUT_DIR / "tuning_timing.csv"      # one row per cell and session
SUMMARY_XLSX = OUTPUT_DIR / "tuning_summary.xlsx"   # Excel summary for supervisors
# =============================================================================


ALL_COLUMNS = [
    "dataset", "structure", "setting", "n", "replication", "seed",
    "n_train", "n_test", "n_estimators", "min_samples_leaf",
    "max_features", "cv_mse_mean", "cv_mse_sd",
    *[f"fold{i}_mse" for i in range(1, CV_FOLDS + 1)],
    "rank", "fit_seconds",
]

SELECTED_COLUMNS = [
    "dataset", "structure", "setting", "n", "replication",
    "base_seed", "fit_seed", "split_seed",
    "n_train", "n_test", "n_estimators", "min_samples_leaf",
    "max_features", "best_cv_mse", "n_combinations",
    "tuning_seconds", "replication_seconds",
    "start_time", "end_time", "computer", "cores",
    "data_sha256", "split_sha256",
    "python", "numpy", "pandas", "sklearn",
]

# One row per dataset: the saved split (test row numbers, space separated).
SPLIT_COLUMNS = [
    "dataset", "structure", "setting", "n", "replication",
    "fit_seed", "split_seed", "n_train", "n_test", "split_sha256", "test_rows",
]

TIMING_COLUMNS = [
    "structure", "setting", "n", "replications_this_session",
    "cell_seconds", "mean_seconds_per_replication",
    "computer", "cores", "finished_at",
]


# FUNCTION: cell_name
# Purpose: short folder/file label for a structure, setting and sample size.
def cell_name(structure: str, setting: str, n: int) -> str:
    return f"{structure}_{setting}_{n}"


# FUNCTION: dataset_name
# Purpose: unique readable ID for one Monte Carlo dataset/replication.
def dataset_name(structure: str, setting: str, n: int, rep: int) -> str:
    return f"{structure}_{setting}_n{n}_rep{rep:04d}"


# FUNCTION: utc_now
# Purpose: UTC timestamp for the tuning log.
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# FUNCTION: fmt_time
# Purpose: turn seconds into "1 h 05 min 07 s" for the progress lines.
def fmt_time(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes:02d} min {secs:02d} s"
    if minutes:
        return f"{minutes} min {secs:02d} s"
    return f"{secs} s"


# FUNCTION: data_fingerprint
# Purpose: reproducible hash of X, treatment A and outcome Y. The main run
# recomputes it to check that it regenerated exactly the same dataset.
def data_fingerprint(X, A, Y) -> str:
    h = hashlib.sha256()
    for arr in (np.asarray(X), np.asarray(A), np.asarray(Y)):
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


# FUNCTION: load_or_create_config
# Purpose: saves the settings of this run, or checks that an existing
# configuration is identical before allowing a resumed run.
def load_or_create_config() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    expected = {
        "base_seed": BASE_SEED,
        "structures": STRUCTURES,
        "settings": SETTINGS,
        "sample_sizes": SAMPLE_SIZES,
        "n_replications": N_REPLICATIONS,
        "noise_sd": NOISE_SD,
        "test_size": TEST_SIZE,
        "split": "stratified on treatment, simulation/split.py make_split",
        "cv_folds": CV_FOLDS,
        "grid": {k: list(v) for k, v in DEFAULT_GRID.items()},
        "selection_rule": "lowest mean CV-MSE; exact ties resolved by grid order",
    }
    if CONFIG_PATH.exists():
        old = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if old != expected:
            raise RuntimeError(
                f"{CONFIG_PATH} does not match this run's configuration. "
                "Do not resume with changed settings; back up the old results "
                "and use a separate output directory."
            )
    else:
        tmp = CONFIG_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(expected, indent=2), encoding="utf-8")
        os.replace(tmp, CONFIG_PATH)


# FUNCTION: read_csv_or_empty
# Purpose: reads a CSV, or returns an empty table with the expected columns.
def read_csv_or_empty(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    return pd.read_csv(path)


# FUNCTION: append_rows
# Purpose: appends rows to a CSV; writes the header only for a new file.
def append_rows(path: Path, frame: pd.DataFrame, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = frame.reindex(columns=columns)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


# FUNCTION: clean_incomplete_rows
# Purpose: makes interrupted runs resumable. A replication is complete only
# when its selected row exists AND all its grid rows AND its split row exist.
def clean_incomplete_rows(all_path: Path, selected_path: Path,
                          split_path: Path) -> set[int]:
    selected = read_csv_or_empty(selected_path, SELECTED_COLUMNS)
    finished = set(selected["replication"].astype(int)) if not selected.empty else set()

    all_df = read_csv_or_empty(all_path, ALL_COLUMNS)
    split_df = read_csv_or_empty(split_path, SPLIT_COLUMNS)

    expected = len(list(ParameterGrid(DEFAULT_GRID)))
    counts = (all_df.groupby("replication").size().to_dict()
              if not all_df.empty else {})
    split_reps = (set(split_df["replication"].astype(int))
                  if not split_df.empty else set())
    invalid = {r for r in finished
               if counts.get(r, 0) != expected or r not in split_reps}
    finished -= invalid

    # Keep only complete replications in all three files.
    for path, frame, columns in (
        (all_path, all_df, ALL_COLUMNS),
        (selected_path, selected, SELECTED_COLUMNS),
        (split_path, split_df, SPLIT_COLUMNS),
    ):
        if not frame.empty:
            frame = frame[frame["replication"].astype(int).isin(finished)]
            frame.to_csv(path, index=False)
    return finished


# FUNCTION: make_training_features
# Purpose: builds the forest's feature matrix from the outcome covariates plus
# treatment A (same inputs as simulation/tuning.py), and returns it with Y.
def make_training_features(generated):
    X = prepare_covariates(generated["X"])
    features = np.column_stack([
        np.asarray(X[OUTCOME_COLUMNS], dtype=float),
        np.asarray(generated["A"], dtype=float).reshape(-1),
    ])
    Y = np.asarray(generated["Y"], dtype=float).reshape(-1)
    return features, Y


# FUNCTION: tune_one_dataset
# Purpose: splits one dataset 80/20 (stratified), tunes the forest by CV on the
# 80% training part only, and returns (all-combination rows, selected row,
# split row). The 20% test part is never used here; its row numbers are saved
# so the main run uses exactly the same test people.
def tune_one_dataset(generated, structure, setting, n, replication):
    rep_start = time.perf_counter()
    features, Y = make_training_features(generated)
    fit_seed = int(generated["fit_seed"])
    D = np.asarray(generated["A"]).reshape(-1)

    # STEP 1. The shared stratified split (simulation/split.py).
    train_idx, test_idx, split_seed = make_split(D, fit_seed)
    X_train, y_train = features[train_idx], Y[train_idx]
    n_train, n_test = len(train_idx), len(test_idx)

    # STEP 2. Grid search by CV on the training part only.
    # fit_seed seeds the forests and the CV folds (as in the main run).
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=fit_seed)
    grid = GridSearchCV(
        RandomForestRegressor(random_state=fit_seed, n_jobs=1),
        param_grid=DEFAULT_GRID,
        scoring="neg_mean_squared_error",
        cv=cv,
        n_jobs=N_JOBS,
        refit=False,
        return_train_score=False,
        error_score="raise",
    )
    start_clock = time.perf_counter()
    start_time = utc_now()
    grid.fit(X_train, y_train)
    end_time = utc_now()
    tuning_seconds = time.perf_counter() - start_clock

    # STEP 3. Table of every combination (sklearn gives NEGATIVE MSE: flip it).
    results = pd.DataFrame(grid.cv_results_["params"])
    results["cv_mse_mean"] = -np.asarray(grid.cv_results_["mean_test_score"])
    results["cv_mse_sd"] = np.asarray(grid.cv_results_["std_test_score"])
    for fold in range(CV_FOLDS):
        results[f"fold{fold + 1}_mse"] = -np.asarray(
            grid.cv_results_[f"split{fold}_test_score"]
        )
    results["rank"] = np.asarray(grid.cv_results_["rank_test_score"], dtype=int)
    results["fit_seconds"] = np.asarray(grid.cv_results_["mean_fit_time"]) * CV_FOLDS

    # STEP 4. Lowest mean CV-MSE wins; exact ties go to the earlier grid entry.
    winner = results.iloc[int(np.argmin(results["cv_mse_mean"].to_numpy()))]

    # STEP 5. Records: grid rows, selected row, split row.
    name = dataset_name(structure, setting, n, replication)
    common = {
        "dataset": name, "structure": structure, "setting": setting,
        "n": int(n), "replication": int(replication),
        "n_train": n_train, "n_test": n_test,
    }
    all_rows = results.copy()
    for key, value in {**common, "seed": fit_seed}.items():
        all_rows[key] = value
    all_rows = all_rows.reindex(columns=ALL_COLUMNS)

    split_sha = split_fingerprint(test_idx)
    selected_row = {
        **common,
        "base_seed": BASE_SEED, "fit_seed": fit_seed, "split_seed": split_seed,
        "n_estimators": int(winner["n_estimators"]),
        "min_samples_leaf": int(winner["min_samples_leaf"]),
        "max_features": float(winner["max_features"]),
        "best_cv_mse": float(winner["cv_mse_mean"]),
        "n_combinations": len(results),
        "tuning_seconds": float(tuning_seconds),
        "replication_seconds": float(time.perf_counter() - rep_start),
        "start_time": start_time, "end_time": end_time,
        "computer": socket.gethostname(), "cores": os.cpu_count(),
        "data_sha256": data_fingerprint(generated["X"], generated["A"], generated["Y"]),
        "split_sha256": split_sha,
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "sklearn": sklearn.__version__,
    }
    split_row = {
        **{k: common[k] for k in ("dataset", "structure", "setting", "n", "replication")},
        "fit_seed": fit_seed, "split_seed": split_seed,
        "n_train": n_train, "n_test": n_test, "split_sha256": split_sha,
        "test_rows": " ".join(str(int(i)) for i in test_idx),
    }
    return (
        all_rows,
        pd.DataFrame([selected_row], columns=SELECTED_COLUMNS),
        pd.DataFrame([split_row], columns=SPLIT_COLUMNS),
    )


# FUNCTION: write_summary_excel
# Purpose: one Excel file for the supervisors: every selected row (with seeds),
# the timing of each cell, and how often each setting was chosen.
def write_summary_excel() -> None:
    selected = [
        read_csv_or_empty(p, SELECTED_COLUMNS)
        for p in sorted(OUTPUT_DIR.glob("*/*_selected.csv"))
    ]
    selected = [s for s in selected if not s.empty]
    if not selected:
        return
    selected = pd.concat(selected, ignore_index=True)

    keys = ["structure", "setting", "n", "n_estimators", "min_samples_leaf", "max_features"]
    chosen = (
        selected.groupby(keys).size().rename("datasets_choosing_it").reset_index()
        .sort_values(["structure", "setting", "n", "datasets_choosing_it"],
                     ascending=[True, True, True, False])
    )
    cell_time = (
        selected.groupby(["structure", "setting", "n"])
        .agg(replications=("replication", "count"),
             total_tuning_hours=("replication_seconds", lambda s: s.sum() / 3600),
             mean_seconds_per_replication=("replication_seconds", "mean"))
        .reset_index()
    )
    timing = read_csv_or_empty(TIMING_PATH, TIMING_COLUMNS)

    with pd.ExcelWriter(SUMMARY_XLSX) as writer:
        selected.to_excel(writer, sheet_name="selected_per_dataset", index=False)
        chosen.to_excel(writer, sheet_name="settings_chosen", index=False)
        cell_time.to_excel(writer, sheet_name="time_per_cell", index=False)
        timing.to_excel(writer, sheet_name="timing_log", index=False)


# FUNCTION: main
# Purpose: command-line entry point. Loops over the design cells and the
# replications, tunes each dataset, saves results, and reports the time taken.
def main():
    load_or_create_config()
    grid_size = len(list(ParameterGrid(DEFAULT_GRID)))
    all_cells = list(product(STRUCTURES, SETTINGS, SAMPLE_SIZES))
    wanted = None if CELLS_TO_RUN is None else {tuple(c) for c in CELLS_TO_RUN}
    cells_to_tune = [c for c in all_cells if wanted is None or c in wanted]

    print("=" * 72, flush=True)
    print("PER-REPLICATION RANDOM FOREST TUNING", flush=True)
    print(f"Seed: {BASE_SEED} | Replications per cell: {N_REPLICATIONS}", flush=True)
    print(f"Grid combinations: {grid_size} | CV folds: {CV_FOLDS}", flush=True)
    print(f"Train/test split: {1 - TEST_SIZE:.0%}/{TEST_SIZE:.0%} (stratified) | "
          f"n_jobs: {N_JOBS}", flush=True)
    print(f"Cells to tune on this computer: {len(cells_to_tune)} of {len(all_cells)}",
          flush=True)
    print(f"Output: {OUTPUT_DIR}", flush=True)
    print("=" * 72, flush=True)

    # One generator for the whole ordered sequence (must match the main run).
    rng = np.random.default_rng(BASE_SEED)
    session_start = time.perf_counter()
    tuned_cells = 0

    for cell_no, (structure, setting, n) in enumerate(all_cells, start=1):
        # The datasets are ALWAYS generated so the random stream advances
        # identically, even for cells this computer does not tune.
        datasets = generate_cell_datasets(
            rng, structure, setting, n, N_REPLICATIONS, NOISE_SD
        )
        if (structure, setting, n) not in cells_to_tune:
            print(f"\n[{cell_no}/{len(all_cells)}] {structure}, {setting}, n={n}: "
                  "skipped (not in CELLS_TO_RUN)", flush=True)
            continue

        label = cell_name(structure, setting, n)
        folder = OUTPUT_DIR / label
        folder.mkdir(parents=True, exist_ok=True)
        all_path = folder / f"{label}_all_combinations.csv"
        selected_path = folder / f"{label}_selected.csv"
        split_path = folder / f"{label}_test_rows.csv"

        finished = clean_incomplete_rows(all_path, selected_path, split_path)
        todo = [r for r in range(1, N_REPLICATIONS + 1) if r not in finished]
        print(f"\n[{cell_no}/{len(all_cells)}] {structure}, {setting}, n={n}; "
              f"already complete: {len(finished)}/{N_REPLICATIONS}", flush=True)

        cell_start = time.perf_counter()
        done_now = 0
        for rep, generated in enumerate(datasets, start=1):
            if rep in finished:
                continue
            all_rows, selected_row, split_row = tune_one_dataset(
                generated, structure, setting, n, rep
            )
            # Grid rows and the split row first; the selected row is the commit mark.
            append_rows(all_path, all_rows, ALL_COLUMNS)
            append_rows(split_path, split_row, SPLIT_COLUMNS)
            append_rows(selected_path, selected_row, SELECTED_COLUMNS)

            done_now += 1
            elapsed = time.perf_counter() - cell_start
            mean_rep = elapsed / done_now
            left = mean_rep * (len(todo) - done_now)
            rs = selected_row.iloc[0]
            print(
                f"[{label}] replication {rep}/{N_REPLICATIONS} saved | "
                f"this one {rs['replication_seconds']:.1f}s | "
                f"best: trees={int(rs['n_estimators'])}, leaf={int(rs['min_samples_leaf'])}, "
                f"max_features={rs['max_features']} | "
                f"cell elapsed {fmt_time(elapsed)} | time left ~ {fmt_time(left)}",
                flush=True,
            )

        cell_seconds = time.perf_counter() - cell_start

        # Integrity check after each cell.
        all_df = read_csv_or_empty(all_path, ALL_COLUMNS)
        selected_df = read_csv_or_empty(selected_path, SELECTED_COLUMNS)
        split_df = read_csv_or_empty(split_path, SPLIT_COLUMNS)
        expected_all = N_REPLICATIONS * grid_size
        if (len(all_df) != expected_all or len(selected_df) != N_REPLICATIONS
                or len(split_df) != N_REPLICATIONS):
            raise RuntimeError(
                f"Integrity check failed for {label}: {len(all_df)} grid rows "
                f"(expected {expected_all}), {len(selected_df)} selected rows and "
                f"{len(split_df)} split rows (expected {N_REPLICATIONS})."
            )
        if selected_df["replication"].duplicated().any():
            raise RuntimeError(f"Duplicate selected replications in {selected_path}")

        # Timing log (one row per cell and session) and the Excel summary.
        append_rows(
            TIMING_PATH,
            pd.DataFrame([{
                "structure": structure, "setting": setting, "n": int(n),
                "replications_this_session": done_now,
                "cell_seconds": cell_seconds,
                "mean_seconds_per_replication": (cell_seconds / done_now) if done_now else np.nan,
                "computer": socket.gethostname(), "cores": os.cpu_count(),
                "finished_at": utc_now(),
            }]),
            TIMING_COLUMNS,
        )
        write_summary_excel()
        tuned_cells += 1
        print(f"[{label}] COMPLETE. Cell time: {fmt_time(cell_seconds)}"
              + (f" ({cell_seconds / done_now:.1f} s per replication)" if done_now else ""),
              flush=True)

    session_seconds = time.perf_counter() - session_start
    print("\nAll tuning groups completed.", flush=True)
    print(f"Cells tuned this session: {tuned_cells} | "
          f"total time this session: {fmt_time(session_seconds)}", flush=True)
    print(f"Results: {OUTPUT_DIR}", flush=True)
    print(f"Excel summary: {SUMMARY_XLSX}", flush=True)


if __name__ == "__main__":
    main()


# INTEGRATION NOTES
# -----------------
# 1. The 80/20 split is made HERE (simulation/split.py) and the test row numbers
#    are saved in <cell>_test_rows.csv. The main run reads them; it does not
#    recompute the split.
# 2. The same dataset sequence is guaranteed only if the main run uses one
#    np.random.default_rng(42), calls generate_cell_datasets in this exact order
#    (all structures, settings, sample sizes in the order listed above) and the
#    same N_REPLICATIONS per cell. Compare data_sha256 with the main run.
# 3. This script tunes the outcome-forest criterion (CV-MSE for Y), not CATE
#    prediction error. The grid is DEFAULT_GRID in simulation/tuning.py.
# 4. N_JOBS controls GridSearchCV parallelism; each forest uses n_jobs=1.
