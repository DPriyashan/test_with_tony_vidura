"""
simulation/pilot_tuning.py  --  PILOT SIMULATION TO CHOOSE THE FOREST SETTINGS
==============================================================================

WHERE TO SAVE
    <project>/simulation/pilot_tuning.py

PURPOSE
    Choose the random-forest settings ONCE, in a separate pilot simulation, and
    then fix them for the main run (instead of tuning inside every replication).

    For every design cell (covariate structure x outcome setting x sample size):
      1. Generate PILOT_REPLICATIONS datasets with a pilot seed that is
         DIFFERENT from the main run's seed, so the pilot data never appears in
         the main experiment.
      2. On each dataset, score every combination in tuning.DEFAULT_GRID with
         5-fold cross-validation (criterion: cross-validated MSE of Y from the
         outcome covariates and the treatment; the same criterion as
         tuning.tune_forest).
      3. Over the pilot replications, average the cross-validated MSE of each
         combination.
      4. SELECTION RULE: the combination with the lowest average CV MSE wins.
         Ties (within TIE_TOLERANCE of the best) go to the simpler forest: fewer
         trees, then the larger min_samples_leaf, then the smaller max_features.
      5. Save the winners to results/pilot_tuning/tuned_settings.json.

HOW TO USE
    1. python -m simulation.pilot_tuning
    2. In simulation/run_monte_carlo.py set
           TUNE_HYPERPARAMETERS = False
           USE_PILOT_SETTINGS   = True
    3. Run main.py as usual. Every replication now reads its cell's settings
       from tuned_settings.json and skips the tuning.

CONNECTIONS
    imports  simulation/run_monte_carlo.py   (generate_cell_datasets,
             prepare_covariates, OUTCOME_COLUMNS)
             simulation/tuning.py            (DEFAULT_GRID, CV_FOLDS, N_ESTIMATORS)
    writes   results/pilot_tuning/tuned_settings.json   (read by run_monte_carlo.py)
             results/pilot_tuning/pilot_scores.csv      (every combination, every cell)
             results/pilot_tuning/pilot_winners.csv     (how often each combination won)

DOES NOT
    look at the true CATE, depend on the propensity-score scenario (the outcome
    forest does not use the PS), or touch the main run's random stream.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Automatically identify the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Add project root to Python's module search path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ----------------------------------------------------------------------------
# IMPORTS
# ----------------------------------------------------------------------------
import json                         # write tuned_settings.json
import time                         # report how long the pilot took
from itertools import product       # loop over structure x setting x sample size

import numpy as np                  # arrays and the random generator
import pandas as pd                 # tables of scores and summaries
from sklearn.ensemble import RandomForestRegressor      # model being scored
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    ParameterGrid,
)  # grid search + CV folds

# Reused from the main study so the pilot data are generated in exactly the same
# way (same covariates, same outcome equations, same noise).
from simulation.run_monte_carlo import (
    OUTCOME_COLUMNS,                # outcome covariates X1-X5, X8-X12
    generate_cell_datasets,         # makes the datasets for one design cell
    prepare_covariates,             # cleans the covariate table
)
from simulation.tuning import CV_FOLDS, DEFAULT_GRID, N_ESTIMATORS

# ----------------------------------------------------------------------------
# SETTINGS (keep STRUCTURES, SETTINGS, SAMPLE_SIZES, NOISE_SD equal to main.py)
# ----------------------------------------------------------------------------
STRUCTURES = ["independent", "correlated"]   # covariate structures
SETTINGS = ["S2"]                            # outcome setting (thesis uses S2 only)
SAMPLE_SIZES = [500, 2500, 5000]             # n values
NOISE_SD = 1.0                               # noise level of the outcomes

PILOT_REPLICATIONS = 20      # datasets per cell (20 to 50 is typical)
PILOT_SEED = 2026            # must differ from the main run's BASE_SEED (42)
TIE_TOLERANCE = 0.01         # settings within 1% of the best error count as tied

# Where the results are written (results/pilot_tuning/ in the project root).
OUTPUT_DIR = PROJECT_ROOT / "results" / "pilot_tuning"


def cell_key(structure, setting, n):
    """Name of one design cell, e.g. 'correlated_S2_2500'.

    Purpose: the same name is the key in tuned_settings.json and is rebuilt by
    run_monte_carlo.load_pilot_settings(), so the two always match.
    """
    return f"{structure}_{setting}_{int(n)}"


def score_one_dataset(generated):
    """Score every grid combination on ONE pilot dataset.

    Returns a table with one row per combination: its settings and its
    5-fold cross-validated MSE (smaller = better).
    """
    # STEP 1. Rebuild the exact inputs the outcome forest sees in the main run:
    # outcome covariates (X1-X5, X8-X12) plus the treatment.
    # Purpose: tune on the same model the estimators actually use.
    X = prepare_covariates(generated["X"])
    features = np.column_stack([
        np.asarray(X[OUTCOME_COLUMNS], dtype=float),
        np.asarray(generated["A"], dtype=float).reshape(-1),
    ])
    Y = np.asarray(generated["Y"], dtype=float).reshape(-1)

    # The dataset's own seed makes the fold split reproducible.
    seed = int(generated["fit_seed"])

    # STEP 2. Set up the grid search (same setup as tuning.tune_forest).
    # refit=False: we only want the scores of every combination.
    search = GridSearchCV(
        RandomForestRegressor(
            n_estimators=N_ESTIMATORS, random_state=seed, n_jobs=1
        ),
        param_grid=DEFAULT_GRID,
        scoring="neg_mean_squared_error",
        cv=KFold(n_splits=CV_FOLDS, shuffle=True, random_state=seed),
        n_jobs=1,
        refit=False,
    )

    # STEP 3. Fit: scores all 36 combinations with 5-fold cross-validation.
    search.fit(features, Y)

    # STEP 4. Collect the results. sklearn reports the NEGATIVE MSE, so the sign
    # is flipped back to get an ordinary error.
    table = pd.DataFrame(search.cv_results_["params"])
    table["cv_mse"] = -np.asarray(search.cv_results_["mean_test_score"])
    return table


def choose_winner(summary):
    """Pick the winning combination from the averaged scores of one cell.

    Rule: lowest mean CV error. If other combinations are within TIE_TOLERANCE
    of it, take the simplest one (fewest trees, then largest min_samples_leaf,
    then smallest max_features). Purpose: avoid paying for a bigger forest when
    it gains almost nothing.
    """
    # STEP 1. Best (lowest) average error in the cell.
    best = summary["mean_cv_mse"].min()

    # STEP 2. Keep every combination within the tolerance of the best.
    close = summary[summary["mean_cv_mse"] <= best * (1 + TIE_TOLERANCE)]

    # STEP 3. Order the near-ties from simplest to most complex; take the first.
    close = close.sort_values(
        ["n_estimators", "min_samples_leaf", "max_features"],
        ascending=[True, False, True],
    )
    return close.iloc[0]


def main():
    """Run the pilot for every design cell and save the results."""

    # STEP 1. Prepare output folder, result containers, and timer.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    keys = list(DEFAULT_GRID)
    all_scores, winners_rows, tuned = [], [], {}
    started = time.perf_counter()

    total_cells = len(STRUCTURES) * len(SETTINGS) * len(SAMPLE_SIZES)
    total_datasets = total_cells * PILOT_REPLICATIONS
    grid_size = len(list(ParameterGrid(DEFAULT_GRID)))
    total_fits = total_datasets * grid_size * CV_FOLDS

    print("=" * 75, flush=True)
    print("PILOT HYPERPARAMETER TUNING STARTED", flush=True)
    print(f"Project root       : {PROJECT_ROOT}", flush=True)
    print(f"Output directory   : {OUTPUT_DIR}", flush=True)
    print(f"Design cells       : {total_cells}", flush=True)
    print(f"Pilot replications : {PILOT_REPLICATIONS} per cell", flush=True)
    print(f"Total datasets     : {total_datasets}", flush=True)
    print(f"Pilot seed         : {PILOT_SEED}", flush=True)
    print(f"CV folds           : {CV_FOLDS}", flush=True)
    print(f"Parameter combos   : {grid_size}", flush=True)
    print(f"Approx. model fits : {total_fits:,}", flush=True)
    print("=" * 75, flush=True)

    # STEP 2. Loop over all design cells.
    cell_number = 0
    for structure, setting, n in product(STRUCTURES, SETTINGS, SAMPLE_SIZES):
        cell_number += 1
        current_cell = cell_key(structure, setting, n)
        cell_started = time.perf_counter()

        print("\n" + "-" * 75, flush=True)
        print(
            f"CELL {cell_number}/{total_cells} STARTED: "
            f"{current_cell}",
            flush=True,
        )
        print("-" * 75, flush=True)

        # STEP 2a. Generate pilot datasets using a separate pilot RNG.
        print(
            f"[{current_cell}] Generating {PILOT_REPLICATIONS} datasets...",
            flush=True,
        )
        generation_started = time.perf_counter()

        rng = np.random.default_rng(
            [PILOT_SEED, SAMPLE_SIZES.index(n), STRUCTURES.index(structure)]
        )
        datasets = generate_cell_datasets(
            rng, structure, setting, n, PILOT_REPLICATIONS, NOISE_SD
        )

        generation_time = time.perf_counter() - generation_started
        print(
            f"[{current_cell}] Dataset generation completed "
            f"in {generation_time:.1f} seconds.",
            flush=True,
        )

        # STEP 2b. Score all parameter combinations on each pilot dataset.
        per_rep = []
        for r, generated in enumerate(datasets, start=1):
            rep_started = time.perf_counter()

            print(
                f"[{current_cell}] Replication "
                f"{r}/{PILOT_REPLICATIONS} STARTED "
                f"(n={n}; {grid_size} combinations x {CV_FOLDS} folds).",
                flush=True,
            )

            scores = score_one_dataset(generated)
            scores["replication"] = r
            per_rep.append(scores)

            rep_time = time.perf_counter() - rep_started
            elapsed_minutes = (time.perf_counter() - started) / 60

            print(
                f"[{current_cell}] Replication "
                f"{r}/{PILOT_REPLICATIONS} COMPLETED "
                f"in {rep_time:.1f} seconds "
                f"(total elapsed: {elapsed_minutes:.1f} min).",
                flush=True,
            )

        # Combine replication-level scores for this cell.
        scores = pd.concat(per_rep, ignore_index=True)
        scores.insert(0, "cell", current_cell)
        all_scores.append(scores)

        # STEP 2c. Count how often each combination had the lowest MSE.
        winners = scores.loc[scores.groupby("replication")["cv_mse"].idxmin()]
        wins = winners.groupby(keys).size().rename("wins")

        # STEP 2d. Average CV MSE across pilot datasets.
        summary = (
            scores.groupby(keys)["cv_mse"]
            .agg(mean_cv_mse="mean", sd_cv_mse="std")
            .join(wins)
            .fillna({"wins": 0})
            .reset_index()
            .sort_values("mean_cv_mse")
        )
        summary["wins"] = summary["wins"].astype(int)
        summary.insert(0, "cell", current_cell)
        winners_rows.append(summary)

        # STEP 2e. Select and store the winning settings for this cell.
        chosen = choose_winner(summary)
        tuned[current_cell] = {
            "n_estimators": int(chosen.get("n_estimators", N_ESTIMATORS)),
            "min_samples_leaf": int(chosen["min_samples_leaf"]),
            "max_features": float(chosen["max_features"]),
        }

        cell_time = (time.perf_counter() - cell_started) / 60
        print(
            f"\n[{current_cell}] CELL COMPLETED.",
            flush=True,
        )
        print(
            f"Selected settings: "
            f"trees={tuned[current_cell]['n_estimators']}, "
            f"min_samples_leaf={tuned[current_cell]['min_samples_leaf']}, "
            f"max_features={tuned[current_cell]['max_features']}",
            flush=True,
        )
        print(
            f"Mean CV MSE: {chosen['mean_cv_mse']:.4f} | "
            f"Won {int(chosen['wins'])}/{PILOT_REPLICATIONS} replications",
            flush=True,
        )
        print(f"Cell time: {cell_time:.2f} minutes", flush=True)

    # STEP 3. Save detailed score tables.
    print("\nSaving pilot result files...", flush=True)

    pd.concat(all_scores, ignore_index=True).to_csv(
        OUTPUT_DIR / "pilot_scores.csv", index=False
    )
    pd.concat(winners_rows, ignore_index=True).to_csv(
        OUTPUT_DIR / "pilot_winners.csv", index=False
    )

    # STEP 4. Save selected settings for use by the main simulation.
    payload = {
        "meta": {
            "pilot_replications": PILOT_REPLICATIONS,
            "pilot_seed": PILOT_SEED,
            "cv_folds": CV_FOLDS,
            "grid": {k: list(v) for k, v in DEFAULT_GRID.items()},
            "selection_rule": (
                "lowest mean cross-validated MSE; near-ties "
                "(within TIE_TOLERANCE) go to the simpler forest"
            ),
            "tie_tolerance": TIE_TOLERANCE,
        },
        "settings": tuned,
    }

    (OUTPUT_DIR / "tuned_settings.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    # STEP 5. Report successful completion only after all files are saved.
    total_minutes = (time.perf_counter() - started) / 60

    print("\n" + "=" * 75, flush=True)
    print("PILOT HYPERPARAMETER TUNING COMPLETED SUCCESSFULLY", flush=True)
    print("=" * 75, flush=True)
    print(f"Design cells completed : {total_cells}", flush=True)
    print(f"Datasets processed    : {total_datasets}", flush=True)
    print(f"Total elapsed time    : {total_minutes:.2f} minutes", flush=True)
    print("\nSaved output files:", flush=True)
    print(f"  {OUTPUT_DIR / 'pilot_scores.csv'}", flush=True)
    print(f"  {OUTPUT_DIR / 'pilot_winners.csv'}", flush=True)
    print(f"  {OUTPUT_DIR / 'tuned_settings.json'}", flush=True)
    print("\nALL TASKS FINISHED.", flush=True)


# Run main() only when this file is run directly:  python -m simulation.pilot_tuning
if __name__ == "__main__":
    main()
