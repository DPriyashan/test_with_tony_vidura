"""
simulation/run_monte_carlo.py

Monte Carlo simulation for studying the impact of propensity-score
misspecification on CATE estimation.

Experimental dimensions
-----------------------
Covariate structures: independent, correlated
Outcome settings: S1, S2, S3, S4 (see generate_cate.py)
Sample sizes: 500, 2500, 5000
Propensity-score scenarios: defined in build_ps_scenarios.py
Estimators: AIPW, X-Learner, R-Learner, DR-Learner, Causal Forest, Double ML
Metrics: bias, mse, rmse, pehe

Only the propensity-score design matrix changes across
misspecification scenarios. The outcome / CATE models use X1-X5 and
X8-X12; treatment-only X6, X7 enter the propensity models only.

This runner uses the generate_replicate.py interface shared earlier:
    generate_replicate(
        scenario, n, rng, setting="S1", p=12, noise_sd=1.0
    )

The generator returns a dictionary.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning


# ============================================================
# PROJECT ROOT AND IMPORTS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SCENARIO_MODULE = PROJECT_ROOT / "misspecification" / "build_ps_scenarios.py"

if not SCENARIO_MODULE.is_file():
    raise FileNotFoundError(
        f"Scenario module not found:\n{SCENARIO_MODULE}"
    )

from misspecification.build_ps_scenarios import SCENARIO_DEFINITIONS
from estimators.causal_ml._ps_wrapper import MisspecifiedPropensityModel, OUTCOME_FEATURES as OUTCOME_COLUMNS

from simulation.generate_replicate import generate_replicate
from simulation.fit_estimators import fit_all_estimators
from simulation.tuning import tune_forest, FIXED_PARAMS, DEFAULT_GRID
from simulation.metrics import (
    compute_replicate_metrics,
    aggregate_replicate_metrics,
)


# ============================================================
# OUTPUT PATHS
# ============================================================

RESULTS_DIR = PROJECT_ROOT / "results" / "main_experiments"
SUMMARY_DIR = RESULTS_DIR / "summary"
RAW_DIR = RESULTS_DIR / "raw"

SUMMARY_CSV = SUMMARY_DIR / "all_metrics_long.csv"

SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

COVARIATE_SCENARIOS = ["independent", "correlated"]
OUTCOME_SETTINGS = ["S1", "S2", "S3", "S4"]
SAMPLE_SIZES = [500, 2500, 5000]

N_REPLICATES = 100
BASE_SEED = 42
N_JOBS = 2

# Replicate-level metrics are saved (small files); the boxplots need them.
SAVE_RAW_PER_REPLICATE = True

# CI coverage / width. 0 = off (fast). Set e.g. 50 to bootstrap the
# R- and DR-Learner intervals; only those two estimators get
# mean_coverage and mean_ci_width (the others have no CI method).
# Run time grows roughly in proportion to this number.
CI_BOOTSTRAP_SAMPLES = 0

# Confidence-interval coverage is OFF for the main study. It is planned as a
# separate, later run. True = Causal Forest and Double ML report their own
# confidence intervals (mean_coverage, mean_ci_width) for those two estimators.
CI_NATIVE = False
CI_ALPHA = 0.05

# Hyperparameter tuning inside EVERY replication (see simulation/tuning.py).
# True = grid search (5-fold CV) of min_samples_leaf and max_features for the
# forests, once per replication, shared by all six estimators.
# False = fixed values (min_samples_leaf 10, max_features 1.0).
TUNE_HYPERPARAMETERS = True

ESTIMATOR_NAMES = [
    "AIPW",
    "X-Learner",
    "R-Learner",
    "DR-Learner",
    "Causal Forest",
    "Double ML",
]

EXPECTED_ESTIMATORS = set(ESTIMATOR_NAMES)
EXPECTED_METRICS = {"bias", "abs_bias", "mse", "rmse", "pehe"}

# Use exact keys from SCENARIO_DEFINITIONS.
PILOT_SCENARIOS = [
    "S01",
    "S02",
    "S03",
]


# ============================================================
# REPRODUCIBLE SEEDS
# ============================================================

# ============================================================
# DATA SOURCE
# ============================================================
# "simulated" : (DEFAULT, the agreed method) draw a NEW dataset (X, D, Y) in every
#               replication from ONE global generator set once before the loops.
#               Sigma, the PS coefficients and the outcome model stay fixed.
# "saved"     : reuse the fixed datasets saved by generate_datasets_by_n.py
#               in every replication (not a standard Monte Carlo).
DATA_MODE = "simulated"
SAVED_DATASET_DIR = PROJECT_ROOT / "Data Generation" / "generated_datasets"


def load_saved_dataset(structure, setting, n):
    """
    Load the fixed dataset saved by generate_datasets_by_n.py and return it in
    the same dictionary format as generate_replicate.
    """
    path = SAVED_DATASET_DIR / f"dataset_{structure}_{setting}_n{int(n)}.csv"

    if not path.is_file():
        raise FileNotFoundError(
            f"Saved dataset not found: {path}\n"
            "Run generate_datasets_by_n.py first."
        )

    df = pd.read_csv(path)

    covariate_cols = [f"X{i}" for i in range(1, 13)]
    needed = covariate_cols + ["D", "Y", "CATE_true"]
    missing = [c for c in needed if c not in df.columns]

    if missing:
        raise ValueError(f"{path.name} is missing columns: {missing}")

    if len(df) != int(n):
        raise ValueError(f"{path.name} has {len(df)} rows; expected {n}.")

    return {
        "X": df[covariate_cols].copy(),
        "A": df["D"].to_numpy(dtype=int),
        "Y": df["Y"].to_numpy(dtype=float),
        "cate_true": df["CATE_true"].to_numpy(dtype=float),
        "e_true": df["e_X"].to_numpy(dtype=float) if "e_X" in df else None,
    }


def saved_cell_datasets(rng, structure, setting, n, n_replicates):
    """
    Use the SAME saved dataset in every replication.

    Only the random state of the learners changes between replications. It is
    drawn from the single global generator `rng` (set once, outside the loops).
    """
    base = load_saved_dataset(structure, setting, n)
    datasets = []
    for _ in range(int(n_replicates)):
        generated = dict(base)
        generated["fit_seed"] = int(rng.integers(0, 2**31 - 1))
        datasets.append(generated)
    return datasets


def generate_cell_datasets(rng, structure, setting, n, n_replicates, noise_sd):
    """
    Generate all replicate datasets for one (structure, setting, n) cell.

    Every dataset is drawn from the SAME global generator `rng`, one after
    another (replication 1, then 2, ...), so each replication has different
    data. The generator is created once, outside all loops, and is never
    re-seeded. Generation is sequential so the stream order is fixed; only
    the (slow) estimation step is run in parallel.
    """
    datasets = []
    for _ in range(int(n_replicates)):
        generated = generate_replicate(
            scenario=structure,
            n=int(n),
            rng=rng,
            setting=setting,
            p=12,
            noise_sd=noise_sd,
        )
        # Random state for the ML learners, taken from the same stream.
        generated["fit_seed"] = int(rng.integers(0, 2**31 - 1))
        datasets.append(generated)
    return datasets


# ============================================================
# CONFIGURATION VALIDATION
# ============================================================

def validate_configuration(
    sample_sizes,
    covariate_settings,
    outcome_settings,
    n_replications,
    misspecification_scenarios,
    n_jobs,
):
    """Validate all requested experimental dimensions."""
    if not sample_sizes:
        raise ValueError("sample_sizes cannot be empty.")

    if any(
        isinstance(n, bool) or int(n) != n or int(n) <= 0
        for n in sample_sizes
    ):
        raise ValueError(
            "All sample sizes must be positive integers."
        )

    if not covariate_settings:
        raise ValueError("covariate_settings cannot be empty.")

    valid_structures = {"independent", "correlated"}
    invalid_structures = set(covariate_settings) - valid_structures

    if invalid_structures:
        raise ValueError(
            f"Unknown covariate structures: {sorted(invalid_structures)}"
        )

    if not outcome_settings:
        raise ValueError("outcome_settings cannot be empty.")

    valid_outcomes = {"S1", "S2", "S3", "S4"}
    invalid_outcomes = set(outcome_settings) - valid_outcomes

    if invalid_outcomes:
        raise ValueError(
            f"Unknown outcome settings: {sorted(invalid_outcomes)}"
        )

    if int(n_replications) <= 0:
        raise ValueError("n_replications must be positive.")

    if int(n_jobs) == 0:
        raise ValueError("n_jobs cannot be zero.")

    if not misspecification_scenarios:
        raise ValueError(
            "misspecification_scenarios cannot be empty."
        )

    available = set(SCENARIO_DEFINITIONS)
    requested = set(misspecification_scenarios)
    unknown = requested - available

    if unknown:
        raise ValueError(
            f"Unknown propensity-score scenarios: {sorted(unknown)}\n"
            f"Available scenarios: {sorted(available)}"
        )

    if len(requested) != len(misspecification_scenarios):
        raise ValueError(
            "misspecification_scenarios contains duplicates."
        )


# ============================================================
# INPUT VALIDATION
# ============================================================

def prepare_covariates(X) -> pd.DataFrame:
    """Validate and return the full X1-X12 covariate matrix."""
    if isinstance(X, pd.DataFrame):
        X_df = X.copy()
    else:
        X_array = np.asarray(X, dtype=float)

        if X_array.ndim != 2:
            raise ValueError("X must be a two-dimensional matrix.")

        X_df = pd.DataFrame(
            X_array,
            columns=[
                f"X{i}" for i in range(1, X_array.shape[1] + 1)
            ],
        )

    expected_columns = [f"X{i}" for i in range(1, 13)]
    missing = [
        col for col in expected_columns
        if col not in X_df.columns
    ]

    if missing:
        raise ValueError(
            f"Full X1-X12 matrix is missing columns: {missing}"
        )

    X_df = X_df[expected_columns].copy()

    if X_df.empty:
        raise ValueError("X contains no observations.")

    if not np.isfinite(X_df.to_numpy(dtype=float)).all():
        raise ValueError("X contains non-finite values.")

    return X_df


def validate_treatment_and_outcome(X, D, Y):
    """Validate alignment and values of X, treatment, and outcome."""
    D = np.asarray(D).reshape(-1)
    Y = np.asarray(Y, dtype=float).reshape(-1)

    n = len(X)

    if len(D) != n or len(Y) != n:
        raise ValueError(
            f"Length mismatch: X={n}, D={len(D)}, Y={len(Y)}."
        )

    if not np.isin(D, [0, 1]).all():
        raise ValueError("Treatment D must contain only 0 and 1.")

    if np.unique(D).size != 2:
        raise ValueError(
            "Both treatment groups must be present in this replicate."
        )

    if not np.isfinite(Y).all():
        raise ValueError("Y contains non-finite values.")

    return D.astype(int), Y


# ============================================================
# PROPENSITY-SCORE ESTIMATION
# ============================================================

def estimate_scenario_propensity(X, D, misspec):
    """
    Estimate propensity scores for one scenario with a single
    full-sample (unpenalised) logistic regression on the scenario's terms.
    The original full X matrix remains unchanged.

    No cross-validation / cross-fitting is used; the estimated scores are
    compared with the known truth in the simulation.
    """
    if misspec not in SCENARIO_DEFINITIONS:
        raise ValueError(f"Unknown scenario: {misspec!r}")

    X_df = prepare_covariates(X)
    D = np.asarray(D).reshape(-1)

    if len(D) != len(X_df):
        raise ValueError("D and X must have the same number of rows.")

    model = MisspecifiedPropensityModel(
        scenario=misspec,
        feature_names=list(X_df.columns),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X_df, D.astype(int))

    fit_warnings = [
        str(item.message)
        for item in caught
        if issubclass(item.category, ConvergenceWarning)
    ]

    ps_hat = np.asarray(model.predict_ps(X_df), dtype=float).reshape(-1)

    if len(ps_hat) != len(D):
        raise ValueError(
            f"Expected {len(D)} propensity scores; got {len(ps_hat)}."
        )

    if not np.isfinite(ps_hat).all():
        raise ValueError("Propensity scores contain non-finite values.")

    # Numerical protection against exact 0/1 probabilities.
    ps_hat = np.clip(ps_hat, 0.001, 0.999)

    diagnostics = {
        "method": "full-sample logistic regression",
        "n_ps_predictors": int(len(model.design_columns_)),
        "ps_min": float(ps_hat.min()),
        "ps_max": float(ps_hat.max()),
        "ps_mean": float(ps_hat.mean()),
        "treatment_rate": float(np.mean(D)),
        "ps_warnings": "; ".join(fit_warnings),
    }

    return ps_hat, diagnostics


# ============================================================
# ONE MONTE CARLO REPLICATION
# ============================================================

def run_one_replicate(
    r,
    structure,
    setting,
    n,
    misspec,
    generated,
):
    """Fit estimators on one pre-generated dataset and calculate metrics."""
    seed = int(generated["fit_seed"])

    if not isinstance(generated, dict):
        raise TypeError(
            "generate_replicate must return a dictionary. "
            "Check its current implementation."
        )

    required_keys = {"X", "A", "Y", "cate_true"}
    missing_keys = required_keys - set(generated)

    if missing_keys:
        raise KeyError(
            f"generate_replicate is missing keys: {sorted(missing_keys)}"
        )

    X = prepare_covariates(generated["X"])
    D, Y = validate_treatment_and_outcome(
        X,
        generated["A"],
        generated["Y"],
    )

    cate_true = np.asarray(
        generated["cate_true"],
        dtype=float,
    ).reshape(-1)

    if len(cate_true) != len(X):
        raise ValueError(
            f"Expected {len(X)} true CATE values; got {len(cate_true)}."
        )

    if not np.isfinite(cate_true).all():
        raise ValueError("True CATE contains non-finite values.")

    ps_hat, ps_diagnostics = estimate_scenario_propensity(
        X=X,
        D=D,
        misspec=misspec,
    )

    # Crucial research-design rule:
    # pass the full X1-X12 matrix; fit_estimators gives the outcome / CATE
    # models X1-X5 and X8-X12 only (X6, X7 are treatment-only).
    # Only the PS specification depends on the misspecification scenario.
    if TUNE_HYPERPARAMETERS:
        forest_params = tune_forest(
            X[OUTCOME_COLUMNS], D, Y, seed, grid=DEFAULT_GRID
        )
    else:
        forest_params = dict(FIXED_PARAMS)

    fitted = fit_all_estimators(
        X=X,
        forest_params=forest_params,
        D=D,
        Y=Y,
        ps_hat=ps_hat,
        random_state=seed,
        scenario=misspec,
        ci_bootstrap=CI_BOOTSTRAP_SAMPLES,
        ci_alpha=CI_ALPHA,
        ci_native=CI_NATIVE,
    )

    if CI_NATIVE or CI_BOOTSTRAP_SAMPLES > 0:
        estimator_results, intervals = fitted
    else:
        estimator_results, intervals = fitted, {}

    if not isinstance(estimator_results, dict):
        raise TypeError(
            "fit_all_estimators must return a dictionary of CATE predictions."
        )

    missing_estimators = (
        EXPECTED_ESTIMATORS - set(estimator_results)
    )

    if missing_estimators:
        raise ValueError(
            "Missing estimator predictions: "
            f"{sorted(missing_estimators)}"
        )

    rows = []

    for estimator in ESTIMATOR_NAMES:
        cate_hat = np.asarray(
            estimator_results[estimator],
            dtype=float,
        ).reshape(-1)

        if len(cate_hat) != len(X):
            raise ValueError(
                f"{estimator}: expected {len(X)} predictions; "
                f"got {len(cate_hat)}."
            )

        if not np.isfinite(cate_hat).all():
            raise ValueError(
                f"{estimator} returned non-finite CATE predictions."
            )

        ci_lower, ci_upper = intervals.get(estimator, (None, None))

        metrics = compute_replicate_metrics(
            cate_true=cate_true,
            cate_hat=cate_hat,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
        )

        missing_metrics = EXPECTED_METRICS - set(metrics)
        if missing_metrics:
            raise ValueError(
                f"{estimator} is missing metrics: "
                f"{sorted(missing_metrics)}"
            )

        rows.append({
            "replicate": int(r),
            "seed": seed,
            "structure": structure,
            "setting": setting,
            "n": int(n),
            "misspecification": misspec,
            "estimator": estimator,
            "tuned_n_estimators": forest_params["n_estimators"],
            "tuned_min_samples_leaf": forest_params["min_samples_leaf"],
            "tuned_max_features": forest_params["max_features"],
            **metrics,
            # Average estimated and true CATE of this replication, used for
            # the boxplots of estimates against the truth.
            "mean_cate_hat": float(np.mean(cate_hat)),
            "mean_cate_true": float(np.mean(cate_true)),
            # Spread of the true effects: the scale of this setting's CATE.
            "sd_cate_true": float(np.std(cate_true)),
            "ps_method": ps_diagnostics["method"],
            "n_ps_predictors": ps_diagnostics["n_ps_predictors"],
            "ps_min": ps_diagnostics["ps_min"],
            "ps_max": ps_diagnostics["ps_max"],
            "ps_mean": ps_diagnostics["ps_mean"],
            "treatment_rate": ps_diagnostics["treatment_rate"],
            "ps_warnings": ps_diagnostics["ps_warnings"],
        })

    return rows


# ============================================================
# ONE EXPERIMENTAL CELL
# ============================================================

def run_cell(
    structure,
    setting,
    n,
    misspec,
    datasets,
    n_jobs=N_JOBS,
):
    """Run replications for one structure, setting, size, and PS scenario."""
    n_replicates = len(datasets)

    replicate_results = Parallel(
        n_jobs=n_jobs,
        backend="loky",
        verbose=5,
    )(
        delayed(run_one_replicate)(
            r=r,
            structure=structure,
            setting=setting,
            n=int(n),
            misspec=misspec,
            generated=datasets[r],
        )
        for r in range(int(n_replicates))
    )

    rows = [
        row
        for replicate_rows in replicate_results
        for row in replicate_rows
    ]

    replicate_metrics = pd.DataFrame(rows)

    expected_rows = int(n_replicates) * len(ESTIMATOR_NAMES)

    if len(replicate_metrics) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} metric rows; "
            f"received {len(replicate_metrics)}."
        )

    counts = replicate_metrics["estimator"].value_counts()

    for estimator in ESTIMATOR_NAMES:
        if counts.get(estimator, 0) != int(n_replicates):
            raise ValueError(
                f"{estimator} has {counts.get(estimator, 0)} results; "
                f"expected {n_replicates}."
            )

    return replicate_metrics


# ============================================================
# AGGREGATE RESULTS
# ============================================================

def summarise_cell(replicate_metrics):
    """Aggregate replicate metrics for each estimator."""
    summary_rows = []

    group_columns = [
        "structure",
        "setting",
        "n",
        "misspecification",
        "estimator",
    ]

    for keys, group in replicate_metrics.groupby(
        group_columns,
        sort=False,
    ):
        structure, setting, n, misspec, estimator = keys

        aggregate = aggregate_replicate_metrics(group)

        summary_rows.append({
            "structure": structure,
            "setting": setting,
            "n": int(n),
            "misspecification": misspec,
            "estimator": estimator,
            **aggregate,
        })

    summary = pd.DataFrame(summary_rows)

    if set(summary["estimator"]) != EXPECTED_ESTIMATORS:
        raise ValueError(
            "Aggregated summary does not contain all four estimators."
        )

    return summary


# ============================================================
# MAIN MONTE CARLO RUNNER
# ============================================================

def run_monte_carlo(
    sample_sizes=None,
    covariate_settings=None,
    outcome_settings=None,
    n_replications=None,
    misspecification_scenarios=None,
    random_seed=None,
    n_jobs=None,
    noise_sd=1.0,
):
    """Run the requested Monte Carlo experiment."""
    sample_sizes = list(
        SAMPLE_SIZES if sample_sizes is None else sample_sizes
    )
    covariate_settings = list(
        COVARIATE_SCENARIOS
        if covariate_settings is None
        else covariate_settings
    )
    outcome_settings = list(
        OUTCOME_SETTINGS
        if outcome_settings is None
        else outcome_settings
    )
    n_replications = (
        N_REPLICATES if n_replications is None else int(n_replications)
    )
    misspecification_scenarios = list(
        SCENARIO_DEFINITIONS
        if misspecification_scenarios is None
        else misspecification_scenarios
    )
    random_seed = BASE_SEED if random_seed is None else int(random_seed)
    n_jobs = N_JOBS if n_jobs is None else int(n_jobs)

    validate_configuration(
        sample_sizes=sample_sizes,
        covariate_settings=covariate_settings,
        outcome_settings=outcome_settings,
        n_replications=n_replications,
        misspecification_scenarios=misspecification_scenarios,
        n_jobs=n_jobs,
    )

    total_cells = (
        len(covariate_settings)
        * len(outcome_settings)
        * len(sample_sizes)
        * len(misspecification_scenarios)
    )

    print("=" * 72)
    print("CATE PROPENSITY-SCORE MISSPECIFICATION MONTE CARLO")
    print(f"Covariate structures: {covariate_settings}")
    print(f"Outcome settings: {outcome_settings}")
    print(f"Sample sizes: {sample_sizes}")
    print(f"PS scenarios: {misspecification_scenarios}")
    print(f"Replications per cell: {n_replications}")
    print(f"Experimental cells: {total_cells}")
    print(f"Estimators: {ESTIMATOR_NAMES}")
    print(f"Workers: {n_jobs}")
    print("=" * 72)

    # Preserve the previous summary before starting a new run.
    if SUMMARY_CSV.exists():
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        backup_path = SUMMARY_DIR / (
            f"all_metrics_long_backup_{timestamp}.csv"
        )
        SUMMARY_CSV.replace(backup_path)
        print(f"Previous summary backed up to: {backup_path}")

    all_summary_rows = []
    completed_cells = 0

    # Seed set ONCE, outside all loops. All data come from this one stream;
    # nothing is re-seeded inside the loops.
    rng = np.random.default_rng(random_seed)

    for structure in covariate_settings:
        for setting in outcome_settings:
            for n in sample_sizes:
                # Same datasets for every PS scenario at this (structure, n).
                if DATA_MODE == "saved":
                    datasets = saved_cell_datasets(
                        rng, structure, setting, n, n_replications
                    )
                else:
                    datasets = generate_cell_datasets(
                        rng, structure, setting, n, n_replications, noise_sd
                    )

                for misspec in misspecification_scenarios:
                    completed_cells += 1
                    started = time.time()

                    print(
                        f"\nCell {completed_cells}/{total_cells}: "
                        f"structure={structure}, setting={setting}, "
                        f"n={n}, scenario={misspec}"
                    )

                    replicate_metrics = run_cell(
                        structure=structure,
                        setting=setting,
                        n=int(n),
                        misspec=misspec,
                        datasets=datasets,
                        n_jobs=n_jobs,
                    )

                    cell_summary = summarise_cell(replicate_metrics)

                    if SAVE_RAW_PER_REPLICATE:
                        raw_path = (
                            RAW_DIR
                            / structure
                            / setting
                            / f"n{n}"
                            / misspec
                        )
                        raw_path.mkdir(parents=True, exist_ok=True)

                        replicate_metrics.to_csv(
                            raw_path / "replicate_metrics.csv",
                            index=False,
                        )

                    # Save after each cell so completed results survive
                    # if a later cell fails.
                    cell_summary.to_csv(
                        SUMMARY_CSV,
                        mode="a",
                        header=not SUMMARY_CSV.exists(),
                        index=False,
                    )

                    all_summary_rows.extend(
                        cell_summary.to_dict(orient="records")
                    )

                    print(
                        f"Completed in {time.time() - started:.1f}s. "
                        f"Saved {len(cell_summary)} summary rows."
                    )

    final_results = pd.DataFrame(all_summary_rows)

    print("\nMonte Carlo simulation completed.")
    print(f"Summary file: {SUMMARY_CSV.resolve()}")
    print(f"Summary rows: {len(final_results)}")

    return final_results


# ============================================================
# PILOT AND FULL RUNS
# ============================================================

def run_pilot():
    """Run a small diagnostic pilot before the full experiment."""
    return run_monte_carlo(
        sample_sizes=[500],
        covariate_settings=["correlated"],
        outcome_settings=["S1"],
        n_replications=5,
        misspecification_scenarios=PILOT_SCENARIOS,
        random_seed=BASE_SEED,
        n_jobs=2,
    )


def run_full_simulation():
    """Run the full configured experiment."""
    return run_monte_carlo(
        sample_sizes=SAMPLE_SIZES,
        covariate_settings=COVARIATE_SCENARIOS,
        outcome_settings=OUTCOME_SETTINGS,
        n_replications=N_REPLICATES,
        misspecification_scenarios=list(SCENARIO_DEFINITIONS),
        random_seed=BASE_SEED,
        n_jobs=N_JOBS,
    )


if __name__ == "__main__":
    warnings.filterwarnings("default")

    # Start with the pilot. Run the full simulation only after the
    # pilot completes and its outputs have been checked.
    run_pilot()