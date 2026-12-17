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

import json
import shutil
import sys
import time
import warnings
from datetime import datetime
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

# ---- Checkpoints and timing ---------------------------------
# RESUME = True : every finished replication is saved to
#   <scenario folder>/checkpoints/ . If the run stops (power cut, restart,
#   error), start the SAME command again: finished replications are loaded,
#   not recomputed, and the run continues where it stopped. Results are
#   identical to an uninterrupted run (datasets always come from the same
#   seeded stream).
# CHECKPOINT_EVERY : save after this many replications (1 = safest).
# Timing is saved to <scenario folder>/timing/ (see timing_log.csv).
RESUME = True
CHECKPOINT_EVERY = 1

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

# OPTION 1: hyperparameter tuning inside EVERY replication (see tuning.py).
# True  = grid search (5-fold CV) of trees, min_samples_leaf and max_features in
#         each replication, shared by all six estimators. Very slow with the
#         36-combination grid, so the pilot (option 2) is recommended.
# False = no tuning inside replications; the settings come from option 2 or 3.
TUNE_HYPERPARAMETERS = False

# OPTION 2 (recommended): settings chosen once in the pilot simulation.
# Used only when TUNE_HYPERPARAMETERS = False.
# True  = read trees, min_samples_leaf and max_features for each
#         (structure, setting, n) cell from tuned_settings.json, written
#         beforehand by:  python -m simulation.pilot_tuning
# False = OPTION 3: the fixed values in simulation/tuning.py (FIXED_PARAMS).
USE_PILOT_SETTINGS = True

# Where the pilot saved its winners (results/pilot_tuning/tuned_settings.json).
TUNED_SETTINGS_FILE = (
    Path(__file__).resolve().parent.parent
    / "results" / "pilot_tuning" / "tuned_settings.json"
)
_PILOT_CACHE = {}   # the JSON file is read once and kept here (speed)


def load_pilot_settings(structure, setting, n):
    """Return the forest settings the pilot chose for one design cell.

    Called once per replication when USE_PILOT_SETTINGS is True.
    Output: {'n_estimators', 'min_samples_leaf', 'max_features'}.
    """
    # STEP 1. Read the pilot file the first time only.
    if "all" not in _PILOT_CACHE:
        # Stop early with a clear message if the pilot has not been run.
        if not TUNED_SETTINGS_FILE.is_file():
            raise FileNotFoundError(
                "USE_PILOT_SETTINGS is True but the pilot file is missing:\n"
                f"{TUNED_SETTINGS_FILE}\nRun:  python -m simulation.pilot_tuning"
            )
        _PILOT_CACHE["all"] = json.loads(
            TUNED_SETTINGS_FILE.read_text(encoding="utf-8")
        )["settings"]
    # STEP 2. Build this cell's name (must match pilot_tuning.cell_key).
    key = f"{structure}_{setting}_{int(n)}"
    # Stop early if the pilot did not cover this cell (e.g. a new sample size).
    if key not in _PILOT_CACHE["all"]:
        raise KeyError(f"No pilot settings for cell '{key}' in the pilot file.")
    # STEP 3. Return a copy so callers cannot change the cached values.
    return dict(_PILOT_CACHE["all"][key])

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
        "method": "full-sample " + SCENARIO_DEFINITIONS[misspec]["model_class"] + " propensity model",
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
    _t_rep = time.perf_counter()
    _t_tune = time.perf_counter()

    # Choose the forest settings for this replication (one of three options,
    # see the switches near the top of this file). The same settings are used
    # by all six estimators.
    if TUNE_HYPERPARAMETERS:
        # Option 1: tune on this replication's own data (slow).
        forest_params = tune_forest(
            X[OUTCOME_COLUMNS], D, Y, seed, grid=DEFAULT_GRID
        )
    elif USE_PILOT_SETTINGS:
        # Option 2: read the winner the pilot chose for this design cell.
        forest_params = load_pilot_settings(structure, setting, n)
    else:
        # Option 3: fixed values, no tuning at all.
        forest_params = dict(FIXED_PARAMS)

    time_tuning = time.perf_counter() - _t_tune
    estimator_times = {}
    _t_fit = time.perf_counter()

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
        timings=estimator_times,
    )

    time_fit = time.perf_counter() - _t_fit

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
            # Timing (seconds). Tuning and estimator fits are shared by the
            # six rows of one replication; time_estimator_s is this
            # estimator's own fit time.
            "time_tuning_s": round(time_tuning, 3),
            "time_fit_all_s": round(time_fit, 3),
            "time_estimator_s": round(estimator_times.get(estimator, np.nan), 3),
            "time_replicate_s": round(time.perf_counter() - _t_rep, 3),
        })

    return rows


# ============================================================
# ONE EXPERIMENTAL CELL
# ============================================================

def _checkpoint_dir():
    # Read RESULTS_DIR at call time: main.py redirects it per scenario.
    path = RESULTS_DIR / "checkpoints"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _timing_dir():
    path = RESULTS_DIR / "timing"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _fingerprint(structure, setting, n, misspec, n_replicates, seed, noise_sd):
    """Settings that must be identical for a checkpoint to be reused."""
    return {
        "structure": structure,
        "setting": setting,
        "n": int(n),
        "scenario": misspec,
        "n_replicates": int(n_replicates),
        "seed": int(seed),
        "noise_sd": float(noise_sd),
        "data_mode": DATA_MODE,
        "tune": bool(TUNE_HYPERPARAMETERS),
        "use_pilot_settings": bool(USE_PILOT_SETTINGS and not TUNE_HYPERPARAMETERS),
        "grid": (
            DEFAULT_GRID if TUNE_HYPERPARAMETERS
            else load_pilot_settings(structure, setting, n)
            if USE_PILOT_SETTINGS else dict(FIXED_PARAMS)
        ),
        "estimators": list(ESTIMATOR_NAMES),
    }


def _load_checkpoint(csv_path, json_path, fingerprint):
    """
    Return the finished replications saved earlier (DataFrame, possibly
    empty). A checkpoint made with different settings (for example a pilot
    run) is moved aside, never reused.
    """
    if not RESUME or not csv_path.exists():
        for stale in (csv_path, json_path):
            if stale.exists():
                stale.unlink()
        return pd.DataFrame()

    try:
        saved = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        saved = None

    # JSON round-trip so tuples/lists compare equal.
    current = json.loads(json.dumps(fingerprint, default=str))

    if saved != current:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for stale in (csv_path, json_path):
            if stale.exists():
                stale.replace(stale.with_name(stale.name + f".old_{stamp}"))
        print(
            "  Existing checkpoint was made with different settings "
            "(e.g. a pilot run). It was kept as *.old_" + stamp +
            " and this cell starts fresh."
        )
        return pd.DataFrame()

    frame = pd.read_csv(csv_path)

    # Keep only replications that have all six estimators.
    counts = frame.groupby("replicate")["estimator"].nunique()
    complete = counts[counts == len(ESTIMATOR_NAMES)].index
    frame = frame[frame["replicate"].isin(complete)]

    return frame.drop_duplicates(["replicate", "estimator"])


def _fmt_time(seconds):
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}h {minutes:02d}m {secs:02d}s" if hours else (
        f"{minutes}m {secs:02d}s"
    )


def run_cell(
    structure,
    setting,
    n,
    misspec,
    datasets,
    n_jobs=N_JOBS,
    seed=BASE_SEED,
    noise_sd=1.0,
):
    """
    Run replications for one structure, setting, size, and PS scenario.

    Every finished replication is appended to a checkpoint file, so an
    interrupted run can continue (RESUME = True). Returns
    (replicate_metrics, info) where info holds timing information.
    """
    n_replicates = len(datasets)
    cell_started = time.time()
    started_text = datetime.now().isoformat(timespec="seconds")

    stem = f"{structure}_{setting}_n{int(n)}_{misspec}"
    csv_path = _checkpoint_dir() / f"{stem}.csv"
    json_path = _checkpoint_dir() / f"{stem}.json"

    fingerprint = _fingerprint(
        structure, setting, n, misspec, n_replicates, seed, noise_sd
    )

    previous = _load_checkpoint(csv_path, json_path, fingerprint)
    done = set(previous["replicate"].astype(int)) if len(previous) else set()

    # Rewrite the checkpoint with only complete replications + settings.
    if len(previous):
        previous.to_csv(csv_path, index=False)
    elif csv_path.exists():
        csv_path.unlink()

    json_path.write_text(
        json.dumps(fingerprint, indent=2, default=str), encoding="utf-8"
    )

    todo = [r for r in range(int(n_replicates)) if r not in done]

    if done:
        print(
            f"  Resuming: {len(done)} of {n_replicates} replications "
            f"already finished, {len(todo)} to run."
        )

    new_frames = []
    run_started = time.time()
    chunk = max(1, int(CHECKPOINT_EVERY))

    for start in range(0, len(todo), chunk):
        part = todo[start:start + chunk]

        part_results = Parallel(
            n_jobs=n_jobs,
            backend="loky",
            verbose=0,
        )(
            delayed(run_one_replicate)(
                r=r,
                structure=structure,
                setting=setting,
                n=int(n),
                misspec=misspec,
                generated=datasets[r],
            )
            for r in part
        )

        part_rows = [row for rows in part_results for row in rows]
        part_frame = pd.DataFrame(part_rows)
        new_frames.append(part_frame)

        # CHECKPOINT: append this chunk to disk immediately.
        part_frame.to_csv(
            csv_path, mode="a", header=not csv_path.exists(), index=False
        )

        finished_now = start + len(part)
        elapsed = time.time() - run_started
        per_rep = elapsed / finished_now
        remaining = per_rep * (len(todo) - finished_now)
        print(
            f"  replication {len(done) + finished_now}/{n_replicates} "
            f"| {per_rep:.1f}s per replication "
            f"| cell time left ~ {_fmt_time(remaining)}",
            flush=True,
        )

    replicate_metrics = pd.concat(
        [previous] + new_frames, ignore_index=True
    ).sort_values(["replicate", "estimator"], kind="stable")
    replicate_metrics = replicate_metrics.reset_index(drop=True)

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

    # ---- timing of this cell ------------------------------------------
    per_rep = replicate_metrics.drop_duplicates("replicate")
    estimator_means = (
        replicate_metrics.groupby("estimator")["time_estimator_s"].mean()
    )

    info = {
        "structure": structure,
        "setting": setting,
        "n": int(n),
        "scenario": misspec,
        "n_replications": int(n_replicates),
        "replications_resumed": len(done),
        "replications_run_now": len(todo),
        "started_at": started_text,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "wall_seconds_this_session": round(time.time() - cell_started, 1),
        "total_compute_seconds_all_replications": round(
            float(per_rep["time_replicate_s"].sum()), 1
        ),
        "mean_seconds_per_replication": round(
            float(per_rep["time_replicate_s"].mean()), 2
        ),
        "mean_tuning_seconds": round(
            float(per_rep["time_tuning_s"].mean()), 2
        ),
        "mean_fit_all_seconds": round(
            float(per_rep["time_fit_all_s"].mean()), 2
        ),
    }

    for estimator in ESTIMATOR_NAMES:
        key = "mean_seconds_" + estimator.replace("-", "").replace(" ", "")
        info[key] = round(float(estimator_means.get(estimator, np.nan)), 2)

    return replicate_metrics, info


def _append_timing(info):
    """Append one row per finished cell to timing/timing_log.csv."""
    path = _timing_dir() / "timing_log.csv"
    row = pd.DataFrame([info])

    if path.exists():
        old = pd.read_csv(path)
        key = ["structure", "setting", "n", "scenario"]
        mask = pd.Series(True, index=old.index)
        for k in key:
            mask &= old[k].astype(str) == str(info[k])
        row = pd.concat([old[~mask], row], ignore_index=True)

    row.to_csv(path, index=False)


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

    run_started_wall = time.time()
    run_started_text = datetime.now().isoformat(timespec="seconds")

    # Preserve the previous summary before starting a new run. (Finished
    # cells are re-read from their checkpoints and written again below.)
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

                    replicate_metrics, cell_info = run_cell(
                        structure=structure,
                        setting=setting,
                        n=int(n),
                        misspec=misspec,
                        datasets=datasets,
                        n_jobs=n_jobs,
                        seed=random_seed,
                        noise_sd=noise_sd,
                    )
                    _append_timing(cell_info)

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
                        f"Cell time: {_fmt_time(time.time() - started)} "
                        f"({cell_info['mean_seconds_per_replication']}s per "
                        f"replication; tuning "
                        f"{cell_info['mean_tuning_seconds']}s). "
                        f"Saved {len(cell_summary)} summary rows."
                    )

    final_results = pd.DataFrame(all_summary_rows)

    total_wall = time.time() - run_started_wall
    (_timing_dir() / "run_timing.json").write_text(
        json.dumps(
            {
                "started_at": run_started_text,
                "finished_at": datetime.now().isoformat(timespec="seconds"),
                "wall_seconds_this_session": round(total_wall, 1),
                "wall_time_this_session": _fmt_time(total_wall),
                "cells": completed_cells,
                "note": (
                    "Wall time of THIS session only. If the run was resumed, "
                    "total compute time is in timing_log.csv "
                    "(total_compute_seconds_all_replications)."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nTime this session: {_fmt_time(total_wall)}")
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