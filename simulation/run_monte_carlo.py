"""
simulation/run_monte_carlo.py

Main Monte Carlo runner for the CATE propensity-score misspecification study.

This version is aligned with:
    simulation/tune_all.py
    simulation/split.py
    simulation/fit_estimators.py  (train-only fitting, test-only prediction)

Design
------
- One global NumPy RNG stream, with the same cell order as tune_all.py.
- One newly generated dataset per replication.
- The same dataset is reused across all PS misspecification scenarios.
- Per-replication tuned forest settings are loaded from tune_all.py outputs.
- The exact saved stratified 80/20 split is reused.
- All six estimators are fitted on training observations only.
- CATE performance is evaluated on held-out test observations.
- AIPW receives out-of-fold training propensity scores.
- CI estimation and CI coverage are disabled.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedKFold

# ---------------------------------------------------------------------
# Project root and imports
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from misspecification.build_ps_scenarios import SCENARIO_DEFINITIONS
from estimators.causal_ml._ps_wrapper import (
    MisspecifiedPropensityModel,
    OUTCOME_FEATURES as OUTCOME_COLUMNS,
)
from simulation.generate_replicate import generate_replicate
from simulation.fit_estimators import fit_all_estimators
from simulation.metrics import (
    cate_part_metrics,
    aggregate_train_test_metrics,
    ps_part_metrics,
)
from simulation.split import (
    make_split, split_fingerprint, split_seed_from_fit_seed,
)


# ---------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------

# A separate folder prevents old full-sample checkpoints from being reused.
RESULTS_DIR = PROJECT_ROOT / "results" / "main_experiments_train_test"
SUMMARY_DIR = RESULTS_DIR / "summary"
RAW_DIR = RESULTS_DIR / "raw"  # Kept for compatibility with main.py; no raw predictions are written.
METRICS_DIR = RESULTS_DIR / "metrics"
CATE_TRAIN_DIR = METRICS_DIR / "cate_train"
CATE_TEST_DIR = METRICS_DIR / "cate_test"
PS_TRAIN_DIR = METRICS_DIR / "propensity_train"
PS_TEST_DIR = METRICS_DIR / "propensity_test"
SPLIT_DIR = RESULTS_DIR / "splits"
CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
TIMING_DIR = RESULTS_DIR / "timing"

for folder in (
    SUMMARY_DIR, METRICS_DIR, CATE_TRAIN_DIR, CATE_TEST_DIR,
    PS_TRAIN_DIR, PS_TEST_DIR, SPLIT_DIR, CHECKPOINT_DIR, TIMING_DIR
):
    folder.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV = SUMMARY_DIR / "all_metrics_long.csv"


# ---------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------

COVARIATE_SCENARIOS = ["independent", "correlated"]
OUTCOME_SETTINGS = ["S2"]
SAMPLE_SIZES = [500, 2500, 5000]

# Replication count is supplied by main.py.
BASE_SEED = 42
NOISE_SD = 1.0
N_JOBS = 2

# Set inside run_monte_carlo() using the replication count supplied by main.py.
TUNING_DIR = None

RESUME = True
# Replications per batch (one batch = one save to the checkpoint file).
# None = automatic: as many as there are workers, so every core is busy.
# A number (e.g. 4) fixes the batch size. A batch smaller than the number of
# workers leaves cores idle.
CHECKPOINT_EVERY = None

# CI/coverage are intentionally disabled in the main study.
CI_BOOTSTRAP_SAMPLES = 0
CI_NATIVE = False

ESTIMATOR_NAMES = [
    "AIPW",
    "X-Learner",
    "R-Learner",
    "DR-Learner",
    "Causal Forest",
    "Double ML",
]
EXPECTED_ESTIMATORS = set(ESTIMATOR_NAMES)

EXPECTED_CATE_METRICS = {"bias", "abs_bias", "mse", "rmse", "r2", "sign_acc", "spearman"}

# Use all scenarios defined centrally in build_ps_scenarios.py.
DEFAULT_PS_SCENARIOS = list(SCENARIO_DEFINITIONS)


# ---------------------------------------------------------------------
# Dataset generation -- DO NOT CHANGE THE RNG SEQUENCE
# ---------------------------------------------------------------------

def generate_cell_datasets(rng, structure, setting, n, n_replicates, noise_sd):
    """
    Generate all datasets for one design cell.

    IMPORTANT: Keep this sequence identical to tune_all.py:
      1. generate_replicate(...)
      2. draw fit_seed from the SAME global rng

    Do not add separate data/split/fit seeds here. The split seed is derived
    later from fit_seed by simulation.split.split_seed_from_fit_seed().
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

        if not isinstance(generated, dict):
            raise TypeError(
                "generate_replicate() must return a dictionary."
            )

        generated["fit_seed"] = int(rng.integers(0, 2**31 - 1))
        datasets.append(generated)

    return datasets


# ---------------------------------------------------------------------
# Input validation and fingerprints
# ---------------------------------------------------------------------

def prepare_covariates(X) -> pd.DataFrame:
    """Validate and return the full X1-X12 covariate matrix."""
    expected = [f"X{i}" for i in range(1, 13)]

    if isinstance(X, pd.DataFrame):
        X_df = X.copy()
    else:
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] != 12:
            raise ValueError("X must be a 2D matrix with 12 columns.")
        X_df = pd.DataFrame(values, columns=expected)

    missing = [col for col in expected if col not in X_df.columns]
    if missing:
        raise ValueError(f"X is missing required columns: {missing}")

    X_df = X_df.loc[:, expected].copy()

    if X_df.empty:
        raise ValueError("X contains no observations.")
    if not np.isfinite(X_df.to_numpy(dtype=float)).all():
        raise ValueError("X contains non-finite values.")

    return X_df


def validate_treatment_and_outcome(X, D, Y):
    """Validate the treatment and outcome vectors against X."""
    D = np.asarray(D).reshape(-1)
    Y = np.asarray(Y, dtype=float).reshape(-1)

    if len(D) != len(X) or len(Y) != len(X):
        raise ValueError(
            f"Length mismatch: X={len(X)}, D={len(D)}, Y={len(Y)}."
        )
    if not np.isin(D, [0, 1]).all():
        raise ValueError("Treatment must contain only 0 and 1.")
    if np.unique(D).size != 2:
        raise ValueError("Both treatment groups must be present.")
    if not np.isfinite(Y).all():
        raise ValueError("Y contains non-finite values.")

    return D.astype(int), Y


def data_fingerprint(X, A, Y) -> str:
    """
    Must be byte-for-byte equivalent to tune_all.py's data_fingerprint().
    Do not change array conversion, shape, dtype, or update order.
    """
    h = hashlib.sha256()
    for arr in (np.asarray(X), np.asarray(A), np.asarray(Y)):
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def validate_generated_dataset(generated, structure, setting, n, replication):
    """Validate a regenerated dataset and return its core arrays."""
    if not isinstance(generated, dict):
        raise TypeError("Generated dataset must be a dictionary.")

    required = {"X", "A", "Y", "cate_true", "fit_seed"}
    missing = required - set(generated)
    if missing:
        raise KeyError(f"Generated dataset is missing: {sorted(missing)}")

    X = prepare_covariates(generated["X"])
    D, Y = validate_treatment_and_outcome(X, generated["A"], generated["Y"])

    cate_true = np.asarray(generated["cate_true"], dtype=float).reshape(-1)
    if len(cate_true) != len(X):
        raise ValueError(
            f"Replication {replication}: expected {len(X)} true CATE values; "
            f"received {len(cate_true)}."
        )
    if not np.isfinite(cate_true).all():
        raise ValueError("True CATE contains non-finite values.")
    if len(X) != int(n):
        raise ValueError(
            f"Generated n={len(X)} but configured n={n}."
        )

    return X, D, Y, cate_true


# ---------------------------------------------------------------------
# Load and validate tuning and saved split files
# ---------------------------------------------------------------------

def cell_label(structure, setting, n):
    return f"{structure}_{setting}_{int(n)}"


def load_cell_tuning(structure, setting, n, n_replicates):
    """
    Load the per-replication tuning winners and saved test-row indices.

    tune_all.py output:
      results/tuning_reps{R}/{structure}_{setting}_{n}/
        {cell}_selected.csv
        {cell}_test_rows.csv
    """
    label = cell_label(structure, setting, n)
    folder = TUNING_DIR / label
    selected_path = folder / f"{label}_selected.csv"
    split_path = folder / f"{label}_test_rows.csv"

    for path in (selected_path, split_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"Required tuning output is missing:\n{path}\n"
                "Run simulation.tune_all first, using the same design "
                "and replication count."
            )

    selected = pd.read_csv(selected_path)
    splits = pd.read_csv(split_path)

    required_selected = {
        "structure", "setting", "n", "replication", "base_seed",
        "fit_seed", "split_seed", "n_estimators", "min_samples_leaf",
        "max_features", "data_sha256", "split_sha256",
    }
    required_splits = {
        "structure", "setting", "n", "replication", "fit_seed",
        "split_seed", "split_sha256", "test_rows",
    }

    missing_selected = required_selected - set(selected.columns)
    missing_splits = required_splits - set(splits.columns)

    if missing_selected:
        raise ValueError(
            f"{selected_path.name} is missing columns: "
            f"{sorted(missing_selected)}"
        )
    if missing_splits:
        raise ValueError(
            f"{split_path.name} is missing columns: "
            f"{sorted(missing_splits)}"
        )

    expected_reps = set(range(1, int(n_replicates) + 1))
    selected_reps = selected["replication"].astype(int)
    split_reps = splits["replication"].astype(int)

    if selected_reps.duplicated().any():
        raise ValueError(f"Duplicate replication rows in {selected_path}.")
    if split_reps.duplicated().any():
        raise ValueError(f"Duplicate replication rows in {split_path}.")
    if set(selected_reps) != expected_reps:
        raise ValueError(
            f"{selected_path.name} must contain replications 1.."
            f"{n_replicates}; found {len(selected_reps)} rows."
        )
    if set(split_reps) != expected_reps:
        raise ValueError(
            f"{split_path.name} must contain replications 1.."
            f"{n_replicates}; found {len(split_reps)} rows."
        )

    selected = selected.set_index(selected["replication"].astype(int), drop=False)
    splits = splits.set_index(splits["replication"].astype(int), drop=False)

    return selected, splits


def get_replication_setup(
    generated,
    selected_row,
    split_row,
    structure,
    setting,
    n,
    replication,
    base_seed,
):
    """
    Compare the regenerated dataset with the saved tuning record and return the
    train/test indices and forest settings.

    A MISMATCH NEVER STOPS THE RUN. Every difference is returned as a note;
    the saved split and the saved forest settings are still used. Only
    nonsense input (no treated or no control people in a part) raises.
    Returns (train_idx, test_idx, split_seed, forest_params, data_hash, notes).
    """
    fit_seed = int(generated["fit_seed"])
    notes = []

    # Cell identity of the saved rows.
    for row, label in ((selected_row, "selected"), (split_row, "split")):
        if (str(row["structure"]) != structure or str(row["setting"]) != setting
                or int(row["n"]) != int(n)
                or int(row["replication"]) != int(replication)):
            notes.append(f"{label} file row is for a different cell/replication")

    if int(selected_row["base_seed"]) != int(base_seed):
        notes.append(
            f"base_seed saved={selected_row['base_seed']} now={base_seed}"
        )
    if int(selected_row["fit_seed"]) != fit_seed:
        notes.append(
            f"fit_seed saved={selected_row['fit_seed']} now={fit_seed}"
        )
    if int(split_row["fit_seed"]) != int(selected_row["fit_seed"]):
        notes.append("split file fit_seed differs from selected file")

    data_hash = data_fingerprint(generated["X"], generated["A"], generated["Y"])
    if data_hash != str(selected_row["data_sha256"]):
        notes.append("data fingerprint differs")

    split_seed = split_seed_from_fit_seed(fit_seed)
    if int(selected_row["split_seed"]) != split_seed:
        notes.append("saved split_seed differs from the recomputed one")

    # The saved test rows are used; if they are unusable the split is rebuilt.
    D = np.asarray(generated["A"], dtype=int).reshape(-1)
    test_idx = np.array(str(split_row["test_rows"]).split(), dtype=np.int64)
    usable = (
        test_idx.size > 0
        and np.unique(test_idx).size == test_idx.size
        and test_idx.min() >= 0
        and test_idx.max() < int(n)
    )
    if not usable:
        notes.append("saved test rows unusable; split recomputed")
        _, test_idx, split_seed = make_split(D, fit_seed)
    else:
        test_idx = np.sort(test_idx)
        if split_fingerprint(test_idx) != str(selected_row["split_sha256"]):
            notes.append("saved test rows differ from their saved fingerprint")
        _, fresh_test, _ = make_split(D, fit_seed)
        if split_fingerprint(fresh_test) != str(selected_row["split_sha256"]):
            notes.append(
                "recomputed split differs from saved split (library drift); "
                "saved split used"
            )

    train_mask = np.ones(int(n), dtype=bool)
    train_mask[test_idx] = False
    train_idx = np.arange(int(n), dtype=np.int64)[train_mask]

    if len(train_idx) != int(selected_row["n_train"]) or \
            len(test_idx) != int(selected_row["n_test"]):
        notes.append("n_train / n_test differ from the saved values")

    if np.unique(D[train_idx]).size != 2 or np.unique(D[test_idx]).size != 2:
        raise ValueError(
            f"Replication {replication}: both treatment groups must occur "
            "in train and test."
        )

    forest_params = {
        "n_estimators": int(selected_row["n_estimators"]),
        "min_samples_leaf": int(selected_row["min_samples_leaf"]),
        "max_features": float(selected_row["max_features"]),
    }
    if (forest_params["n_estimators"] < 1 or forest_params["min_samples_leaf"] < 1
            or not 0 < forest_params["max_features"] <= 1):
        raise ValueError(
            f"Replication {replication}: saved forest settings are invalid: "
            f"{forest_params}"
        )

    return train_idx, test_idx, split_seed, forest_params, data_hash, notes


# ---------------------------------------------------------------------
# Scenario-specific propensity scores
# ---------------------------------------------------------------------

def estimate_scenario_propensity_train_test(
    X_train,
    D_train,
    X_test,
    D_test,
    misspec,
    random_state,
    n_splits=5,
):
    """
    Estimate scenario-specific propensity scores without outcome leakage.

    Training:
      OOF predictions from stratified folds. These are supplied to AIPW.

    Test:
      Fit the scenario PS model on all training observations and predict
      propensity scores for the held-out test observations.

    The same scenario definition and model class are used in both stages.
    """
    if misspec not in SCENARIO_DEFINITIONS:
        raise ValueError(f"Unknown propensity-score scenario: {misspec!r}")

    X_train = prepare_covariates(X_train)
    X_test = prepare_covariates(X_test)
    D_train = np.asarray(D_train, dtype=int).reshape(-1)
    D_test = np.asarray(D_test, dtype=int).reshape(-1)

    if len(D_train) != len(X_train) or len(D_test) != len(X_test):
        raise ValueError("Treatment and covariate lengths do not match.")

    class_counts = np.bincount(D_train, minlength=2)
    folds = min(int(n_splits), int(class_counts.min()))
    if folds < 2:
        raise ValueError(
            "Not enough observations in one training treatment group "
            "for propensity-score cross-fitting."
        )

    oof_ps = np.full(len(X_train), np.nan, dtype=float)
    warnings_seen = []

    cv = StratifiedKFold(
        n_splits=folds,
        shuffle=True,
        random_state=int(random_state),
    )

    for train_fold, valid_fold in cv.split(X_train, D_train):
        model = MisspecifiedPropensityModel(
            scenario=misspec,
            feature_names=list(X_train.columns),
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(X_train.iloc[train_fold], D_train[train_fold])

        warnings_seen.extend(
            str(item.message)
            for item in caught
            if issubclass(item.category, ConvergenceWarning)
        )

        oof_ps[valid_fold] = np.asarray(
            model.predict_ps(X_train.iloc[valid_fold]),
            dtype=float,
        ).reshape(-1)

    if not np.isfinite(oof_ps).all():
        raise ValueError("OOF training propensity scores are not finite.")

    # Fit once on the full training sample for held-out test PS predictions.
    final_model = MisspecifiedPropensityModel(
        scenario=misspec,
        feature_names=list(X_train.columns),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        final_model.fit(X_train, D_train)

    warnings_seen.extend(
        str(item.message)
        for item in caught
        if issubclass(item.category, ConvergenceWarning)
    )

    test_ps = np.asarray(
        final_model.predict_ps(X_test),
        dtype=float,
    ).reshape(-1)

    if not np.isfinite(test_ps).all():
        raise ValueError("Test propensity scores are not finite.")

    # Numerical protection; keeps scores strictly inside (0, 1).
    oof_ps = np.clip(oof_ps, 0.001, 0.999)
    test_ps = np.clip(test_ps, 0.001, 0.999)

    diagnostics = {
        "ps_model_class": SCENARIO_DEFINITIONS[misspec]["model_class"],
        "n_ps_predictors": int(len(final_model.design_columns_)),
        "ps_train_min": float(oof_ps.min()),
        "ps_train_max": float(oof_ps.max()),
        "ps_train_mean": float(oof_ps.mean()),
        "ps_test_min": float(test_ps.min()),
        "ps_test_max": float(test_ps.max()),
        "ps_test_mean": float(test_ps.mean()),
        "ps_warnings": "; ".join(warnings_seen),
        "n_ps_folds": int(folds),
    }

    return oof_ps, test_ps, diagnostics


# ---------------------------------------------------------------------
# One replication
# ---------------------------------------------------------------------

def run_one_replicate(
    replication,
    structure,
    setting,
    n,
    misspec,
    generated,
    selected_row,
    split_row,
    base_seed,
):
    """Fit on train; calculate train/test metrics without saving predictions."""
    started = time.perf_counter()
    if not isinstance(generated, dict):
        raise TypeError("generated must be a dictionary.")

    X, D, Y, cate_true = validate_generated_dataset(
        generated, structure, setting, n, replication
    )
    fit_seed = int(generated["fit_seed"])

    train_idx, test_idx, split_seed, forest_params, data_hash, tuning_notes = (
        get_replication_setup(
            generated=generated,
            selected_row=selected_row,
            split_row=split_row,
            structure=structure,
            setting=setting,
            n=n,
            replication=replication,
            base_seed=base_seed,
        )
    )

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_test = X.iloc[test_idx].reset_index(drop=True)
    D_train, D_test = D[train_idx], D[test_idx]
    Y_train = Y[train_idx]
    cate_train_true = cate_true[train_idx]
    cate_test_true = cate_true[test_idx]

    e_true = generated.get("e_true")
    if e_true is None:
        e_true = generated.get("e_X")
    if e_true is not None:
        e_true = np.asarray(e_true, dtype=float).reshape(-1)
        if len(e_true) != len(X) or not np.isfinite(e_true).all():
            raise ValueError("True propensity scores are invalid.")
        e_true_train = e_true[train_idx]
        e_true_test = e_true[test_idx]
    else:
        e_true_train = e_true_test = None

    # OOF training PS for AIPW; test PS from a model fitted on all training data.
    ps_start = time.perf_counter()
    ps_hat_train, ps_hat_test, ps_diagnostics = (
        estimate_scenario_propensity_train_test(
            X_train=X_train,
            D_train=D_train,
            X_test=X_test,
            D_test=D_test,
            misspec=misspec,
            random_state=split_seed,
            n_splits=5,
        )
    )
    time_ps = time.perf_counter() - ps_start

    estimator_times = {}
    fit_start = time.perf_counter()
    predictions = fit_all_estimators(
        X_train=X_train,
        D_train=D_train,
        Y_train=Y_train,
        ps_hat_train=ps_hat_train,
        X_test=X_test,
        random_state=fit_seed,
        scenario=misspec,
        forest_params=forest_params,
        timings=estimator_times,
    )
    time_fit_all = time.perf_counter() - fit_start

    if not isinstance(predictions, dict) or set(predictions) != {"train", "test"}:
        raise TypeError(
            "fit_all_estimators() must return {'train': ..., 'test': ...}. "
            "Use the updated fit_estimators_rep_metrics.py."
        )

    missing_train = EXPECTED_ESTIMATORS - set(predictions["train"])
    missing_test = EXPECTED_ESTIMATORS - set(predictions["test"])
    if missing_train or missing_test:
        raise ValueError(
            f"Missing estimator predictions; train={sorted(missing_train)}, "
            f"test={sorted(missing_test)}."
        )

    # Propensity metrics are calculated once per replication × PS scenario,
    # not repeated for the six CATE estimators.
    ps_metrics = {}
    if e_true_train is not None:
        ps_metrics.update(ps_part_metrics(
            e_true_train, ps_hat_train, D_train, "train"
        ))
        ps_metrics.update(ps_part_metrics(
            e_true_test, ps_hat_test, D_test, "test"
        ))

    rows = []
    for estimator in ESTIMATOR_NAMES:
        cate_hat_train = np.asarray(
            predictions["train"][estimator], dtype=float
        ).reshape(-1)
        cate_hat_test = np.asarray(
            predictions["test"][estimator], dtype=float
        ).reshape(-1)

        if len(cate_hat_train) != len(train_idx) or not np.isfinite(cate_hat_train).all():
            raise ValueError(f"{estimator} returned invalid training CATE predictions.")
        if len(cate_hat_test) != len(test_idx) or not np.isfinite(cate_hat_test).all():
            raise ValueError(f"{estimator} returned invalid test CATE predictions.")

        train_metrics = cate_part_metrics(
            cate_train_true, cate_hat_train, "train"
        )
        test_metrics = cate_part_metrics(
            cate_test_true, cate_hat_test, "test"
        )
        # cate_part_metrics() prefixes every key with the data part:
        # train_bias, train_rmse, ... and test_bias, test_rmse, ... .
        # Validate against those actual names rather than unprefixed suffixes.
        expected_train_metrics = {
            f"train_{metric}" for metric in EXPECTED_CATE_METRICS
        }
        expected_test_metrics = {
            f"test_{metric}" for metric in EXPECTED_CATE_METRICS
        }
        missing_train_metrics = expected_train_metrics - set(train_metrics)
        missing_test_metrics = expected_test_metrics - set(test_metrics)
        if missing_train_metrics or missing_test_metrics:
            raise ValueError(
                f"{estimator} is missing CATE metrics: "
                f"train={sorted(missing_train_metrics)}, "
                f"test={sorted(missing_test_metrics)}"
            )

        row = {
            "replicate": int(replication),
            "seed": fit_seed,
            "fit_seed": fit_seed,
            "split_seed": int(split_seed),
            "structure": structure,
            "setting": setting,
            "n": int(n),
            "misspecification": misspec,
            "estimator": estimator,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "tuned_n_estimators": forest_params["n_estimators"],
            "tuned_min_samples_leaf": forest_params["min_samples_leaf"],
            "tuned_max_features": forest_params["max_features"],
            "data_sha256": data_hash,
            "split_sha256": str(split_row["split_sha256"]),
            "tuning_check": "ok" if not tuning_notes else "mismatch",
            "tuning_note": "; ".join(tuning_notes),
            **train_metrics,
            **test_metrics,
            "time_ps_s": round(time_ps, 3),
            "time_fit_all_s": round(time_fit_all, 3),
            "time_estimator_s": round(float(estimator_times.get(estimator, np.nan)), 3),
            "time_replicate_s": round(time.perf_counter() - started, 3),
        }

        # Store PS metrics on one row only (AIPW) in the checkpoint. They are
        # split into their own PS files after the cell finishes.
        if estimator == ESTIMATOR_NAMES[0]:
            row.update(ps_metrics)
            row.update(ps_diagnostics)
        rows.append(row)

    return rows


# ---------------------------------------------------------------------
# Checkpoint and timing helpers
# ---------------------------------------------------------------------

def _fingerprint(structure, setting, n, misspec, n_replicates, seed, noise_sd,
                 tuning_id=None):
    """Checkpoint identity: prevents reuse of old full-sample results."""
    return {
        "workflow": "train_test_replication_metrics_v3",
        "structure": structure,
        "setting": setting,
        "n": int(n),
        "scenario": misspec,
        "n_replicates": int(n_replicates),
        "base_seed": int(seed),
        "noise_sd": float(noise_sd),
        "tuning_dir": str(TUNING_DIR),
        "tuning_id": tuning_id,
        "column_layout": "test_/train_ v4",
        "estimators": list(ESTIMATOR_NAMES),
        "train_test": "saved stratified 80/20 split from tune_all.py",
        "propensity_scores": "OOF train; full-training fit for test",
        "ci_bootstrap_samples": CI_BOOTSTRAP_SAMPLES,
        "ci_native": CI_NATIVE,
    }


def _load_checkpoint(csv_path, json_path, fingerprint):
    if not RESUME or not csv_path.exists():
        for path in (csv_path, json_path):
            if path.exists():
                path.unlink()
        return pd.DataFrame()

    try:
        saved = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        saved = None

    current = json.loads(json.dumps(fingerprint, default=str))
    if saved != current:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        for path in (csv_path, json_path):
            if path.exists():
                path.replace(path.with_name(path.name + f".old_{stamp}"))
        print(
            f"  Old/incompatible checkpoint moved aside ({stamp}); "
            "starting this cell again."
        )
        return pd.DataFrame()

    frame = pd.read_csv(csv_path)
    counts = frame.groupby("replicate")["estimator"].nunique()
    complete = counts[counts == len(ESTIMATOR_NAMES)].index
    return frame[frame["replicate"].isin(complete)].drop_duplicates(
        ["replicate", "estimator"]
    )


MISMATCH_WARN_FRACTION = 0.05   # loud warning if more than 5% of a cell differs


def _log_tuning_mismatches(replicate_metrics, structure, setting, n, misspec,
                           n_replicates):
    """Write replications whose saved tuning did not match to a CSV.

    File: <this scenario's results folder>/logs/tuning_mismatches.csv
    (rewritten for the cell; one row per affected replication).
    """
    bad = replicate_metrics[replicate_metrics["tuning_check"] != "ok"]
    bad = bad.drop_duplicates("replicate")
    path = RESULTS_DIR / "logs" / "tuning_mismatches.csv"
    cols = ["structure", "setting", "n", "misspecification", "replicate",
            "fit_seed", "split_seed", "tuning_check", "tuning_note"]
    if path.is_file():
        old = pd.read_csv(path)
        same = ((old["structure"] == structure) & (old["setting"] == setting)
                & (old["n"] == int(n)) & (old["misspecification"] == misspec))
        old = old[~same]
    else:
        old = pd.DataFrame(columns=cols)
    new = bad.reindex(columns=cols)
    if len(new) or len(old) or path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.concat([old, new], ignore_index=True).to_csv(path, index=False)
    if len(bad):
        share = len(bad) / max(1, int(n_replicates))
        print(f"  tuning check: {len(bad)} of {n_replicates} replications "
              f"not 'ok' (see {path})", flush=True)
        if share > MISMATCH_WARN_FRACTION:
            print("  " + "!" * 60 + f"\n  WARNING: {share:.0%} of this cell does "
                  "not match the saved tuning. Check that N_REPLICATIONS, the "
                  "seed and the data code are the same as in tune_all.\n  "
                  + "!" * 60, flush=True)


def _fmt_time(seconds):
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return (
        f"{hours}h {minutes:02d}m {secs:02d}s"
        if hours
        else f"{minutes}m {secs:02d}s"
    )


def _append_timing(info):
    path = TIMING_DIR / "timing_log.csv"
    row = pd.DataFrame([info])

    if path.exists():
        old = pd.read_csv(path)
        keys = ["structure", "setting", "n", "scenario"]
        mask = pd.Series(True, index=old.index)
        for key in keys:
            mask &= old[key].astype(str) == str(info[key])
        row = pd.concat([old[~mask], row], ignore_index=True)

    row.to_csv(path, index=False)


# ---------------------------------------------------------------------
# One experimental cell
# ---------------------------------------------------------------------

def run_cell(
    structure,
    setting,
    n,
    misspec,
    datasets,
    selected,
    splits,
    n_jobs=N_JOBS,
    seed=BASE_SEED,
    noise_sd=NOISE_SD,
):
    """Run one design cell × PS scenario with resumable checkpoints."""
    n_replicates = len(datasets)
    started_wall = time.time()
    started_text = datetime.now().isoformat(timespec="seconds")

    stem = f"{structure}_{setting}_n{int(n)}_{misspec}"
    csv_path = CHECKPOINT_DIR / f"{stem}.csv"
    json_path = CHECKPOINT_DIR / f"{stem}.json"

    tuning_id = hashlib.sha256(
        selected.reset_index(drop=True)[
            ["replication", "fit_seed", "data_sha256", "split_sha256",
             "n_estimators", "min_samples_leaf", "max_features"]]
        .sort_values("replication").to_csv(index=False).encode()
    ).hexdigest()[:16]
    fingerprint = _fingerprint(
        structure, setting, n, misspec, n_replicates, seed, noise_sd, tuning_id
    )
    previous = _load_checkpoint(csv_path, json_path, fingerprint)
    done = (
        set(previous["replicate"].astype(int))
        if len(previous)
        else set()
    )

    if len(previous):
        previous.to_csv(csv_path, index=False)
    elif csv_path.exists():
        csv_path.unlink()

    json_path.write_text(
        json.dumps(fingerprint, indent=2, default=str),
        encoding="utf-8",
    )

    todo = [r for r in range(1, n_replicates + 1) if r not in done]
    if done:
        print(
            f"  Resuming: {len(done)}/{n_replicates} replications complete; "
            f"{len(todo)} remaining."
        )

    new_frames = []
    run_started = time.time()

    n_workers = int(n_jobs) if int(n_jobs) > 0 else (os.cpu_count() or 1)
    batch = (
        n_workers if CHECKPOINT_EVERY is None
        else max(1, int(CHECKPOINT_EVERY))
    )
    if todo:
        print(f"  Running {n_workers} replication(s) at a time "
              f"(batch size {batch}).", flush=True)

    for start in range(0, len(todo), batch):
        part = todo[start:start + batch]

        results = Parallel(
            n_jobs=n_jobs,
            backend="loky",
            verbose=0,
        )(
            delayed(run_one_replicate)(
                replication=r,
                structure=structure,
                setting=setting,
                n=int(n),
                misspec=misspec,
                generated=datasets[r - 1],
                selected_row=selected.loc[r],
                split_row=splits.loc[r],
                base_seed=seed,
            )
            for r in part
        )

        part_frame = pd.DataFrame(
            [row for replicate_rows in results for row in replicate_rows]
        )
        new_frames.append(part_frame)
        part_frame.to_csv(
            csv_path,
            mode="a",
            header=not csv_path.exists(),
            index=False,
        )

        finished_now = start + len(part)
        elapsed = time.time() - run_started
        per_rep = elapsed / finished_now
        remaining = per_rep * (len(todo) - finished_now)
        print(
            f"  replication {len(done) + finished_now}/{n_replicates} "
            f"| {per_rep:.1f}s/replication "
            f"| remaining ~ {_fmt_time(remaining)}",
            flush=True,
        )

    replicate_metrics = pd.concat(
        [previous] + new_frames,
        ignore_index=True,
    )

    if replicate_metrics.empty:
        raise RuntimeError("No replication results were produced.")

    replicate_metrics = (
        replicate_metrics
        .sort_values(["replicate", "estimator"], kind="stable")
        .reset_index(drop=True)
    )

    _log_tuning_mismatches(
        replicate_metrics, structure, setting, n, misspec, n_replicates
    )

    expected_rows = n_replicates * len(ESTIMATOR_NAMES)
    if len(replicate_metrics) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, received {len(replicate_metrics)}."
        )

    counts = replicate_metrics["estimator"].value_counts()
    for estimator in ESTIMATOR_NAMES:
        if counts.get(estimator, 0) != n_replicates:
            raise ValueError(
                f"{estimator}: expected {n_replicates} results, "
                f"found {counts.get(estimator, 0)}."
            )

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
        "wall_seconds_this_session": round(time.time() - started_wall, 1),
        "mean_seconds_per_replication": round(
            float(per_rep["time_replicate_s"].mean()), 2
        ),
        "mean_ps_seconds": round(float(per_rep["time_ps_s"].mean()), 2),
        "mean_fit_all_seconds": round(
            float(per_rep["time_fit_all_s"].mean()), 2
        ),
    }

    for estimator in ESTIMATOR_NAMES:
        key = "mean_seconds_" + estimator.replace("-", "").replace(" ", "")
        info[key] = round(float(estimator_means.get(estimator, np.nan)), 2)

    return replicate_metrics, info


# ---------------------------------------------------------------------
# Aggregate summaries
# ---------------------------------------------------------------------

def summarise_cell(replicate_metrics):
    """Aggregate train/test CATE metrics by estimator for one scenario cell."""
    summary_rows = []
    group_columns = ["structure", "setting", "n", "misspecification", "estimator"]

    for keys, group in replicate_metrics.groupby(group_columns, sort=False):
        structure, setting, n, misspec, estimator = keys
        ps_columns = [c for c in group.columns if c.startswith("ps_train_") or c.startswith("ps_test_")]
        cate_group = group.drop(columns=ps_columns, errors="ignore")
        aggregate = aggregate_train_test_metrics(cate_group, legacy_names=True)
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
        raise ValueError("Aggregated summary does not contain all six estimators.")
    return summary


def summarise_ps_cell(replicate_metrics):
    """Aggregate one PS metric row per replication, without estimator duplication."""
    ps_rows = replicate_metrics.loc[
        replicate_metrics["estimator"] == ESTIMATOR_NAMES[0]
    ].copy()
    if ps_rows.empty:
        return pd.DataFrame()

    identity = ["structure", "setting", "n", "misspecification"]
    result = {column: ps_rows.iloc[0][column] for column in identity}
    result["n_replicates"] = int(len(ps_rows))

    metric_columns = [
        c for c in ps_rows.columns
        if c.startswith("ps_train_") or c.startswith("ps_test_")
    ]
    for column in metric_columns:
        values = pd.to_numeric(ps_rows[column], errors="coerce").to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        result[f"mean_{column}"] = float(np.mean(values)) if values.size else np.nan
        result[f"sd_{column}"] = float(np.std(values, ddof=1)) if values.size > 1 else np.nan
        result[f"mcse_{column}"] = (
            result[f"sd_{column}"] / np.sqrt(values.size) if values.size > 1 else np.nan
        )
        result[f"n_valid_{column}"] = int(values.size)

    return pd.DataFrame([result])


def _write_cell_metric_files(replicate_metrics, structure, setting, n, misspec):
    """Write separate replication-level CATE and PS metric CSVs for a cell."""
    stem = f"{structure}_{setting}_n{int(n)}_{misspec}"
    metadata = [
        "replicate", "seed", "fit_seed", "split_seed", "structure", "setting",
        "n", "misspecification", "estimator", "n_train", "n_test",
        "tuned_n_estimators", "tuned_min_samples_leaf", "tuned_max_features",
        "data_sha256", "split_sha256", "tuning_check", "tuning_note",
    ]

    train_cols = metadata + [c for c in replicate_metrics.columns if c.startswith("train_")]
    test_cols = metadata + [c for c in replicate_metrics.columns if c.startswith("test_")]
    replicate_metrics[train_cols].to_csv(CATE_TRAIN_DIR / f"{stem}.csv", index=False)
    replicate_metrics[test_cols].to_csv(CATE_TEST_DIR / f"{stem}.csv", index=False)

    ps = replicate_metrics.loc[
        replicate_metrics["estimator"] == ESTIMATOR_NAMES[0]
    ].copy()
    ps_metadata = [c for c in metadata if c != "estimator"]
    train_ps_cols = ps_metadata + [c for c in ps.columns if c.startswith("ps_train_")]
    test_ps_cols = ps_metadata + [c for c in ps.columns if c.startswith("ps_test_")]
    # Include model diagnostics once in the train PS file.
    common_diagnostics = [c for c in ("ps_model_class", "n_ps_predictors", "ps_warnings", "n_ps_folds") if c in ps.columns]
    # (ps_train_min/max/mean and ps_test_min/max/mean are already included in
    # train_ps_cols / test_ps_cols, because they start with the same prefix.)
    ps[train_ps_cols + common_diagnostics].to_csv(
        PS_TRAIN_DIR / f"{stem}.csv", index=False
    )
    ps[test_ps_cols + common_diagnostics].to_csv(
        PS_TEST_DIR / f"{stem}.csv", index=False
    )


def _write_split_information(structure, setting, n, selected, splits):
    """Save one row per replication for a design cell; shared by all PS scenarios."""
    label = cell_label(structure, setting, n)
    path = SPLIT_DIR / f"{label}.csv"
    if path.exists():
        return
    cols = [c for c in ("structure", "setting", "n", "replication", "base_seed", "fit_seed", "split_seed", "n_train", "n_test", "data_sha256", "split_sha256") if c in selected.columns]
    # The tuning DataFrames are indexed by replication while also retaining
    # a normal "replication" column (set_index(..., drop=False)). Reset both
    # indexes before merging so pandas sees an unambiguous column key.
    selected_clean = selected.reset_index(drop=True)
    splits_clean = splits.reset_index(drop=True)

    split_cols = [
        c for c in ("replication", "test_rows")
        if c in splits_clean.columns
    ]

    if "replication" not in selected_clean.columns:
        raise ValueError(
            "selected tuning data is missing the 'replication' column."
        )
    if "replication" not in split_cols:
        raise ValueError(
            "saved split data is missing the 'replication' column."
        )

    info = selected_clean[cols].merge(
        splits_clean[split_cols],
        on="replication",
        how="inner",
        validate="one_to_one",
    )
    info.to_csv(path, index=False)


# ---------------------------------------------------------------------
# Main Monte Carlo runner
# ---------------------------------------------------------------------

def run_monte_carlo(
    n_replications,
    sample_sizes=None,
    covariate_settings=None,
    outcome_settings=None,
    misspecification_scenarios=None,
    random_seed=None,
    n_jobs=None,
    noise_sd=NOISE_SD,
):
    """Run the configured Monte Carlo experiment."""
    # Rebuild output paths from RESULTS_DIR at run time. main.py may also
    # provide an explicit SUMMARY_DIR / SUMMARY_CSV (for example, its
    # scenario-specific metrics folder); preserve those explicit paths.
    global SUMMARY_DIR, SUMMARY_CSV, RAW_DIR, TUNING_DIR
    global METRICS_DIR, CATE_TRAIN_DIR, CATE_TEST_DIR
    global PS_TRAIN_DIR, PS_TEST_DIR, SPLIT_DIR, CHECKPOINT_DIR, TIMING_DIR

    default_results_dir = PROJECT_ROOT / "results" / "main_experiments_train_test"
    default_summary_dir = default_results_dir / "summary"
    default_summary_csv = default_summary_dir / "all_metrics_long.csv"

    # If only RESULTS_DIR was redirected, move the default summary paths too.
    # If main.py already supplied its own summary paths, do not overwrite them.
    if RESULTS_DIR != default_results_dir:
        if SUMMARY_DIR == default_summary_dir:
            SUMMARY_DIR = RESULTS_DIR / "summary"
        if SUMMARY_CSV == default_summary_csv:
            SUMMARY_CSV = SUMMARY_DIR / "all_metrics_long.csv"

    RAW_DIR = RESULTS_DIR / "raw"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR = RESULTS_DIR / "metrics"
    CATE_TRAIN_DIR = METRICS_DIR / "cate_train"
    CATE_TEST_DIR = METRICS_DIR / "cate_test"
    PS_TRAIN_DIR = METRICS_DIR / "propensity_train"
    PS_TEST_DIR = METRICS_DIR / "propensity_test"
    SPLIT_DIR = RESULTS_DIR / "splits"
    CHECKPOINT_DIR = RESULTS_DIR / "checkpoints"
    TIMING_DIR = RESULTS_DIR / "timing"
    for folder in (
        SUMMARY_DIR, METRICS_DIR, CATE_TRAIN_DIR, CATE_TEST_DIR,
        PS_TRAIN_DIR, PS_TEST_DIR, SPLIT_DIR, CHECKPOINT_DIR, TIMING_DIR
    ):
        folder.mkdir(parents=True, exist_ok=True)

    sample_sizes = list(
        SAMPLE_SIZES if sample_sizes is None else sample_sizes
    )
    covariate_settings = list(
        COVARIATE_SCENARIOS
        if covariate_settings is None
        else covariate_settings
    )
    outcome_settings = list(
        OUTCOME_SETTINGS if outcome_settings is None else outcome_settings
    )
    n_replications = int(n_replications)
    if n_replications < 1:
        raise ValueError("n_replications must be a positive integer.")

    # Use the replication count supplied by main.py to locate tune_all outputs.
    TUNING_DIR = PROJECT_ROOT / "results" / f"tuning_reps{n_replications}"
    misspecification_scenarios = list(
        DEFAULT_PS_SCENARIOS
        if misspecification_scenarios is None
        else misspecification_scenarios
    )
    random_seed = BASE_SEED if random_seed is None else int(random_seed)
    n_jobs = N_JOBS if n_jobs is None else int(n_jobs)

    if random_seed != BASE_SEED:
        raise ValueError(
            "The main run seed must match tune_all.py BASE_SEED=42."
        )
    if float(noise_sd) != float(NOISE_SD):
        raise ValueError(
            "The main run noise_sd must match tune_all.py NOISE_SD."
        )
    if outcome_settings != OUTCOME_SETTINGS:
        raise ValueError(
            "The outcome settings must match the tuning design: "
            f"{OUTCOME_SETTINGS}."
        )
    if covariate_settings != COVARIATE_SCENARIOS:
        raise ValueError(
            "The structure order must match tune_all.py: "
            f"{COVARIATE_SCENARIOS}."
        )
    if sample_sizes != SAMPLE_SIZES:
        raise ValueError(
            "The sample-size order must match tune_all.py: "
            f"{SAMPLE_SIZES}."
        )
    if n_jobs == 0:
        raise ValueError("n_jobs cannot be zero.")
    if not misspecification_scenarios:
        raise ValueError("At least one PS scenario must be selected.")

    unknown = set(misspecification_scenarios) - set(SCENARIO_DEFINITIONS)
    if unknown:
        raise ValueError(f"Unknown PS scenarios: {sorted(unknown)}")

    total_cells = (
        len(covariate_settings)
        * len(outcome_settings)
        * len(sample_sizes)
        * len(misspecification_scenarios)
    )

    print("=" * 76)
    print("CATE PROPENSITY-SCORE MISSPECIFICATION MONTE CARLO")
    print(f"Structures: {covariate_settings}")
    print(f"Outcome settings: {outcome_settings}")
    print(f"Sample sizes: {sample_sizes}")
    print(f"PS scenarios: {misspecification_scenarios}")
    print(f"Replications per design cell: {n_replications}")
    print(f"Estimators: {ESTIMATOR_NAMES}")
    print(f"Workers: {n_jobs}")
    print(f"Tuning inputs: {TUNING_DIR}")
    print(f"Results: {RESULTS_DIR}")
    print("Evaluation: train/test replication-level metrics; CI/coverage disabled")
    print("=" * 76, flush=True)

    if not TUNING_DIR.is_dir():
        raise FileNotFoundError(
            f"Tuning directory does not exist:\n{TUNING_DIR}\n"
            "Run simulation.tune_all first."
        )

    run_started_wall = time.time()
    run_started_text = datetime.now().isoformat(timespec="seconds")

    if SUMMARY_CSV.exists():
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        backup = SUMMARY_DIR / f"all_metrics_long_backup_{timestamp}.csv"
        SUMMARY_CSV.replace(backup)
        print(f"Previous summary backed up to: {backup}")

    all_summaries = []
    all_ps_summaries = []
    completed_cells = 0

    # One generator for the entire run. Keep the same loop order as tune_all.
    rng = np.random.default_rng(random_seed)

    for structure in covariate_settings:
        for setting in outcome_settings:
            for n in sample_sizes:
                print(
                    f"\nGenerating datasets: {structure}, {setting}, n={n}",
                    flush=True,
                )

                # Generate each cell exactly once, then reuse across PS scenarios.
                datasets = generate_cell_datasets(
                    rng=rng,
                    structure=structure,
                    setting=setting,
                    n=n,
                    n_replicates=n_replications,
                    noise_sd=noise_sd,
                )

                selected, splits = load_cell_tuning(
                    structure, setting, n, n_replications
                )

                _write_split_information(structure, setting, n, selected, splits)

                # Early look at how many regenerated datasets differ from the
                # saved tuning records (never stops the run).
                n_diff = 0
                for replication, generated in enumerate(datasets, start=1):
                    *_, notes = get_replication_setup(
                        generated=generated,
                        selected_row=selected.loc[replication],
                        split_row=splits.loc[replication],
                        structure=structure,
                        setting=setting,
                        n=n,
                        replication=replication,
                        base_seed=random_seed,
                    )
                    n_diff += bool(notes)
                print(
                    f"Saved tuning check: {n_replications - n_diff} of "
                    f"{n_replications} replications match "
                    f"({n_diff} will be logged as mismatch).", flush=True,
                )

                for misspec in misspecification_scenarios:
                    completed_cells += 1
                    cell_started = time.time()

                    print(
                        f"\nCell {completed_cells}/{total_cells}: "
                        f"{structure}, {setting}, n={n}, PS={misspec}",
                        flush=True,
                    )

                    replicate_metrics, cell_info = run_cell(
                        structure=structure,
                        setting=setting,
                        n=n,
                        misspec=misspec,
                        datasets=datasets,
                        selected=selected,
                        splits=splits,
                        n_jobs=n_jobs,
                        seed=random_seed,
                        noise_sd=noise_sd,
                    )
                    _append_timing(cell_info)

                    cell_summary = summarise_cell(replicate_metrics)
                    ps_summary = summarise_ps_cell(replicate_metrics)
                    _write_cell_metric_files(
                        replicate_metrics, structure, setting, n, misspec
                    )

                    cell_summary.to_csv(
                        SUMMARY_CSV, mode="a",
                        header=not SUMMARY_CSV.exists(), index=False,
                    )
                    all_summaries.extend(cell_summary.to_dict(orient="records"))
                    if not ps_summary.empty:
                        all_ps_summaries.extend(ps_summary.to_dict(orient="records"))

                    print(
                        f"Cell finished in {_fmt_time(time.time() - cell_started)}. "
                        f"Saved {len(cell_summary)} summary rows.",
                        flush=True,
                    )

    final_results = pd.DataFrame(all_summaries)
    if not final_results.empty:
        final_results.to_csv(SUMMARY_DIR / "aggregated_metrics.csv", index=False)
        final_results.to_csv(SUMMARY_DIR / "train_test_comparison.csv", index=False)
    if all_ps_summaries:
        pd.DataFrame(all_ps_summaries).to_csv(
            SUMMARY_DIR / "propensity_score_summary.csv", index=False
        )
    total_wall = time.time() - run_started_wall

    (TIMING_DIR / "run_timing.json").write_text(
        json.dumps(
            {
                "started_at": run_started_text,
                "finished_at": datetime.now().isoformat(timespec="seconds"),
                "wall_seconds_this_session": round(total_wall, 1),
                "wall_time_this_session": _fmt_time(total_wall),
                "cells": completed_cells,
                "replications_per_cell": n_replications,
                "note": (
                    "Each cell uses the per-replication tuning settings and "
                    "saved train/test split produced by tune_all.py."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nTotal time this session: {_fmt_time(total_wall)}")
    print("Monte Carlo simulation completed.")
    print(f"Summary: {SUMMARY_CSV.resolve()}")
    print(f"Summary rows produced this session: {len(final_results)}")

    return final_results


