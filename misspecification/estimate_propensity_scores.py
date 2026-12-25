"""
estimate_propensity_scores.py

Estimate propensity scores for the Logistic Regression scenarios using
(unpenalised) Logistic Regression, one fit per dataset and scenario.

RF and SVM scenarios are intentionally excluded here because this standalone
script is a Logistic Regression diagnostic. The Monte Carlo implementation
uses the model_class field in build_ps_scenarios.py and _ps_wrapper.py.

Scenarios (defined in build_ps_scenarios.py):

    S01    Correct specification

    S02    Omit confounder X4

    S03    Omit treatment-only variable X7

    S04_1  Omit confounder x confounder interaction (X1_X2)
    S04_2  Omit confounder x treatment-only interaction (X3_X6)
    S04_3  Omit all interactions

    S05    Add irrelevant outcome-only predictor X8

INPUT:
    Data Generation/generated_datasets/
    misspecification/misspecification_scenarios/dm/

OUTPUT:
    misspecification/misspecification_scenarios/estimation_values/
        <dataset_name>/S01.csv ... S05.csv
        fitted_models/
        model_metadata/
        estimation_metrics.csv
        model_coefficients.csv
        estimation_failures.csv
        run_metadata.json

Each estimated CSV preserves the original dataset and adds:
    e_hat       Full-sample fitted propensity score

No cross-validation / cross-fitting is used: this is a simulation, and
the true propensity score is known, so the full-sample fit is compared
directly with the true e_X.

Predictors are standardised inside the fit to aid convergence. Saved
coefficients are converted back to the original covariate scale.

This script does not generate Monte Carlo replications.
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\MCS\Desktop\reserch code"
    r"\An-Empirical-Comparison-of-Propensity-Score-Misspecification-on-CATE-Estimation-Across-Causal-ML"
)

DATASETS_DIR = (
    PROJECT_DIR / "Data Generation" / "generated_datasets"
)

MISSPECIFICATION_DIR = (
    PROJECT_DIR / "misspecification" / "misspecification_scenarios"
)

DESIGN_MATRICES_DIR = MISSPECIFICATION_DIR / "dm"

ESTIMATION_DIR = MISSPECIFICATION_DIR / "estimation_values"

MODEL_DIR = ESTIMATION_DIR / "fitted_models"

METADATA_DIR = ESTIMATION_DIR / "model_metadata"


# ============================================================
# 2. SCENARIO DEFINITIONS
# ============================================================

# Single source of truth for scenario definitions.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_ps_scenarios import SCENARIO_DEFINITIONS  # noqa: E402

# This standalone diagnostic script fits Logistic Regression only.
# Do not label RF/SVM scenarios as logistic estimates; those model classes
# are fitted by the Monte Carlo implementation in _ps_wrapper.py.
SCENARIOS = [
    sid for sid, spec in SCENARIO_DEFINITIONS.items()
    if spec["model_class"] == "logit"
]

SCENARIO_DESCRIPTIONS = {
    sid: spec["description"] for sid, spec in SCENARIO_DEFINITIONS.items()
}

# Exact expected predictor order for each scenario (main effects, then
# interactions), as built by build_ps_scenarios.py.
EXPECTED_PREDICTORS = {
    sid: (
        SCENARIO_DEFINITIONS[sid]["main_effects"]
        + SCENARIO_DEFINITIONS[sid]["interactions"]
    )
    for sid in SCENARIOS
}


# ============================================================
# 3. MODEL SETTINGS
# ============================================================

RANDOM_STATE = 42

# C=np.inf gives an unpenalised (maximum-likelihood) logistic regression.
#C controls the strength of regularisation in logistic regression.
# In scikit-learn, a smaller C means stronger regularisation.
# A larger C means weaker regularisation.
# C = np.inf means no regularisation (unpenalised logistic regression).

MODEL_SETTINGS = {
    "C": np.inf,
    "solver": "lbfgs",
    "max_iter": 5000,
    "fit_intercept": True,
    "random_state": RANDOM_STATE,
}

# JSON-safe copy (JSON has no standard representation of infinity).
MODEL_SETTINGS_JSON = {
    key: ("inf" if value == np.inf else value)
    for key, value in MODEL_SETTINGS.items()
}

#Before fitting logistic regression, our code standardises the covariates.
#We standardise covariates mainly to put variables on comparable scales and improve the numerical stability of logistic regression estimation.
#The problem: Logistic regression now estimates coefficients for (Z_1), but we may want coefficients for the original (X_1).
#We can compare the true coefficients with the estimated coefficients after converting them back to the original scale.

def make_model() -> Pipeline:
    """Return a fresh standardise-then-logistic-regression pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("logit", LogisticRegression(**MODEL_SETTINGS)),
    ])


def original_scale_coefficients(
    model: Pipeline,
) -> tuple[float, np.ndarray]:
    """
    Convert coefficients fitted on standardised predictors back to the
    original covariate scale.

    z = (x - mean) / scale
    logit = b0 + sum(b_j z_j)
          = (b0 - sum(b_j mean_j / scale_j)) + sum((b_j / scale_j) x_j)
    """
    scaler = model.named_steps["scaler"]
    logit = model.named_steps["logit"]

    coefficients = logit.coef_[0] / scaler.scale_
    intercept = float(
        logit.intercept_[0]
        - np.sum(logit.coef_[0] * scaler.mean_ / scaler.scale_)
    )

    return intercept, coefficients


# ============================================================
# 4. VALIDATE SCENARIO DEFINITIONS
# ============================================================

#This function is used to check whether our propensity score misspecification scenarios are correctly defined before running the simulation
#We have several scenarios (S01, S02, S03, etc.). Each scenario has a specific set of predictors that should be included in its estimated propensity score model
#This function checks two things:
                   #1. Whether every scenario has an expected predictor definition
                   #2. Whether any scenario contains duplicate predictors

#This function checks only scenario-name consistency and duplicate predictors. 
#It does not verify whether the predictors are scientifically correct for each scenario
#For example, it will not detect that S02 accidentally omitted (X_7) instead of (X_4)

def validate_scenarios() -> None:
    """Check predictor definitions before processing any datasets."""

    #A set stores unique elements. It allows the function to compare scenario names without considering their order.
    if set(SCENARIOS) != set(EXPECTED_PREDICTORS):
        raise ValueError(
            "Scenario list and expected predictor definitions disagree."
        )

    #Loop through all scenarios and check for duplicate predictors in each scenario's expected predictor list. If duplicates are found, raise a ValueError.
    for scenario in SCENARIOS:
        predictors = EXPECTED_PREDICTORS[scenario]

        if len(predictors) != len(set(predictors)):
            raise ValueError(f"Duplicate predictors in {scenario}.")


# ============================================================
# 5. FIND AND MATCH DATASETS
# ============================================================
#These two functions help our simulation code locate the correct generated datasets and match each dataset to its corresponding design-matrix folder.
#This function searches for all generated dataset CSV files inside our datasets directory, including files stored in subfolders.It returns a list of file paths.


def find_datasets() -> list[Path]:
    """Find generated datasets, including those in subfolders."""

    #Check whether the dataset directory exists. 
    #If it does not exist, raise a FileNotFoundError with a message indicating that the generated datasets directory was not found.
    if not DATASETS_DIR.exists():
        raise FileNotFoundError(
            f"Generated datasets directory not found:\n{DATASETS_DIR}"
        )

    #Search for all CSV files in the datasets directory and its subdirectories that match the pattern "dataset_*.csv"
    #rglob() searches recursively, meaning it searches the main directory and all its subdirectories
    #sorted() sorts the resulting file paths alphabetically
    files = sorted(DATASETS_DIR.rglob("dataset_*.csv"))

    #Exclude summary files
    files = [
        path for path in files
        if "summary" not in path.stem.lower()
    ]

    #Check whether any datasets were found. If no datasets were found, raise a FileNotFoundError with
    # a message indicating that no generated dataset CSV files were found in the datasets directory
    if not files:
        raise FileNotFoundError(
            f"No generated dataset CSV files found in:\n{DATASETS_DIR}"
        )

    # Reject ambiguous filenames.
    by_name: dict[str, list[Path]] = {}

    for path in files:
        by_name.setdefault(path.name.lower(), []).append(path)

    #Identify duplicate filenames
    #This checks whether the same filename exists in different folders
    #This keeps only filenames that occur more than once
    duplicates = {
        name: paths
        for name, paths in by_name.items()
        if len(paths) > 1
    }

    #Raise an error if duplicates exist
    #If duplicate filenames are found, the program stops and displays their locations.
    if duplicates:
        details = {
            name: [str(path) for path in paths]
            for name, paths in duplicates.items()
        }
        raise ValueError(
            f"Duplicate dataset filenames found: {details}"
        )

    return files

#This function matches a design-matrix folder name with its corresponding generated dataset
def find_source_dataset(
    folder_name: str,
    dataset_files: list[Path],
) -> Path:
    """Match cor_S2_2500 to dataset_correlated_S2_n2500.csv."""

    #Extract information from the folder name
    #This uses a regular expression to check whether the folder name follows the expected format
    #re.fullmatch() requires the entire folder name to match the pattern
    #re.IGNORECASE allows uppercase and lowercase letters
    match = re.fullmatch(
        r"(cor|ind)_(S2)_(500|2500|5000)",
        folder_name,
        flags=re.IGNORECASE,
    )

    #Check whether the folder name is valid
    if match is None:
        raise ValueError(
            f"Unrecognized design-matrix folder name: {folder_name}"
        )

    structure_code, setting, sample_size = match.groups()

    structure = (
        "correlated"
        if structure_code.lower() == "cor"
        else "independent"
    )

    expected_name = (
        f"dataset_{structure}_{setting.upper()}_n{sample_size}.csv"
    )

    matches = [
        path for path in dataset_files
        if path.name.lower() == expected_name.lower()
    ]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one source dataset named "
            f"{expected_name}; found {len(matches)}."
        )

    return matches[0]


# ============================================================
# 6. GENERAL HELPERS
# ============================================================
#These functions are used for saving simulation results and managing output files. The first function saves metadata in JSON format, 
# including NumPy values and Path objects. 
def save_json(path: Path, content: dict) -> None:
    """Save JSON while supporting NumPy values and Path objects."""

    def convert(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        raise TypeError(
            f"Cannot serialize {type(value).__name__}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(content, file, indent=2, default=convert)


def clear_case_outputs(dataset_name: str, scenario: str) -> None:
    """Delete outputs from any earlier run of this dataset/scenario."""

    stale_files = [
        ESTIMATION_DIR / dataset_name / f"{scenario}.csv",
        MODEL_DIR / f"{dataset_name}_{scenario}.joblib",
        METADATA_DIR / f"{dataset_name}_{scenario}.json",
    ]

    for path in stale_files:
        path.unlink(missing_ok=True)


def validate_design_matrix(
    original: pd.DataFrame,
    design: pd.DataFrame,
    scenario: str,
) -> list[str]:
    """
    Validate exact columns and row-by-row alignment.

    Each design-matrix column is compared with the corresponding
    source covariate or interaction calculated from the original
    dataset. This detects row-order mismatches when the values
    uniquely identify the rows sufficiently for the included terms.
    """

    expected = EXPECTED_PREDICTORS[scenario]
    actual = design.columns.tolist()

    if actual != expected:
        raise ValueError(
            f"{scenario}: incorrect design-matrix columns/order.\n"
            f"Expected: {expected}\n"
            f"Found:    {actual}\n"
            "Regenerate design matrices using build_ps_scenarios.py."
        )

    for column in expected:
        if "_" not in column:
            expected_values = pd.to_numeric(
                original[column], errors="raise"
            ).to_numpy(dtype=float)
        else:
            variable_a, variable_b = column.split("_")
            expected_values = (
                pd.to_numeric(
                    original[variable_a], errors="raise"
                ).to_numpy(dtype=float)
                *
                pd.to_numeric(
                    original[variable_b], errors="raise"
                ).to_numpy(dtype=float)
            )

        actual_values = pd.to_numeric(
            design[column], errors="raise"
        ).to_numpy(dtype=float)

        if not np.allclose(
            expected_values,
            actual_values,
            rtol=1e-10,
            atol=1e-12,
            equal_nan=False,
        ):
            raise ValueError(
                f"{scenario}: design-matrix column '{column}' "
                "does not match the source dataset row by row. "
                "Check row order and regenerate the design matrix."
            )

    values = design.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{scenario}: design matrix contains non-finite values."
        )

    return expected.copy()

"""
The function get_binary_treatment() validates the treatment variable D in our original simulation dataset and returns it as a NumPy integer array.

In our causal inference simulation:
   (D=1): Treated group.
   (D=0): Control group.
The function ensures that the treatment variable is correctly formatted before it is used by estimators such as PSM, IPW, AIPW, X-Learner, R-Learner and DR-Learner.

Why is this important?
our simulation requires treatment assignment (D) to estimate treatment effects.
Without this variable, the estimation procedures cannot distinguish treated and control observations.

"""

def get_binary_treatment(original: pd.DataFrame) -> np.ndarray:
    """Validate and return the binary treatment variable."""

    if "D" not in original.columns:
        raise ValueError("Original dataset is missing treatment column D.")

    treatment_series = pd.to_numeric(original["D"], errors="raise")

    if treatment_series.isna().any():
        raise ValueError("Treatment column D contains missing values.")

    treatment = treatment_series.to_numpy(dtype=float)

    if not np.isfinite(treatment).all():
        raise ValueError("Treatment column D contains non-finite values.")

    if not set(np.unique(treatment)).issubset({0.0, 1.0}):
        raise ValueError("Treatment D must contain only 0 and 1.")

    treatment = treatment.astype(int)

    if len(np.unique(treatment)) != 2:
        raise ValueError(
            "Both treatment groups (D=0 and D=1) are required."
        )

    return treatment


# ============================================================
# 7. PROPENSITY-SCORE METRICS
# ============================================================
"""
The function calculate_metrics() evaluates the accuracy and diagnostic performance of the estimated propensity scores 
by comparing them with the true propensity scores and observed treatment assignments.



"""
def calculate_metrics(
    true_ps: np.ndarray,
    estimated_ps: np.ndarray,
    treatment: np.ndarray,
    prefix: str,
) -> dict:
    """Calculate propensity-score accuracy and treatment prediction metrics."""

    names = [
        "bias_vs_true_ps",
        "mae_vs_true_ps",
        "rmse_vs_true_ps",
        "correlation_vs_true_ps",
        "treatment_auc",
        "treatment_brier",
        "min_ps",
        "max_ps",
        "fraction_below_005",
        "fraction_above_095",
    ]

    result = {f"{prefix}_{name}": np.nan for name in names}

    valid = (
        np.isfinite(true_ps)
        & np.isfinite(estimated_ps)
        & np.isfinite(treatment)
    )

    true_ps = true_ps[valid]
    estimated_ps = estimated_ps[valid]
    treatment = treatment[valid]

    if len(estimated_ps) == 0:
        return result

    difference = estimated_ps - true_ps

    result[f"{prefix}_bias_vs_true_ps"] = float(np.mean(difference))
    result[f"{prefix}_mae_vs_true_ps"] = float(
        mean_absolute_error(true_ps, estimated_ps)
    )
    result[f"{prefix}_rmse_vs_true_ps"] = float(
        np.sqrt(np.mean(difference ** 2))
    )

    if (
        len(estimated_ps) > 1
        and np.std(true_ps) > 0
        and np.std(estimated_ps) > 0
    ):
        result[f"{prefix}_correlation_vs_true_ps"] = float(
            np.corrcoef(true_ps, estimated_ps)[0, 1]
        )

    if len(np.unique(treatment)) == 2:
        result[f"{prefix}_treatment_auc"] = float(
            roc_auc_score(treatment, estimated_ps)
        )

    result[f"{prefix}_treatment_brier"] = float(
        np.mean((estimated_ps - treatment) ** 2)
    )
    result[f"{prefix}_min_ps"] = float(np.min(estimated_ps))
    result[f"{prefix}_max_ps"] = float(np.max(estimated_ps))
    result[f"{prefix}_fraction_below_005"] = float(
        np.mean(estimated_ps < 0.05)
    )
    result[f"{prefix}_fraction_above_095"] = float(
        np.mean(estimated_ps > 0.95)
    )

    return result


# ============================================================
# 8. ESTIMATE ONE DATASET / ONE SCENARIO
# ============================================================

def estimate_one_case(
    dataset_path: Path,
    dataset_name: str,
    scenario: str,
) -> tuple[dict, list[dict]]:
    """Fit the propensity-score model for one dataset and scenario."""

    # Remove outputs from any earlier run so a failure cannot
    # leave stale files behind.
    clear_case_outputs(dataset_name, scenario)

    design_path = (
        DESIGN_MATRICES_DIR / dataset_name / f"{scenario}.csv"
    )

    if not design_path.exists():
        raise FileNotFoundError(
            f"Design matrix not found: {design_path}"
        )

    original = pd.read_csv(dataset_path)
    design = pd.read_csv(design_path)

    if original.empty:
        raise ValueError(f"Source dataset is empty: {dataset_path}")

    if len(original) != len(design):
        raise ValueError(
            f"Row-count mismatch: source has {len(original)} rows, "
            f"design matrix has {len(design)} rows."
        )

    predictors = validate_design_matrix(original, design, scenario)
    X = design[predictors].copy()
    treatment = get_binary_treatment(original)

    if "e_X" not in original.columns:
        raise ValueError(
            f"Source dataset {dataset_path.name} is missing e_X."
        )

    true_ps = pd.to_numeric(
        original["e_X"], errors="raise"
    ).to_numpy(dtype=float)

    if not np.isfinite(true_ps).all():
        raise ValueError("True propensity scores e_X are non-finite.")

    if np.any((true_ps < 0) | (true_ps > 1)):
        raise ValueError("True propensity scores must lie in [0, 1].")

    # --------------------------------------------------------
    # A. Fit full-sample Logistic Regression
    # --------------------------------------------------------

    full_model = make_model()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        full_model.fit(X, treatment)

    convergence_warnings = [
        str(item.message)
        for item in caught
        if issubclass(item.category, ConvergenceWarning)
    ]

    class_one_position = list(full_model.classes_).index(1)
    e_hat = full_model.predict_proba(X)[:, class_one_position]

    all_convergence_warnings = convergence_warnings

    # --------------------------------------------------------
    # B. Save estimated dataset
    # --------------------------------------------------------

    output_dataset_dir = ESTIMATION_DIR / dataset_name
    output_dataset_dir.mkdir(parents=True, exist_ok=True)

    saved_data = original.copy()
    saved_data["e_hat"] = e_hat

    output_path = output_dataset_dir / f"{scenario}.csv"
    saved_data.to_csv(output_path, index=False)

    # --------------------------------------------------------
    # C. Save fitted model and predictor order
    # --------------------------------------------------------

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / f"{dataset_name}_{scenario}.joblib"

    joblib.dump(
        {
            "model": full_model,
            "predictor_names": predictors,
            "dataset_name": dataset_name,
            "scenario": scenario,
            "scenario_description": SCENARIO_DESCRIPTIONS[scenario],
            "treatment_column": "D",
            "true_ps_column": "e_X",
            "estimated_ps_column": "e_hat",
            "model_settings": MODEL_SETTINGS_JSON,
            "standardised_predictors": True,
            "sklearn_version": sklearn.__version__,
        },
        model_path,
    )

    # --------------------------------------------------------
    # D. Save coefficients (original covariate scale)
    # --------------------------------------------------------

    intercept, coefficients = original_scale_coefficients(full_model)

    coefficient_rows = [
        {
            "dataset": dataset_name,
            "scenario": scenario,
            "scenario_description": SCENARIO_DESCRIPTIONS[scenario],
            "term": "INTERCEPT",
            "coefficient": intercept,
            "n_observations": len(treatment),
            "n_predictors": len(predictors),
        }
    ]

    for term, coefficient in zip(predictors, coefficients):
        coefficient_rows.append({
            "dataset": dataset_name,
            "scenario": scenario,
            "scenario_description": SCENARIO_DESCRIPTIONS[scenario],
            "term": term,
            "coefficient": float(coefficient),
            "n_observations": len(treatment),
            "n_predictors": len(predictors),
        })

    # --------------------------------------------------------
    # E. Calculate metrics and convergence status
    # --------------------------------------------------------

    metrics = {
        "dataset": dataset_name,
        "scenario": scenario,
        "scenario_description": SCENARIO_DESCRIPTIONS[scenario],
        "source_dataset": dataset_path.name,
        "n_observations": len(treatment),
        "n_treated": int(np.sum(treatment == 1)),
        "n_control": int(np.sum(treatment == 0)),
        "n_predictors": len(predictors),
        "predictors": ";".join(predictors),
        "convergence_warning": bool(convergence_warnings),
        "convergence_warning_details": " | ".join(
            all_convergence_warnings
        ),
        "model_file": str(model_path.relative_to(ESTIMATION_DIR)),
        "estimated_dataset": str(
            output_path.relative_to(ESTIMATION_DIR)
        ),
    }

    metrics.update(
        calculate_metrics(true_ps, e_hat, treatment, "in_sample")
    )

    # --------------------------------------------------------
    # F. Save model metadata
    # --------------------------------------------------------

    METADATA_DIR.mkdir(parents=True, exist_ok=True)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset_name,
        "source_dataset": str(dataset_path),
        "design_matrix": str(design_path),
        "scenario": scenario,
        "scenario_description": SCENARIO_DESCRIPTIONS[scenario],
        "predictors": predictors,
        "estimator": (
            "sklearn Pipeline: StandardScaler + "
            "unpenalised LogisticRegression"
        ),
        "model_settings": MODEL_SETTINGS_JSON,
        "sklearn_version": sklearn.__version__,
        "n_observations": len(treatment),
        "n_treated": int(np.sum(treatment == 1)),
        "n_control": int(np.sum(treatment == 0)),
        "convergence_warnings": convergence_warnings,
        "model_file": str(model_path.relative_to(ESTIMATION_DIR)),
        "output_dataset": str(output_path.relative_to(ESTIMATION_DIR)),
    }

    save_json(
        METADATA_DIR / f"{dataset_name}_{scenario}.json",
        metadata,
    )

    return metrics, coefficient_rows


# ============================================================
# 9. MAIN
# ============================================================

def main() -> None:
    validate_scenarios()

    ESTIMATION_DIR.mkdir(parents=True, exist_ok=True)

    if not DESIGN_MATRICES_DIR.exists():
        raise FileNotFoundError(
            "Design matrices were not found. Run build_ps_scenarios.py first:\n"
            f"{DESIGN_MATRICES_DIR}"
        )

    dataset_files = find_datasets()

    valid_folder_pattern = re.compile(
        r"(cor|ind)_S2_(500|2500|5000)",
        flags=re.IGNORECASE,
    )

    design_folders = sorted(
        folder
        for folder in DESIGN_MATRICES_DIR.iterdir()
        if folder.is_dir()
        and valid_folder_pattern.fullmatch(folder.name)
    )

    if not design_folders:
        raise FileNotFoundError(
            f"No recognized design-matrix folders found in:\n"
            f"{DESIGN_MATRICES_DIR}"
        )

    metrics_rows = []
    coefficient_rows = []
    failures = []

    for folder in design_folders:
        dataset_name = folder.name

        try:
            dataset_path = find_source_dataset(
                dataset_name, dataset_files
            )
        except Exception as exc:
            print(f"\n[DATASET MATCH FAILED] {dataset_name}: {exc}")
            failures.append({
                "dataset": dataset_name,
                "scenario": "",
                "error": repr(exc),
            })
            continue

        print(f"\nProcessing dataset: {dataset_name}")
        print(f"Source: {dataset_path.name}")

        for scenario in SCENARIOS:
            try:
                metrics, coefficients = estimate_one_case(
                    dataset_path=dataset_path,
                    dataset_name=dataset_name,
                    scenario=scenario,
                )

                metrics_rows.append(metrics)
                coefficient_rows.extend(coefficients)

                print(f"  [OK] {scenario}")

            except Exception as exc:
                # Remove any partial outputs from this failed case.
                clear_case_outputs(dataset_name, scenario)

                print(f"  [FAILED] {scenario}: {exc}")
                failures.append({
                    "dataset": dataset_name,
                    "scenario": scenario,
                    "error": repr(exc),
                })

    # --------------------------------------------------------
    # Save combined reports
    # --------------------------------------------------------

    pd.DataFrame(metrics_rows).to_csv(
        ESTIMATION_DIR / "estimation_metrics.csv",
        index=False,
    )

    pd.DataFrame(coefficient_rows).to_csv(
        ESTIMATION_DIR / "model_coefficients.csv",
        index=False,
    )

    pd.DataFrame(
        failures,
        columns=["dataset", "scenario", "error"],
    ).to_csv(
        ESTIMATION_DIR / "estimation_failures.csv",
        index=False,
    )

    run_metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "project_dir": str(PROJECT_DIR),
        "datasets_dir": str(DATASETS_DIR),
        "design_matrices_dir": str(DESIGN_MATRICES_DIR),
        "estimation_output_dir": str(ESTIMATION_DIR),
        "estimator": "StandardScaler + unpenalised LogisticRegression",
        "model_settings": MODEL_SETTINGS_JSON,
        "scenarios": SCENARIOS,
        "scenario_descriptions": SCENARIO_DESCRIPTIONS,
        "expected_predictors": EXPECTED_PREDICTORS,
        "random_state": RANDOM_STATE,
        "source_dataset_count": len(dataset_files),
        "design_matrix_folder_count": len(design_folders),
        "successful_cases": len(metrics_rows),
        "failed_cases": len(failures),
        "sklearn_version": sklearn.__version__,
    }

    save_json(
        ESTIMATION_DIR / "run_metadata.json",
        run_metadata,
    )

    print("\n" + "=" * 65)
    print("PROPENSITY-SCORE ESTIMATION FINISHED")
    print(f"Scenarios          : {len(SCENARIOS)}")
    print(f"Successful cases   : {len(metrics_rows)}")
    print(f"Failed cases       : {len(failures)}")
    print(f"Metrics            : {ESTIMATION_DIR / 'estimation_metrics.csv'}")
    print(f"Coefficients       : {ESTIMATION_DIR / 'model_coefficients.csv'}")
    print(f"Failures           : {ESTIMATION_DIR / 'estimation_failures.csv'}")
    print(f"Output directory   : {ESTIMATION_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()