"""
build_ps_scenarios.py

Build scenario-specific WORKING propensity-score design matrices.

TRUE propensity-score model (generate_treatment.py):
    main effects : X1-X7
        confounders          : X1-X5
        treatment-only       : X6, X7
    interactions : X1_X2   (confounder x confounder)
                   X3_X6   (confounder x treatment-only)
    X8-X12 are outcome-only and are NOT in the true PS model.

Scenario map (misspecification of the WORKING model only):
    S01    Correct specification (all true terms)
    S02    Omit confounder        : omit X4
    S03    Omit treatment-only    : omit X7
    S04_1  Omit confounder x confounder interaction       : drop X1_X2
    S04_2  Omit confounder x treatment-only interaction   : drop X3_X6
    S04_3  Omit all interactions                          : drop X1_X2, X3_X6
    S05    Include irrelevant predictor (outcome-only)    : add X8

The input dataset must contain X1-X12. Only the selected terms enter the
propensity-score model; the full X1-X12 matrix is kept separately for CATE
estimation.

Output (one folder per dataset, e.g. cor_S1_2500):
    S01.csv, S02.csv, S03.csv, S04_1.csv, S04_2.csv, S04_3.csv, S05.csv
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# PATHS
# ============================================================

PROJECT_DIR = Path(
    r"C:\Users\MCS\Desktop\reserch code"
    r"\An-Empirical-Comparison-of-Propensity-Score-Misspecification-on-CATE-Estimation-Across-Causal-ML"
)

DATASET_DIR = PROJECT_DIR / "Data Generation" / "generated_datasets"

SCENARIO_DIR = PROJECT_DIR / "misspecification" / "misspecification_scenarios"
DESIGN_MATRICES_DIR = SCENARIO_DIR / "dm"

SCENARIO_CSV = SCENARIO_DIR / "scenario_definitions.csv"
SCENARIO_JSON = SCENARIO_DIR / "scenario_definitions.json"
SUMMARY_CSV = SCENARIO_DIR / "design_matrix_build_summary.csv"
FAILURES_CSV = SCENARIO_DIR / "design_matrix_failures.csv"


# ============================================================
# TRUE MODEL TERMS
# ============================================================

ALL_COVARIATES = [f"X{i}" for i in range(1, 13)]

TRUE_MAIN_EFFECTS = [f"X{i}" for i in range(1, 8)]
TRUE_INTERACTIONS = ["X1_X2", "X3_X6"]


# ============================================================
# SCENARIOS
# ============================================================

def make_spec(
    label,
    description,
    omit_main=(),
    omit_interactions=(),
    add_main=(),
):
    """Build a working-model specification relative to the TRUE model."""

    mains = [t for t in TRUE_MAIN_EFFECTS if t not in omit_main]
    mains += list(add_main)

    interactions = [
        t for t in TRUE_INTERACTIONS if t not in omit_interactions
    ]

    return {
        "label": label,
        "description": description,
        "omit_main": list(omit_main),
        "omit_interactions": list(omit_interactions),
        "add_main": list(add_main),
        "main_effects": mains,
        "interactions": interactions,
    }


SCENARIO_DEFINITIONS = {
    "S01": make_spec(
        "Correct specification",
        "All confounders, treatment-only variables and interactions",
    ),
    "S02": make_spec(
        "Omitting confounders",
        "Omit confounder X4",
        omit_main=["X4"],
    ),
    "S03": make_spec(
        "Omitting treatment-only variables",
        "Omit treatment-only variable X7",
        omit_main=["X7"],
    ),
    "S04_1": make_spec(
        "Omitting interactions",
        "Omit confounder x confounder interaction (X1_X2)",
        omit_interactions=["X1_X2"],
    ),
    "S04_2": make_spec(
        "Omitting interactions",
        "Omit confounder x treatment-only interaction (X3_X6)",
        omit_interactions=["X3_X6"],
    ),
    "S04_3": make_spec(
        "Omitting interactions",
        "Omit all interactions (X1_X2, X3_X6)",
        omit_interactions=["X1_X2", "X3_X6"],
    ),
    "S05": make_spec(
        "Including irrelevant predictors",
        "Add outcome-only variable X8",
        add_main=["X8"],
    ),
}

SCENARIO_IDS = list(SCENARIO_DEFINITIONS)


def validate_scenario_definitions():
    """Check every scenario differs from the true model as intended."""

    expected_ids = ["S01", "S02", "S03", "S04_1", "S04_2", "S04_3", "S05"]

    if SCENARIO_IDS != expected_ids:
        raise ValueError(f"Scenarios must be exactly {expected_ids}.")

    for sid, spec in SCENARIO_DEFINITIONS.items():
        mains = spec["main_effects"]
        interactions = spec["interactions"]

        if len(mains) != len(set(mains)):
            raise ValueError(f"{sid}: duplicate main effects.")

        if len(interactions) != len(set(interactions)):
            raise ValueError(f"{sid}: duplicate interactions.")

        # Every interaction needs both of its main effects.
        for term in interactions:
            left, right = term.split("_")
            if left not in mains or right not in mains:
                raise ValueError(
                    f"{sid}: {term} requires {left} and {right}."
                )

        # Differences from the true model must match the definition.
        removed = set(TRUE_MAIN_EFFECTS) - set(mains)
        added = set(mains) - set(TRUE_MAIN_EFFECTS)
        dropped = set(TRUE_INTERACTIONS) - set(interactions)

        if removed != set(spec["omit_main"]):
            raise ValueError(f"{sid}: unexpected omitted main effects.")

        if added != set(spec["add_main"]):
            raise ValueError(f"{sid}: unexpected added main effects.")

        if dropped != set(spec["omit_interactions"]):
            raise ValueError(f"{sid}: unexpected omitted interactions.")

        # Only X8 (outcome-only) may be added, never other outcome-only terms
        # and never anything beyond the intended single irrelevant predictor.
        if not added.issubset({"X8"}):
            raise ValueError(f"{sid}: only X8 may be added.")

    if SCENARIO_DEFINITIONS["S01"]["main_effects"] != TRUE_MAIN_EFFECTS:
        raise ValueError("S01 must equal the true main effects.")

    if SCENARIO_DEFINITIONS["S01"]["interactions"] != TRUE_INTERACTIONS:
        raise ValueError("S01 must equal the true interactions.")


def working_ps_terms(scenario):
    """Return ordered (main effects, interactions) for a scenario ID."""

    if scenario not in SCENARIO_DEFINITIONS:
        raise ValueError(
            f"Unknown scenario {scenario!r}. "
            f"Valid scenarios: {SCENARIO_IDS}"
        )

    spec = SCENARIO_DEFINITIONS[scenario]

    return list(spec["main_effects"]), list(spec["interactions"])


# ============================================================
# DESIGN MATRIX
# ============================================================

def build_working_design_matrix(X, scenario="S01"):
    """
    Build the design matrix used ONLY for propensity-score estimation.

    X must be the full covariate DataFrame with columns X1-X12.
    Columns: selected main effects, then selected interactions.
    """

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    mains, interactions = working_ps_terms(scenario)

    required = set(mains)
    for term in interactions:
        required.update(term.split("_"))

    missing = sorted(required - set(X.columns))
    if missing:
        raise ValueError(
            f"Missing covariates required by {scenario}: {missing}"
        )

    design = X[mains].copy()

    for term in interactions:
        left, right = term.split("_")
        design[term] = X[left] * X[right]

    if design.columns.tolist() != mains + interactions:
        raise RuntimeError(f"Incorrect column order for {scenario}.")

    values = design.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite values in design matrix {scenario}.")

    return design


# ============================================================
# FILE HANDLING
# ============================================================

def short_dataset_name(dataset_path):
    """dataset_correlated_S1_n2500.csv -> cor_S1_2500."""

    name = Path(dataset_path).stem

    if name.startswith("dataset_correlated_"):
        name = name.replace("dataset_correlated_", "cor_", 1)
    elif name.startswith("dataset_independent_"):
        name = name.replace("dataset_independent_", "ind_", 1)

    return name.replace("_n", "_")


def save_scenario_definitions():
    SCENARIO_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for sid, spec in SCENARIO_DEFINITIONS.items():
        rows.append({
            "scenario_id": sid,
            "main_scenario": spec["label"],
            "description": spec["description"],
            "main_effects": ", ".join(spec["main_effects"]),
            "interactions": ", ".join(spec["interactions"]) or "none",
            "n_main_effects": len(spec["main_effects"]),
            "n_interactions": len(spec["interactions"]),
            "n_features": (
                len(spec["main_effects"]) + len(spec["interactions"])
            ),
        })

    pd.DataFrame(rows).to_csv(SCENARIO_CSV, index=False)

    with SCENARIO_JSON.open("w", encoding="utf-8") as f:
        json.dump(SCENARIO_DEFINITIONS, f, indent=4)


def find_dataset_files():
    if not DATASET_DIR.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {DATASET_DIR}")

    paths = sorted(DATASET_DIR.rglob("dataset_*.csv"))
    paths = [p for p in paths if "summary" not in p.stem.lower()]

    if not paths:
        raise FileNotFoundError(
            f"No dataset_*.csv files found under {DATASET_DIR}"
        )

    names = [short_dataset_name(p) for p in paths]
    if len(names) != len(set(names)):
        raise ValueError("Different datasets map to the same output folder.")

    return paths


def process_dataset(dataset_path):
    df = pd.read_csv(dataset_path)

    if df.empty:
        raise ValueError(f"Dataset is empty: {dataset_path}")

    missing = [c for c in ALL_COVARIATES if c not in df.columns]
    if missing:
        raise ValueError(f"{dataset_path.name} is missing columns: {missing}")

    X = df[ALL_COVARIATES].copy()

    for column in ALL_COVARIATES:
        X[column] = pd.to_numeric(X[column], errors="raise")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            f"Missing or non-finite covariates in {dataset_path.name}"
        )

    output_folder = DESIGN_MATRICES_DIR / short_dataset_name(dataset_path)
    output_folder.mkdir(parents=True, exist_ok=True)

    for sid in SCENARIO_IDS:
        design = build_working_design_matrix(X, sid)

        if len(design) != len(df):
            raise RuntimeError(f"Row count mismatch for {sid}")

        design.to_csv(output_folder / f"{sid}.csv", index=False)

    expected = {f"{sid}.csv" for sid in SCENARIO_IDS}
    actual = {p.name for p in output_folder.glob("S*.csv")}

    if not expected.issubset(actual):
        raise RuntimeError(
            f"Missing scenario files: {sorted(expected - actual)}"
        )

    return {
        "dataset": dataset_path.name,
        "n_observations": len(df),
        "n_scenarios": len(SCENARIO_IDS),
        "output_folder": str(output_folder),
        "status": "Success",
        "error": "",
    }


def main():
    validate_scenario_definitions()
    SCENARIO_DIR.mkdir(parents=True, exist_ok=True)
    DESIGN_MATRICES_DIR.mkdir(parents=True, exist_ok=True)
    save_scenario_definitions()

    datasets = find_dataset_files()
    results = []
    failures = []

    for path in datasets:
        print(f"Processing: {path.name}")
        try:
            result = process_dataset(path)
            results.append(result)
            print(f"  Success: {result['output_folder']}")
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            failures.append({"dataset": path.name, "error": message})
            results.append({
                "dataset": path.name,
                "n_observations": None,
                "n_scenarios": 0,
                "output_folder": str(
                    DESIGN_MATRICES_DIR / short_dataset_name(path)
                ),
                "status": "Failed",
                "error": message,
            })
            print(f"  FAILED: {message}")

    pd.DataFrame(results).to_csv(SUMMARY_CSV, index=False)
    pd.DataFrame(failures, columns=["dataset", "error"]).to_csv(
        FAILURES_CSV, index=False
    )

    print("\nDesign-matrix build finished.")
    print(f"Datasets found: {len(datasets)}")
    print(f"Successful: {sum(r['status'] == 'Success' for r in results)}")
    print(f"Failed: {len(failures)}")
    print(f"Output directory: {DESIGN_MATRICES_DIR}")


if __name__ == "__main__":
    main()
