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
    S06_1  Incorrect interaction (confounder x confounder): add X3_X4
    S06_2  Incorrect interaction (treatment-only pair)    : add X6_X7
    S07    Functional-form misspecification               : add X5^2
    S08_1  Model-class misspecification                   : random forest PS
    S08_2  Model-class misspecification                   : SVM (RBF) PS
    S09_1_RF / S09_1_SVM  Omit X4          + RF / SVM PS model
    S09_2_RF / S09_2_SVM  Omit X1_X2       + RF / SVM PS model
    S09_3_RF / S09_3_SVM  Add X5^2   + RF / SVM PS model
    S10    Omit X4 + add X8 (Logistic Regression)
    S10_RF / S10_SVM  Omit X4 + add X8 + RF / SVM PS model
  (S08, S09 and the RF/SVM versions of S10 use the same terms as their
   corresponding specifications; only the PS model class changes.)

The input dataset must contain X1-X12. Only the selected terms enter the
propensity-score model; the full X1-X12 matrix is kept separately for CATE
estimation.

Output (one folder per dataset, e.g. cor_S1_2500):
    one CSV per scenario ID (21 scenario-specific CSV files)

WHERE TO SAVE IT
----------------
    project_root/misspecification/build_ps_scenarios.py
(next to an empty __init__.py, so that "misspecification.build_ps_scenarios"
can be imported.)

PURPOSE
-------
The study asks what happens to CATE estimates when the propensity-score (PS)
model is WRONG. This file is the single place that DEFINES every wrong (and
the one correct) PS model: which terms it contains and which model class
(logit / RF / SVM) it uses. It does two jobs:

  1. SCENARIO DEFINITIONS (used by the whole project)
       SCENARIO_DEFINITIONS, SCENARIO_IDS, working_ps_terms()
       The Monte Carlo code imports these; nothing is copied by hand.
  2. DESIGN-MATRIX FILES (used only for the 24 example datasets)
       When this file is RUN, it reads each generated dataset and writes one
       design-matrix CSV per scenario (the term columns the PS model uses).

HOW IT RELATES TO THE OTHER SCRIPTS
-----------------------------------
  Data Generation/generate_datasets_by_n.py
        creates the example datasets (generated_datasets/*.csv) that this file
        reads when run as a script.
  Data Generation/generate_treatment.py
        defines the TRUE PS model; the TRUE_* lists below copy its terms.
  misspecification/estimate_propensity_scores.py
        imports SCENARIO_DEFINITIONS and reads the design matrices written
        here (misspecification_scenarios/dm/...); it must be run AFTER this file.
  estimators/causal_ml/_ps_wrapper.py
        keeps its own copy of the terms (PS_SCENARIOS) and model classes
        (MODEL_CLASS_BY_SCENARIO). They must match this file.
  simulation/fit_estimators.py
        imports SCENARIO_DEFINITIONS and working_ps_terms, and stops the run if
        _ps_wrapper.py and this file disagree. (It reads ["model_class"], so an
        old copy of this file without it breaks even S01.)
  simulation/run_monte_carlo.py
        imports SCENARIO_DEFINITIONS to know the scenario IDs and, for each
        scenario, the model class of the PS model.
  main.py
        checks this file exists and uses the scenario IDs.
  Note: the Monte Carlo run itself builds terms inside _ps_wrapper.py; the
  design-matrix CSVs written here are NOT read by it.

WHAT THIS CODE DOES NOT DO
--------------------------
  * It does not fit any propensity model or estimate any CATE.
  * It does not create the data and does not change the true PS model.
  * It does not run the Monte Carlo replications.
  * It does not check that the scenarios are scientifically sensible beyond
    the consistency checks in validate_scenario_definitions().
  * Random forest / SVM scenarios get the same TERMS as their named scenario;
    the model class itself is only a label here ("model_class") that other
    files act on.
  * The PATHS below are hard-coded for one Windows computer. Change
    PROJECT_DIR before running on another machine. (Importing the file from
    the Monte Carlo code does not use these paths.)

STEPS WHEN RUN AS A SCRIPT (main)
---------------------------------
  1. check the scenario definitions;  2. create the output folders;
  3. save the scenario tables (CSV and JSON);  4. find the generated datasets;
  5. for each dataset and scenario, build the design matrix and save it;
  6. save a summary and a failures list, and print a short report.
"""

from pathlib import Path   # built-in: file paths
import json                # built-in: saves the scenario table as JSON

import numpy as np         # built-in library: arrays; checks for NaN/inf
import pandas as pd        # built-in library: tables (DataFrame) and CSV files


# ============================================================
# PATHS
# ============================================================

# Folder locations. EDIT PROJECT_DIR for your computer when running this file.
# (Python's r"..." = raw string, so backslashes are kept as they are.)
PROJECT_DIR = Path(
    r"C:\Users\MCS\Desktop\reserch code"
    r"\An-Empirical-Comparison-of-Propensity-Score-Misspecification-on-CATE-Estimation-Across-Causal-ML"
)

# INPUT: the generated CSV datasets (made by generate_datasets_by_n.py).
DATASET_DIR = PROJECT_DIR / "Data Generation" / "generated_datasets"

# OUTPUTS: everything below is written inside SCENARIO_DIR.
SCENARIO_DIR = PROJECT_DIR / "misspecification" / "misspecification_scenarios"
DESIGN_MATRICES_DIR = SCENARIO_DIR / "dm"   # one sub-folder per dataset

SCENARIO_CSV = SCENARIO_DIR / "scenario_definitions.csv"
SCENARIO_JSON = SCENARIO_DIR / "scenario_definitions.json"
SUMMARY_CSV = SCENARIO_DIR / "design_matrix_build_summary.csv"
FAILURES_CSV = SCENARIO_DIR / "design_matrix_failures.csv"


# ============================================================
# TRUE MODEL TERMS
# ============================================================

# These lists copy the true PS model of generate_treatment.py. Every scenario
# is described as a change relative to them.
# All 12 covariates in the data (X8-X12 are outcome-only, not in the true PS).
ALL_COVARIATES = [f"X{i}" for i in range(1, 13)]

# Main effects of the true PS model: X1-X7.
TRUE_MAIN_EFFECTS = [f"X{i}" for i in range(1, 8)]
# Interactions of the true PS model. "X1_X2" means the product X1 * X2.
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
    add_interactions=(),
    model_class="logit",
):
    """Build a working-model specification relative to the TRUE model."""

    # Idea: start from the true terms, remove the omitted ones, add the extra
    # ones. The result is what the (possibly wrong) PS model will use.
    # Step 1: main effects = true main effects minus omitted, plus added.
    mains = [t for t in TRUE_MAIN_EFFECTS if t not in omit_main]
    mains += list(add_main)

    # Step 2: interactions = true interactions minus omitted, plus added.
    interactions = [
        t for t in TRUE_INTERACTIONS if t not in omit_interactions
    ]
    # Extra (non-true) interaction / squared terms, e.g. "X3_X4", "X1_X1".
    interactions += list(add_interactions)

    # Step 3: return everything as a dictionary. The omit_/add_ lists are kept so
    # validate_scenario_definitions() can check the result against them.
    return {
        "label": label,
        "description": description,
        "omit_main": list(omit_main),
        "omit_interactions": list(omit_interactions),
        "add_main": list(add_main),
        "add_interactions": list(add_interactions),
        "model_class": model_class,
        "main_effects": mains,
        "interactions": interactions,
    }


# The master table: scenario ID -> specification. This is imported by other
# files. Reading guide: S01 correct; S02 omit a confounder; S03 omit a
# treatment-only variable; S04 omit interactions; S05 add an irrelevant
# variable; S06 add a wrong interaction; S07 add X5^2; S08 correct terms
# but RF / SVM model; S09 = selected wrong term sets + RF/SVM; S10 combines
# omission of X4 with addition of outcome-only X8.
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
    "S06_1": make_spec(
        "Including incorrect interactions",
        "Add incorrect confounder x confounder interaction (X3_X4)",
        add_interactions=["X3_X4"],
    ),
    "S06_2": make_spec(
        "Including incorrect interactions",
        "Add incorrect treatment-only x treatment-only interaction (X6_X7)",
        add_interactions=["X6_X7"],
    ),
    "S07": make_spec(
        "Functional-form misspecification",
        "Add quadratic term not in the true model (X5^2)",
        add_interactions=["X5_X5"],
    ),
    # S08: the second KIND of misspecification. The TRUE PS is logistic, so a
    # logit with correct terms (S01) is correct. Here the terms are correct but
    # the model CLASS is wrong (random forest / SVM). "model_class" is only a
    # label in this file; _ps_wrapper.py acts on it. Fitting a logit here would
    # just repeat S01. The same holds for S09 (wrong terms AND RF/SVM).
    "S08_1": make_spec(
        "Model-class misspecification",
        "Correct terms, but random-forest propensity model",
        model_class="rf",
    ),
    "S08_2": make_spec(
        "Model-class misspecification",
        "Correct terms, but SVM (RBF kernel) propensity model",
        model_class="svm",
    ),
}

# S09: selected combinations of a term misspecification with an RF / SVM
# propensity model.
# Each base below is a (label, description, changes) triple; the loop after it
# creates BOTH an _RF and an _SVM version, i.e. 6 extra scenarios.
_S09_BASES = {
    "S09_1": (
        "Confounder omission + model class",
        "Omit confounder X4",
        dict(omit_main=["X4"]),
    ),
    "S09_2": (
        "Interaction omission + model class",
        "Omit confounder x confounder interaction (X1_X2)",
        dict(omit_interactions=["X1_X2"]),
    ),
    "S09_3": (
        "Functional-form misspecification + model class",
        "Add quadratic term (X5^2)",
        dict(add_interactions=["X5_X5"]),
    ),
}

# Loop: for every base (S09_1..S09_3) and for each model class (RF, SVM),
# add an entry such as "S09_1_RF" to SCENARIO_DEFINITIONS.
for _base_id, (_label, _desc, _kwargs) in _S09_BASES.items():
    for _suffix, _cls, _name in (("RF", "rf", "random forest"),
                                 ("SVM", "svm", "SVM (RBF kernel)")):
        SCENARIO_DEFINITIONS[f"{_base_id}_{_suffix}"] = make_spec(
            f"{_label} ({_suffix})",
            f"{_desc}; {_name} propensity model",
            model_class=_cls,
            **_kwargs,
        )

# S10: combine the two covariate misspecifications from S02 and S05.
# The logistic-regression version is S10; RF and SVM versions are added below.
SCENARIO_DEFINITIONS["S10"] = make_spec(
    "Combined covariate misspecification",
    "Omit confounder X4 and add outcome-only variable X8",
    omit_main=["X4"],
    add_main=["X8"],
)

for _suffix, _cls, _name in (("RF", "rf", "random forest"),
                             ("SVM", "svm", "SVM (RBF kernel)")):
    SCENARIO_DEFINITIONS[f"S10_{_suffix}"] = make_spec(
        f"Combined covariate misspecification ({_suffix})",
        f"Omit confounder X4 and add outcome-only variable X8; {_name} propensity model",
        omit_main=["X4"],
        add_main=["X8"],
        model_class=_cls,
    )

# Ordered list of all scenario IDs (18 previous + S10, S10_RF and S10_SVM).
SCENARIO_IDS = list(SCENARIO_DEFINITIONS)


def validate_scenario_definitions():
    """Check every scenario differs from the true model as intended."""

    # This is a safety net against typing mistakes in the table above (for
    # example omitting X7 when X4 was meant). It runs before anything is built.
    # Check 1: S01 must come first and IDs must be unique.
    if not SCENARIO_IDS or SCENARIO_IDS[0] != "S01":
        raise ValueError("S01 (correct specification) must be first.")

    if len(SCENARIO_IDS) != len(set(SCENARIO_IDS)):
        raise ValueError("Duplicate scenario IDs.")

    # Only these variables may be ADDED as irrelevant predictors.
    outcome_only = {"X8", "X9", "X10", "X11", "X12"}

    for sid, spec in SCENARIO_DEFINITIONS.items():
        mains = spec["main_effects"]
        interactions = spec["interactions"]

        # Check 2: no term appears twice.
        if len(mains) != len(set(mains)):
            raise ValueError(f"{sid}: duplicate main effects.")

        if len(interactions) != len(set(interactions)):
            raise ValueError(f"{sid}: duplicate interactions.")

        # Check 3: every interaction needs both of its main effects
        # (e.g. X3_X4 needs X3 and X4; X1_X1 needs X1).
        for term in interactions:
            left, right = term.split("_")
            if left not in mains or right not in mains:
                raise ValueError(
                    f"{sid}: {term} requires {left} and {right}."
                )

        # Check 4: the actual difference from the true model must equal what
        # the scenario says it omits / adds.
        removed = set(TRUE_MAIN_EFFECTS) - set(mains)
        added = set(mains) - set(TRUE_MAIN_EFFECTS)
        dropped = set(TRUE_INTERACTIONS) - set(interactions)
        extra_terms = set(interactions) - set(TRUE_INTERACTIONS)

        if removed != set(spec["omit_main"]):
            raise ValueError(f"{sid}: unexpected omitted main effects.")

        if added != set(spec["add_main"]):
            raise ValueError(f"{sid}: unexpected added main effects.")

        if dropped != set(spec["omit_interactions"]):
            raise ValueError(f"{sid}: unexpected omitted interactions.")

        if extra_terms != set(spec["add_interactions"]):
            raise ValueError(f"{sid}: unexpected added interaction terms.")

        # Check 5: added main effects must be outcome-only variables.
        if not added.issubset(outcome_only):
            raise ValueError(
                f"{sid}: only outcome-only variables X8-X12 may be added."
            )

        # Check 6: model class must be one the code knows.
        if spec["model_class"] not in ("logit", "rf", "svm"):
            raise ValueError(f"{sid}: unknown model_class.")

    # Check 7: S01 is exactly the true model.
    if SCENARIO_DEFINITIONS["S01"]["main_effects"] != TRUE_MAIN_EFFECTS:
        raise ValueError("S01 must equal the true main effects.")

    if SCENARIO_DEFINITIONS["S01"]["interactions"] != TRUE_INTERACTIONS:
        raise ValueError("S01 must equal the true interactions.")


def working_ps_terms(scenario):
    """Return ordered (main effects, interactions) for a scenario ID."""

    # Used by simulation/fit_estimators.py to compare with _ps_wrapper.py.
    # Returns copies, so callers cannot change the master table.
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

    # (This file's CSVs use it; the Monte Carlo code builds the same columns
    # inside _ps_wrapper.py.)
    # Step 1: input check.

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    # Step 2: which terms does this scenario use?
    mains, interactions = working_ps_terms(scenario)

    # Step 3: make sure every covariate needed (including the two parts of
    # each interaction) is present.
    required = set(mains)
    for term in interactions:
        required.update(term.split("_"))

    missing = sorted(required - set(X.columns))
    if missing:
        raise ValueError(
            f"Missing covariates required by {scenario}: {missing}"
        )

    # Step 4: copy the main-effect columns, then add each interaction as the
    # product of its two columns ("X1_X2" -> X1 * X2; "X1_X1" -> X1 squared).
    design = X[mains].copy()

    for term in interactions:
        left, right = term.split("_")
        design[term] = X[left] * X[right]

    # Step 5: sanity checks. The order (mains, then interactions) matters:
    # estimate_propensity_scores.py checks for exactly this order.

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

    # Short folder name for each dataset (the same naming is used when
    # estimate_propensity_scores.py looks for the matching dataset).
    name = Path(dataset_path).stem

    if name.startswith("dataset_correlated_"):
        name = name.replace("dataset_correlated_", "cor_", 1)
    elif name.startswith("dataset_independent_"):
        name = name.replace("dataset_independent_", "ind_", 1)

    return name.replace("_n", "_")


# Writes the scenario table to scenario_definitions.csv (readable in Excel) and
# scenario_definitions.json (complete), for the thesis appendix / checking.
def save_scenario_definitions():
    SCENARIO_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for sid, spec in SCENARIO_DEFINITIONS.items():
        rows.append({
            "scenario_id": sid,
            "main_scenario": spec["label"],
            "description": spec["description"],
            "model_class": spec["model_class"],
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


# Finds every dataset_*.csv under generated_datasets (summary files excluded)
# and stops if two datasets would end up in the same output folder.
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


# For ONE dataset: read it, check the covariates, and write one design-matrix
# CSV for every scenario into its own folder.
def process_dataset(dataset_path):
    # Step 1: read the data and check it is not empty.
    df = pd.read_csv(dataset_path)

    if df.empty:
        raise ValueError(f"Dataset is empty: {dataset_path}")

    missing = [c for c in ALL_COVARIATES if c not in df.columns]
    if missing:
        raise ValueError(f"{dataset_path.name} is missing columns: {missing}")

    # Step 2: keep only X1-X12 (not D, Y, e_X, CATE_true ...) and make sure
    # they are numeric and finite.
    X = df[ALL_COVARIATES].copy()

    for column in ALL_COVARIATES:
        X[column] = pd.to_numeric(X[column], errors="raise")

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            f"Missing or non-finite covariates in {dataset_path.name}"
        )

    # Step 3: make the output folder (e.g. dm/cor_S1_2500).
    output_folder = DESIGN_MATRICES_DIR / short_dataset_name(dataset_path)
    output_folder.mkdir(parents=True, exist_ok=True)

    # Step 4: for each scenario build the design matrix and save it as <ID>.csv.
    # Row order is unchanged, which estimate_propensity_scores.py re-checks.
    for sid in SCENARIO_IDS:
        design = build_working_design_matrix(X, sid)

        if len(design) != len(df):
            raise RuntimeError(f"Row count mismatch for {sid}")

        design.to_csv(output_folder / f"{sid}.csv", index=False)

    # Step 5: confirm that every expected file now exists.
    expected = {f"{sid}.csv" for sid in SCENARIO_IDS}
    actual = {p.name for p in output_folder.glob("S*.csv")}

    if not expected.issubset(actual):
        raise RuntimeError(
            f"Missing scenario files: {sorted(expected - actual)}"
        )

    # Step 6: return one summary row for design_matrix_build_summary.csv.
    return {
        "dataset": dataset_path.name,
        "n_observations": len(df),
        "n_scenarios": len(SCENARIO_IDS),
        "output_folder": str(output_folder),
        "status": "Success",
        "error": "",
    }


# Entry point when the file is run (python build_ps_scenarios.py).
def main():
    # Steps 1-3: validate, create folders, save the scenario tables.
    validate_scenario_definitions()
    SCENARIO_DIR.mkdir(parents=True, exist_ok=True)
    DESIGN_MATRICES_DIR.mkdir(parents=True, exist_ok=True)
    save_scenario_definitions()

    # Step 4: find the datasets.
    datasets = find_dataset_files()
    results = []
    failures = []

    # Step 5: process each dataset; one failure does not stop the others.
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

    # Step 6: save the summary and failures, and print the final report.
    pd.DataFrame(results).to_csv(SUMMARY_CSV, index=False)
    pd.DataFrame(failures, columns=["dataset", "error"]).to_csv(
        FAILURES_CSV, index=False
    )

    print("\nDesign-matrix build finished.")
    print(f"Datasets found: {len(datasets)}")
    print(f"Successful: {sum(r['status'] == 'Success' for r in results)}")
    print(f"Failed: {len(failures)}")
    print(f"Output directory: {DESIGN_MATRICES_DIR}")


# Runs main() only when this file is executed directly, NOT when it is
# imported by fit_estimators.py or run_monte_carlo.py.
if __name__ == "__main__":
    main()
