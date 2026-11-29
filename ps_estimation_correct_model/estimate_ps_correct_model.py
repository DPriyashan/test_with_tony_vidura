"""
estimate_ps_correct.py

Propensity-score estimation under the CORRECT feature specification only,
using 5-fold stratified cross-fitting.

Models:
    1. Logistic Regression
    2. RBF Support Vector Machine (SVM)
    3. Random Forest

Correct feature set:
    X1-X7, X1*X2, X3*X6, X6*X7

Outputs:
    - Out-of-fold propensity-score estimates
    - Treatment prediction and PS estimation metrics
    - Full-data fitted model summaries
    - Fitted Logistic Regression equation
    - Serialized fitted models
    - Diagnostic and calibration plots
    - Combined metrics and experiment configuration
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1. CONFIGURATION
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_OUTPUT_DIR = Path(
    r"C:\Users\MCS\Desktop\reserch code"
    r"\An-Empirical-Comparison-of-Propensity-Score-Misspecification-on-CATE-Estimation-Across-Causal-ML"
    r"\ps_estimation_correct_model"
)

#Splits the dataset into five folds for cross-validation
N_FOLDS = 5
RANDOM_STATE = 42

#Builds 300 decision trees.
#Requires at least five training observations in each leaf node.
RF_N_ESTIMATORS = 300
RF_MIN_SAMPLES_LEAF = 5

TRUE_PS_CANDIDATES = [
    "true_ps",
    "e_true",
    "e_x",
    "e(x)",
    "ps_true",
    "true_propensity_score",
    "propensity_score",
]

MAIN_EFFECTS = [f"X{i}" for i in range(1, 8)]

INTERACTIONS = [
    ("X1", "X2"),
    ("X3", "X6"),
    ("X6", "X7"),
]

INTERACTION_NAMES = [
    f"{left}_{right}"
    for left, right in INTERACTIONS
]

CORRECT_FEATURES = MAIN_EFFECTS + INTERACTION_NAMES
SCENARIO = "correct"


# ============================================================
# 2. PATH HANDLING
# ============================================================

def discover_input_directory() -> Path:
    """Search common project locations for generated CSV datasets."""

    candidates = [
        SCRIPT_DIR / "generated_datasets",
        SCRIPT_DIR.parent / "generated_datasets",
        SCRIPT_DIR / "Data Generation" / "generated_datasets",
        SCRIPT_DIR.parent / "Data Generation" / "generated_datasets",
        SCRIPT_DIR.parent.parent / "Data Generation" / "generated_datasets",
    ]

    for candidate in candidates:
        if candidate.is_dir() and any(candidate.glob("*.csv")):
            return candidate.resolve()

    checked = "\n".join(str(path) for path in candidates)

    raise FileNotFoundError(
        "Could not automatically locate generated datasets.\n"
        "Provide the input directory as the first command-line argument.\n\n"
        f"Checked locations:\n{checked}"
    )


def resolve_paths():
    """Resolve input and output directories."""

    parser = argparse.ArgumentParser(
        description=(
            "Estimate propensity scores under the correct "
            "feature specification using cross-fitting."
        )
    )

    parser.add_argument(
        "input_dir",
        nargs="?",
        default=None,
        help="Folder containing generated CSV datasets.",
    )

    parser.add_argument(
        "output_dir",
        nargs="?",
        default=None,
        help="Optional output folder.",
    )

    args = parser.parse_args()

    input_dir = (
        Path(args.input_dir).expanduser().resolve()
        if args.input_dir
        else discover_input_directory()
    )

    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else DEFAULT_OUTPUT_DIR
    )

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir}"
        )

    if input_dir == output_dir:
        raise ValueError(
            "Input and output directories must be different."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    return input_dir, output_dir


# ============================================================
# 3. DATA PREPARATION
# ============================================================

#This function searches our synthetic dataset for the column containing the true propensity scores.
# It uses the TRUE_PS_CANDIDATES list defined earlier.
def find_true_ps_column(df: pd.DataFrame) -> str | None:
    """Find the column containing the known true propensity scores."""

    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in TRUE_PS_CANDIDATES:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None

#This prepare_dataset() function loads one generated synthetic dataset and 
# checks whether it is suitable for our correctly specified propensity-score estimation experiment.
def prepare_dataset(path: Path):
    """Load and validate one generated dataset."""

    #Load the dataset
    df = pd.read_csv(path)

    if df.empty:
        raise ValueError(f"Dataset is empty: {path}")

    #Check the required covariates
    missing = [
        column
        for column in MAIN_EFFECTS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{path.name} is missing covariates: {missing}"
        )
    
    #Check the treatment variable
    if "D" not in df.columns:
        raise ValueError(
            f"{path.name} must contain a treatment column named D."
        )

    # Construct the three correct interaction terms.
    #This creates the three interaction columns required by our correctly specified model.
    for (left, right), interaction_name in zip(
        INTERACTIONS, INTERACTION_NAMES
    ):
        df[interaction_name] = (
            pd.to_numeric(df[left], errors="coerce")
            * pd.to_numeric(df[right], errors="coerce")
        )

    #Validate the model features
    #This converts the ten model features into numeric values
    #If a value cannot be converted, pandas changes it to NaN.
    #The next checks identify missing or non-numeric values and infinite values
    for column in CORRECT_FEATURES:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    if df[CORRECT_FEATURES].isna().any().any():
        bad_columns = df[CORRECT_FEATURES].columns[
            df[CORRECT_FEATURES].isna().any()
        ].tolist()

        raise ValueError(
            f"{path.name} contains missing or non-numeric features: "
            f"{bad_columns}"
        )

    if not np.isfinite(
        df[CORRECT_FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{path.name} contains infinite feature values."
        )

    #Validate treatment assignments
    treatment = pd.to_numeric(df["D"], errors="coerce")

    """
    The function converts the treatment column to numeric values.
        It then checks three conditions:
            1. Treatment assignments contain no missing or non-numeric values.
            2. Treatment values are exclusively 0 or 1.
            3. Both treated and untreated observations are present.

            Because N_FOLDS = 5, each treatment class must contain at least five observations for
            five-fold stratified cross-validation.
            This is a minimum technical requirement, not a guarantee that five-fold estimation will be 
            statistically reliable for a small dataset.
    """

    if treatment.isna().any():
        raise ValueError(
            f"{path.name} contains missing treatment values."
        )

    if not set(treatment.unique()).issubset({0, 1}):
        raise ValueError(
            f"{path.name}: D must be coded as 0 and 1."
        )

    y = treatment.to_numpy(dtype=int)

    if len(np.unique(y)) != 2:
        raise ValueError(
            f"{path.name} must contain both treated and untreated units."
        )

    if np.bincount(y, minlength=2).min() < N_FOLDS:
        raise ValueError(
            f"{path.name} has too few observations in one treatment "
            "class for five-fold stratification."
        )

    true_ps_column = find_true_ps_column(df)

    if true_ps_column is None:
        true_ps = np.full(len(df), np.nan)
    else:
        true_ps = pd.to_numeric(
            df[true_ps_column],
            errors="coerce",
        ).to_numpy(dtype=float)

        if not np.isfinite(true_ps).all():
            raise ValueError(
                f"{path.name}: true propensity scores contain "
                "missing or infinite values."
            )

        if np.any((true_ps < 0) | (true_ps > 1)):
            raise ValueError(
                f"{path.name}: true propensity scores must be in [0, 1]."
            )

    return df, y, true_ps, true_ps_column


# ============================================================
# 4. MODEL DEFINITIONS
# ============================================================
#ake_models() function creates the three propensity-score estimation models

def make_models():
    """Create the three model templates."""

    return {
        
        "Logistic_Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),        #standardizes the input features.
                (
                    "model",
                    LogisticRegression(
                        penalty=None,      #disables regularization.
                        solver="lbfgs",    #specifies the optimization algorithm.
                        max_iter=5000,     #allows up to 5,000 iterations for convergence.
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),

        "SVM": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "model",
                    SVC(
                        kernel="rbf",          #kernel="rbf" enables a nonlinear decision boundary.
                        probability=True,      #enables probability estimates through an additional probability-calibration procedure.
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),

        "Random_Forest": RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            min_samples_leaf=RF_MIN_SAMPLES_LEAF,
            random_state=RANDOM_STATE,
            n_jobs=-1,                          #Uses all available CPU cores for parallel processing.
        ),
    }


# ============================================================
# 5. FIVE-FOLD CROSS-FITTING
# ============================================================

def cross_fit_propensity(X, y, model_template):
    """
    Generate out-of-fold PS estimates and fit one full-data model.

    The full-data model is used for summaries and serialization only.
    It is not used to calculate OOF performance metrics.
    """

    splitter = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    oof_ps = np.full(len(y), np.nan)
    fold_id = np.full(len(y), -1, dtype=int)

    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(X, y),
        start=1,
    ):
        fold_model = clone(model_template)

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y[train_idx]

        fold_model.fit(X_train, y_train)

        classes = fold_model.classes_
        treated_column = int(np.where(classes == 1)[0][0])

        oof_ps[test_idx] = fold_model.predict_proba(
            X_test
        )[:, treated_column]

        fold_id[test_idx] = fold

        print(
            f"        Fold {fold}/{N_FOLDS}: "
            f"train={len(train_idx)}, test={len(test_idx)}"
        )

    if np.isnan(oof_ps).any() or (fold_id < 1).any():
        raise RuntimeError(
            "Some observations did not receive OOF predictions."
        )

    # Fit on all observations for final model summaries.
    full_model = clone(model_template)
    full_model.fit(X, y)

    return oof_ps, fold_id, full_model


# ============================================================
# 6. EVALUATION METRICS
# ============================================================

def safe_correlation(a, b):
    """Correlation with a check for zero variance."""

    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan

    return float(np.corrcoef(a, b)[0, 1])


def calculate_metrics(y, estimated_ps, true_ps):
    """Calculate OOF prediction and true-PS estimation metrics."""

    ps = np.clip(
        estimated_ps,
        1e-10,
        1 - 1e-10,
    )

    results = {
        "n_observations": int(len(y)),
        "treatment_prevalence": float(np.mean(y)),
        "OOF_ROC_AUC": float(roc_auc_score(y, ps)),
        "OOF_Brier_Score": float(brier_score_loss(y, ps)),
        "OOF_Log_Loss": float(
            log_loss(y, ps, labels=[0, 1])
        ),
        "estimated_PS_mean": float(np.mean(ps)),
        "estimated_PS_sd": float(np.std(ps, ddof=1)),
        "estimated_PS_min": float(np.min(ps)),
        "estimated_PS_max": float(np.max(ps)),
        "estimated_PS_share_below_0.05": float(
            np.mean(ps < 0.05)
        ),
        "estimated_PS_share_above_0.95": float(
            np.mean(ps > 0.95)
        ),
        "estimated_PS_share_outside_0.05_0.95": float(
            np.mean((ps < 0.05) | (ps > 0.95))
        ),
    }

    has_true_ps = (
        len(true_ps) == len(ps)
        and np.isfinite(true_ps).all()
    )

    if has_true_ps:
        errors = ps - true_ps

        results.update({
            "true_PS_mean": float(np.mean(true_ps)),
            "true_PS_sd": float(np.std(true_ps, ddof=1)),
            "PS_RMSE": float(
                np.sqrt(mean_squared_error(true_ps, ps))
            ),
            "PS_MAE": float(
                mean_absolute_error(true_ps, ps)
            ),
            "PS_bias": float(np.mean(errors)),
            "PS_R2": float(r2_score(true_ps, ps)),
            "PS_correlation": safe_correlation(
                true_ps, ps
            ),
        })
    else:
        results.update({
            "true_PS_mean": np.nan,
            "true_PS_sd": np.nan,
            "PS_RMSE": np.nan,
            "PS_MAE": np.nan,
            "PS_bias": np.nan,
            "PS_R2": np.nan,
            "PS_correlation": np.nan,
        })

    return results


# ============================================================
# 7. FITTED MODEL SUMMARIES
# ============================================================

def make_model_summary(model_name, full_model, features):
    """Summarize coefficients or model-specific parameters."""

    rows = []

    if model_name == "Logistic_Regression":
        scaler = full_model.named_steps["scaler"]
        model = full_model.named_steps["model"]

        # Coefficients on the standardized feature scale.
        rows.append({
            "model": model_name,
            "term": "intercept_standardized_scale",
            "value": float(model.intercept_[0]),
            "note": "Intercept on standardized feature scale",
        })

        for feature, coefficient in zip(
            features,
            model.coef_[0],
        ):
            rows.append({
                "model": model_name,
                "term": feature,
                "value": float(coefficient),
                "note": "Coefficient on standardized feature",
            })

        # Convert coefficients to original feature units.
        beta_original = model.coef_[0] / scaler.scale_

        intercept_original = float(
            model.intercept_[0]
            - np.sum(
                model.coef_[0]
                * scaler.mean_
                / scaler.scale_
            )
        )

        rows.append({
            "model": model_name,
            "term": "intercept_original_scale",
            "value": intercept_original,
            "note": "Intercept expressed in original feature units",
        })

        for feature, coefficient in zip(
            features,
            beta_original,
        ):
            rows.append({
                "model": model_name,
                "term": f"{feature}_original_scale",
                "value": float(coefficient),
                "note": "Coefficient expressed in original feature units",
            })

    elif model_name == "Random_Forest":
        model = full_model

        for feature, importance in zip(
            features,
            model.feature_importances_,
        ):
            rows.append({
                "model": model_name,
                "term": feature,
                "value": float(importance),
                "note": "Impurity-based feature importance",
            })

        rows.extend([
            {
                "model": model_name,
                "term": "n_estimators",
                "value": RF_N_ESTIMATORS,
                "note": "Number of trees",
            },
            {
                "model": model_name,
                "term": "min_samples_leaf",
                "value": RF_MIN_SAMPLES_LEAF,
                "note": "Minimum samples per leaf",
            },
        ])

    elif model_name == "SVM":
        model = full_model.named_steps["model"]

        rows.extend([
            {
                "model": model_name,
                "term": "kernel",
                "value": model.kernel,
                "note": "Kernel type",
            },
            {
                "model": model_name,
                "term": "C",
                "value": float(model.C),
                "note": "Regularization parameter",
            },
            {
                "model": model_name,
                "term": "gamma",
                "value": str(model.gamma),
                "note": "RBF kernel parameter",
            },
            {
                "model": model_name,
                "term": "n_support_vectors",
                "value": int(np.sum(model.n_support_)),
                "note": "Number of support vectors",
            },
        ])

    return pd.DataFrame(rows)


def save_logistic_equation(full_model, features, output_path):
    """Save the full-data fitted Logistic Regression equation."""

    scaler = full_model.named_steps["scaler"]
    model = full_model.named_steps["model"]

    beta = model.coef_[0] / scaler.scale_

    intercept = float(
        model.intercept_[0]
        - np.sum(
            model.coef_[0]
            * scaler.mean_
            / scaler.scale_
        )
    )

    terms = [f"({intercept:.12g})"]

    terms.extend(
        f"({coefficient:.12g})*{feature}"
        for feature, coefficient in zip(features, beta)
    )

    eta = " + ".join(terms)

    equation = (
        "FITTED LOGISTIC REGRESSION PROPENSITY-SCORE EQUATION\n"
        "Correct feature specification only\n\n"
        "The coefficients below have been transformed to the original "
        "feature scale.\n\n"
        f"eta_hat(X) = {eta}\n\n"
        "estimated_ps(X) = 1 / (1 + exp(-eta_hat(X)))\n\n"
        "Interaction definitions:\n"
        "X1_X2 = X1 * X2\n"
        "X3_X6 = X3 * X6\n"
        "X6_X7 = X6 * X7\n\n"
        "This is the equation of the full-data fitted model. The "
        "out-of-fold predictions used for evaluation are generated by "
        "separate fold-specific models.\n"
    )

    output_path.write_text(
        equation,
        encoding="utf-8",
    )


# ============================================================
# 8. DIAGNOSTIC PLOTS
# ============================================================

def save_diagnostics(
    dataset_stem,
    model_name,
    y,
    estimated_ps,
    true_ps,
    images_dir,
    tables_dir,
):
    """Save OOF distribution, true-vs-estimated, error, and calibration plots."""

    images_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    # 1. Estimated PS distributions by treatment status.
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        estimated_ps[y == 0],
        bins=30,
        alpha=0.65,
        density=True,
        label="Untreated (D=0)",
    )

    ax.hist(
        estimated_ps[y == 1],
        bins=30,
        alpha=0.65,
        density=True,
        label="Treated (D=1)",
    )

    ax.set_xlabel("Estimated propensity score (OOF)")
    ax.set_ylabel("Density")
    ax.set_title(f"OOF PS distributions: {model_name}")
    ax.legend()
    fig.tight_layout()

    fig.savefig(
        images_dir / f"{dataset_stem}_ps_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    if not np.isfinite(true_ps).all():
        return

    # 2. True versus estimated propensity scores.
    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(
        true_ps,
        estimated_ps,
        alpha=0.5,
        s=18,
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.5,
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("True propensity score")
    ax.set_ylabel("Estimated propensity score (OOF)")
    ax.set_title(f"True vs estimated PS: {model_name}")
    fig.tight_layout()

    fig.savefig(
        images_dir / f"{dataset_stem}_true_vs_estimated.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # 3. PS estimation errors.
    errors = estimated_ps - true_ps

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(errors, bins=35, alpha=0.8)
    ax.axvline(0, linestyle="--", linewidth=1.5)
    ax.set_xlabel("Estimated PS - True PS")
    ax.set_ylabel("Frequency")
    ax.set_title(f"PS estimation errors: {model_name}")
    fig.tight_layout()

    fig.savefig(
        images_dir / f"{dataset_stem}_ps_error.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    # 4. Calibration plot using quantile bins.
    calibration_df = pd.DataFrame({
        "treatment": y,
        "estimated_ps": estimated_ps,
    })

    calibration_df["bin"] = pd.qcut(
        calibration_df["estimated_ps"],
        q=10,
        duplicates="drop",
    )

    calibration = (
        calibration_df.groupby("bin", observed=True)
        .agg(
            mean_estimated_ps=("estimated_ps", "mean"),
            observed_treatment_rate=("treatment", "mean"),
            n_observations=("treatment", "size"),
        )
        .reset_index(drop=True)
    )

    calibration.to_csv(
        tables_dir / f"{dataset_stem}_calibration.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.plot(
        calibration["mean_estimated_ps"],
        calibration["observed_treatment_rate"],
        marker="o",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.5,
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean estimated propensity score")
    ax.set_ylabel("Observed treatment rate")
    ax.set_title(f"Calibration plot: {model_name}")
    fig.tight_layout()

    fig.savefig(
        images_dir / f"{dataset_stem}_calibration.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# 9. PROCESS ONE DATASET AND MODEL
# ============================================================

def process_one_model(
    path,
    df,
    y,
    true_ps,
    true_ps_column,
    model_name,
    model_template,
    output_dir,
):
    """Fit a model, evaluate OOF predictions, and save outputs."""

    print(f"\n    Fitting correct specification | {model_name}")

    X = df[CORRECT_FEATURES].copy()

    estimated_ps, fold_id, full_model = cross_fit_propensity(
        X,
        y,
        model_template,
    )

    metrics = calculate_metrics(
        y,
        estimated_ps,
        true_ps,
    )

    metrics.update({
        "dataset": path.name,
        "dataset_stem": path.stem,
        "scenario": SCENARIO,
        "model": model_name,
        "n_features": len(CORRECT_FEATURES),
        "features": ", ".join(CORRECT_FEATURES),
        "true_PS_column": true_ps_column or "",
        "cross_fitting_folds": N_FOLDS,
        "prediction_type": "out_of_fold",
        "random_state": RANDOM_STATE,
    })

    base_dir = output_dir / SCENARIO / model_name

    dataset_dir = base_dir / "datasets"
    tables_dir = base_dir / "tables"
    images_dir = base_dir / "images"

    for directory in (dataset_dir, tables_dir, images_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # Save observation-level OOF estimates and fold identifiers.
    output_df = df.copy()

    output_df["estimated_ps_oof"] = estimated_ps
    output_df["ps_fold"] = fold_id

    output_df["ps_estimation_error"] = (
        estimated_ps - true_ps
        if np.isfinite(true_ps).all()
        else np.nan
    )

    output_df["ps_scenario"] = SCENARIO
    output_df["ps_model"] = model_name

    output_df.to_csv(
        dataset_dir / f"{path.stem}_ps_estimated.csv",
        index=False,
    )

    # Save metrics.
    pd.DataFrame([metrics]).to_csv(
        tables_dir / f"{path.stem}_metrics.csv",
        index=False,
    )

    # Save the fitted model summary.
    summary = make_model_summary(
        model_name,
        full_model,
        CORRECT_FEATURES,
    )

    summary.to_csv(
        tables_dir / f"{path.stem}_full_data_model_summary.csv",
        index=False,
    )

    # Save the fitted full-data model for future prediction.
    joblib.dump(
        full_model,
        tables_dir / f"{path.stem}_fitted_model.joblib",
    )

    # Save an explicit equation for Logistic Regression.
    if model_name == "Logistic_Regression":
        save_logistic_equation(
            full_model,
            CORRECT_FEATURES,
            tables_dir / f"{path.stem}_fitted_logistic_equation.txt",
        )

    # Save OOF diagnostics.
    save_diagnostics(
        dataset_stem=path.stem,
        model_name=model_name,
        y=y,
        estimated_ps=estimated_ps,
        true_ps=true_ps,
        images_dir=images_dir,
        tables_dir=tables_dir,
    )

    print(f"        Outputs saved under: {base_dir}")

    return metrics


# ============================================================
# 10. MAIN EXPERIMENT
# ============================================================

def main():
    input_dir, output_dir = resolve_paths()

    print("=" * 72)
    print("PROPENSITY-SCORE ESTIMATION")
    print("CORRECT FEATURE SPECIFICATION ONLY")
    print("=" * 72)

    print(f"Input directory : {input_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Number of folds : {N_FOLDS}")
    print(f"Random seed     : {RANDOM_STATE}")
    print(f"Features        : {', '.join(CORRECT_FEATURES)}")

    csv_files = []

    for path in sorted(input_dir.rglob("*.csv")):
        resolved = path.resolve()

        # Prevent output CSVs from being treated as input datasets.
        if (
            resolved == output_dir
            or output_dir in resolved.parents
        ):
            continue

        # Skip summary/helper CSVs that are not simulated datasets
        # (they lack the covariate columns X1-X7 and the treatment D).
        header = pd.read_csv(path, nrows=0).columns
        if not set(MAIN_EFFECTS + ["D"]).issubset(header):
            print(f"Skipping non-dataset file: {path.name}")
            continue

        csv_files.append(path)

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV datasets found under: {input_dir}"
        )

    print(f"\nFound {len(csv_files)} CSV dataset(s).")

    models = make_models()

    all_results = []
    failures = []

    for dataset_number, path in enumerate(csv_files, start=1):
        print("\n" + "=" * 72)
        print(
            f"DATASET {dataset_number}/{len(csv_files)}: {path.name}"
        )
        print("=" * 72)

        try:
            df, y, true_ps, true_ps_column = prepare_dataset(path)

            print(f"Observations: {len(df)}")
            print(
                f"Treatment counts: D=0: {np.sum(y == 0)}, "
                f"D=1: {np.sum(y == 1)}"
            )

            if true_ps_column:
                print(f"True PS column: {true_ps_column}")
            else:
                print(
                    "WARNING: No recognized true PS column found. "
                    "PS estimation error metrics will be NaN."
                )

            for model_name, model_template in models.items():
                try:
                    result = process_one_model(
                        path=path,
                        df=df,
                        y=y,
                        true_ps=true_ps,
                        true_ps_column=true_ps_column,
                        model_name=model_name,
                        model_template=model_template,
                        output_dir=output_dir,
                    )

                    all_results.append(result)

                except Exception as exc:
                    message = (
                        f"{path.name} | {model_name}: "
                        f"{type(exc).__name__}: {exc}"
                    )

                    print(f"ERROR: {message}")

                    failures.append({
                        "dataset": path.name,
                        "scenario": SCENARIO,
                        "model": model_name,
                        "error": message,
                    })

        except Exception as exc:
            message = (
                f"{path.name}: {type(exc).__name__}: {exc}"
            )

            print(f"DATASET ERROR: {message}")

            failures.append({
                "dataset": path.name,
                "scenario": SCENARIO,
                "model": "",
                "error": message,
            })

    # ========================================================
    # 11. COMBINED RESULTS
    # ========================================================

    tables_root = output_dir / "tables"
    tables_root.mkdir(parents=True, exist_ok=True)

    if all_results:
        results_df = pd.DataFrame(all_results)

        results_df.to_csv(
            tables_root / "all_ps_metrics.csv",
            index=False,
        )

        metric_columns = [
            "OOF_ROC_AUC",
            "OOF_Brier_Score",
            "OOF_Log_Loss",
            "PS_RMSE",
            "PS_MAE",
            "PS_bias",
            "PS_R2",
            "PS_correlation",
            "estimated_PS_share_outside_0.05_0.95",
        ]

        available_metrics = [
            column
            for column in metric_columns
            if column in results_df.columns
        ]

        aggregate = (
            results_df.groupby(
                ["scenario", "model"],
                dropna=False,
            )[available_metrics]
            .agg(["mean", "std", "count"])
        )

        aggregate.columns = [
            f"{metric}_{statistic}"
            for metric, statistic in aggregate.columns
        ]

        aggregate.reset_index().to_csv(
            tables_root / "aggregate_metrics_by_scenario_model.csv",
            index=False,
        )

        print("\nCombined results saved.")

    else:
        print(
            "\nNo combinations completed successfully. "
            "Check the errors above."
        )

    if failures:
        pd.DataFrame(failures).to_csv(
            tables_root / "failed_combinations.csv",
            index=False,
        )

        print(
            f"Failed combinations saved: "
            f"{tables_root / 'failed_combinations.csv'}"
        )

    # ========================================================
    # 12. SAVE EXPERIMENT CONFIGURATION
    # ========================================================

    configuration = {
        "input_directory": str(input_dir),
        "output_directory": str(output_dir),
        "scenario": SCENARIO,
        "n_folds": N_FOLDS,
        "random_state": RANDOM_STATE,
        "models": list(models.keys()),
        "features": CORRECT_FEATURES,
        "main_effects": MAIN_EFFECTS,
        "interactions": INTERACTION_NAMES,
        "rf_n_estimators": RF_N_ESTIMATORS,
        "rf_min_samples_leaf": RF_MIN_SAMPLES_LEAF,
        "true_ps_candidates": TRUE_PS_CANDIDATES,
        "prediction_type": "out_of_fold",
        "full_data_model_usage": (
            "Saved fitted model and descriptive summaries only; "
            "not used for OOF metrics."
        ),
        "successful_combinations": len(all_results),
        "failed_combinations": len(failures),
    }

    with open(
        output_dir / "experiment_config.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(configuration, file, indent=4)

    print("\n" + "=" * 72)
    print("EXPERIMENT FINISHED")
    print(f"Successful combinations: {len(all_results)}")
    print(f"Failed combinations:     {len(failures)}")
    print(f"Outputs saved to:        {output_dir}")
    print("=" * 72)


if __name__ == "__main__":
    main()