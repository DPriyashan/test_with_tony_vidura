"""
diagnostics.py

Diagnostics for population and sample covariance/correlation matrices.

Expected input files in the same directory as this script:
    independent_covariates.pkl
    correlated_covariates.pkl
    correlation_matrices.pkl

Outputs:
    correlation_visualization/population_matrices/
        independent_population_covariance.png
        correlated_population_correlation.png
    correlation_visualization/sample_matrices/
        independent_sample_covariance_n*.png
        independent_sample_correlation_n*.png
        correlated_sample_covariance_n*.png
        correlated_sample_correlation_n*.png
    correlation_visualization/diagnostics_summary.csv

Assumptions:
    - Independent covariates are standardized, so their population
      covariance matrix is the identity matrix.
    - correlation_matrices.pkl maps sample sizes to the SAME intended
      population correlation matrix. If matrices differ by n, each
      matrix is checked against its matching sample size instead.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # save to files without opening a window (works in any environment)
import matplotlib.pyplot as plt



# ============================================================
# PATHS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR 

# Main folder for all covariance/correlation visualizations
VISUALIZATION_DIR = DATA_DIR / "correlation_visualization"

POPULATION_DIR = VISUALIZATION_DIR / "population_matrices"
SAMPLE_DIR = VISUALIZATION_DIR / "sample_matrices"

POPULATION_DIR.mkdir(parents=True, exist_ok=True)
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

# Input files remain in the same directory as diagnostics.py
INDEPENDENT_FILE = SCRIPT_DIR / "independent_covariates.pkl"
CORRELATED_FILE = SCRIPT_DIR / "correlated_covariates.pkl"
CORRELATION_FILE = SCRIPT_DIR / "correlation_matrices.pkl"


# ============================================================
# LOAD PICKLE FILES SAFELY
# ============================================================

def load_pickle(path):
    """Load a pickle file and give a helpful error if it is missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found:\n{path}\n"
            "Place the file in the same directory as diagnostics.py, "
            "or update its path in this script."
        )

    with path.open("rb") as file:
        return pickle.load(file)


# ============================================================
# MATRIX VALIDATION AND PROPERTIES
# ============================================================

def matrix_diagnostics(matrix, name, kind="covariance"):
    """
    Validate a covariance/correlation matrix and return its properties.

    kind must be 'covariance' or 'correlation'.
    """
    M = np.asarray(matrix, dtype=float)

    print(f"\n{name}")
    print("=" * 72)

    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(
            f"{name} must be a square 2D matrix; got shape {M.shape}."
        )

    if not np.all(np.isfinite(M)):
        raise ValueError(f"{name} contains NaN or infinite values.")

    symmetric = bool(np.allclose(M, M.T, atol=1e-8))
    if not symmetric:
        print("WARNING: Matrix is not symmetric within tolerance.")

    # Eigenvalues are computed from the symmetrized matrix to avoid
    # numerical errors from tiny floating-point asymmetries.
    M_sym = (M + M.T) / 2
    eigenvalues = np.linalg.eigvalsh(M_sym)

    positive_definite = bool(np.all(eigenvalues > 1e-10))
    positive_semidefinite = bool(np.all(eigenvalues >= -1e-10))

    unit_diagonal = None
    if kind == "correlation":
        unit_diagonal = bool(
            np.allclose(np.diag(M), 1.0, atol=1e-8)
        )

    print("Matrix:")
    print(np.array2string(M, precision=4, suppress_small=True))
    print("\nProperties:")
    print("Shape:", M.shape)
    print("Symmetric:", symmetric)
    print("Positive definite:", positive_definite)
    print("Positive semidefinite:", positive_semidefinite)
    print(f"Minimum eigenvalue: {eigenvalues.min():.8f}")
    print(f"Maximum eigenvalue: {eigenvalues.max():.8f}")

    if unit_diagonal is not None:
        print("Diagonal all 1:", unit_diagonal)

    return {
        "name": name,
        "dimension": M.shape[0],
        "symmetric": symmetric,
        "positive_definite": positive_definite,
        "positive_semidefinite": positive_semidefinite,
        "minimum_eigenvalue": float(eigenvalues.min()),
        "maximum_eigenvalue": float(eigenvalues.max()),
        "unit_diagonal": unit_diagonal,
    }


# ============================================================
# HEATMAP
# ============================================================

def save_heatmap(matrix, title, filepath, value_label):
    """Save a labelled heatmap of a square matrix."""
    M = np.asarray(matrix, dtype=float)
    p = M.shape[0]
    labels = [f"X{i}" for i in range(1, p + 1)]

    fig, ax = plt.subplots(figsize=(10, 8))

    # Use a fixed range for correlations, and a symmetric range for
    # covariance matrices so that positive/negative values are visible.
    if "correlation" in title.lower():
        vmin, vmax = -1, 1
    else:
        vmax_abs = float(np.max(np.abs(M))) if M.size else 1.0
        if vmax_abs == 0:
            vmax_abs = 1.0
        vmin, vmax = -vmax_abs, vmax_abs

    image = ax.imshow(
        M,
        cmap="coolwarm",
        aspect="equal",
        vmin=vmin,
        vmax=vmax,
    )

    fig.colorbar(image, ax=ax, label=value_label)
    ax.set_xticks(range(p), labels=labels, rotation=45, ha="right")
    ax.set_yticks(range(p), labels=labels)
    ax.set_xlabel("Covariates")
    ax.set_ylabel("Covariates")
    ax.set_title(title)

    # Annotate values, adjusting font size for matrix dimension.
    fontsize = max(5, min(9, 120 // max(p, 1)))
    for i in range(p):
        for j in range(p):
            ax.text(
                j, i, f"{M[i, j]:.2f}",
                ha="center", va="center", fontsize=fontsize
            )

    fig.tight_layout()
    fig.savefig(filepath, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Confirm the file really exists on disk.
    if not Path(filepath).is_file():
        raise RuntimeError(f"Heatmap was NOT saved: {filepath}")

    print(f"Heatmap saved: {Path(filepath).resolve()}")


# ============================================================
# VALIDATE DATA DICTIONARIES
# ============================================================

def validate_sample_dictionary(data, name):
    """Ensure data is a non-empty dict of sample size -> DataFrame."""
    if not isinstance(data, dict) or not data:
        raise ValueError(
            f"{name} must be a non-empty dictionary keyed by sample size."
        )

    for n, X in data.items():
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                f"{name}[{n}] must be a pandas DataFrame; "
                f"got {type(X).__name__}."
            )
        if X.empty:
            raise ValueError(f"{name}[{n}] is empty.")
        if not np.all(np.isfinite(X.to_numpy(dtype=float))):
            raise ValueError(f"{name}[{n}] contains NaN or infinite values.")


def get_population_correlation(correlation_matrices, n):
    """
    Get the population correlation matrix associated with n.

    If there is no exact n key, use the first available matrix, assuming
    the population matrix is common across sample sizes.
    """
    if not isinstance(correlation_matrices, dict) or not correlation_matrices:
        raise ValueError(
            "correlation_matrices.pkl must contain a non-empty dictionary."
        )

    if n in correlation_matrices:
        return np.asarray(correlation_matrices[n], dtype=float)

    # Pickle dictionaries sometimes use string keys.
    if str(n) in correlation_matrices:
        return np.asarray(correlation_matrices[str(n)], dtype=float)

    first_key = sorted(correlation_matrices.keys(), key=str)[0]
    print(
        f"Note: no population correlation matrix keyed by n={n}; "
        f"using entry {first_key!r}. This assumes Sigma is common across n."
    )
    return np.asarray(correlation_matrices[first_key], dtype=float)


# ============================================================
# MAIN
# ============================================================

def main():
    # Show exactly where the outputs will be written (full path).
    print("Reading input files from:", SCRIPT_DIR)
    print("Saving outputs to:      ", VISUALIZATION_DIR.resolve())

    # Load files
    independent_data = load_pickle(INDEPENDENT_FILE)
    correlated_data = load_pickle(CORRELATED_FILE)
    correlation_matrices = load_pickle(CORRELATION_FILE)

    validate_sample_dictionary(independent_data, "independent_data")
    validate_sample_dictionary(correlated_data, "correlated_data")

    independent_ns = set(independent_data.keys())
    correlated_ns = set(correlated_data.keys())

    if independent_ns != correlated_ns:
        print(
            "WARNING: independent and correlated sample-size keys differ.\n"
            f"Independent: {sorted(independent_ns, key=str)}\n"
            f"Correlated: {sorted(correlated_ns, key=str)}"
        )

    # Determine dimension from the first independent sample.
    first_n = sorted(independent_data.keys(), key=lambda x: int(x))[0]
    p = independent_data[first_n].shape[1]

    # Check matching covariate dimensions.
    for data_name, data in (
        ("independent_data", independent_data),
        ("correlated_data", correlated_data),
    ):
        for n, X in data.items():
            if X.shape[1] != p:
                raise ValueError(
                    f"{data_name}[{n}] has {X.shape[1]} columns; expected {p}."
                )

    summary_rows = []

    # --------------------------------------------------------
    # Population matrix: independent standardized covariates
    # --------------------------------------------------------
    print("\n" + "#" * 80)
    print("INDEPENDENT POPULATION COVARIANCE MATRIX")
    print("#" * 80)

    population_covariance_ind = np.eye(p)

    result = matrix_diagnostics(
        population_covariance_ind,
        "Independent population covariance matrix (I)",
        kind="covariance",
    )
    result["matrix_type"] = "population_covariance_independent"
    result["n"] = np.nan
    summary_rows.append(result)

    save_heatmap(
        population_covariance_ind,
        "Independent Population Covariance Matrix (I)",
        POPULATION_DIR / "independent_population_covariance.png",
        "Covariance",
    )

    # --------------------------------------------------------
    # Population correlation matrix: correlated covariates
    # --------------------------------------------------------
    print("\n" + "#" * 80)
    print("CORRELATED POPULATION CORRELATION MATRIX")
    print("#" * 80)

    population_corr = get_population_correlation(
        correlation_matrices, first_n
    )

    if population_corr.shape != (p, p):
        raise ValueError(
            f"Population correlation matrix has shape {population_corr.shape}; "
            f"expected {(p, p)}."
        )

    result = matrix_diagnostics(
        population_corr,
        "Correlated population correlation matrix (Sigma)",
        kind="correlation",
    )
    result["matrix_type"] = "population_correlation_correlated"
    result["n"] = np.nan
    summary_rows.append(result)

    save_heatmap(
        population_corr,
        "Correlated Population Correlation Matrix (Sigma)",
        POPULATION_DIR / "correlated_population_correlation.png",
        "Correlation",
    )

    # --------------------------------------------------------
    # Sample matrices, for each sample size
    # --------------------------------------------------------
    common_ns = sorted(
        independent_ns | correlated_ns,
        key=lambda x: int(x),
    )

    for n in common_ns:
        print("\n" + "=" * 80)
        print(f"SAMPLE SIZE: n = {n}")
        print("=" * 80)

        for structure, data_dict in (
            ("independent", independent_data),
            ("correlated", correlated_data),
        ):
            if n not in data_dict:
                continue

            X = data_dict[n]
            sample_cov = X.cov().to_numpy()
            sample_corr = X.corr().to_numpy()

            for matrix_name, matrix, kind in (
                ("covariance", sample_cov, "covariance"),
                ("correlation", sample_corr, "correlation"),
            ):
                result = matrix_diagnostics(
                    matrix,
                    f"{structure.capitalize()} sample {matrix_name}, n={n}",
                    kind=kind,
                )
                result["matrix_type"] = f"sample_{matrix_name}_{structure}"
                result["n"] = n
                summary_rows.append(result)

                save_heatmap(
                    matrix,
                    f"{structure.capitalize()} Sample {matrix_name.title()} (n={n})",
                    SAMPLE_DIR / f"{structure}_sample_{matrix_name}_n{n}.png",
                    "Correlation" if kind == "correlation" else "Covariance",
                )

            # Compare correlated sample correlation with population Sigma.
            if structure == "correlated":
                sigma_n = get_population_correlation(
                    correlation_matrices, n
                )

                if sigma_n.shape != sample_corr.shape:
                    print(
                        f"WARNING: cannot compare sample correlation at n={n}: "
                        f"sample shape {sample_corr.shape}, "
                        f"population shape {sigma_n.shape}."
                    )
                    continue

                abs_diff = np.abs(sample_corr - sigma_n)
                max_diff = float(abs_diff.max())
                mean_diff = float(abs_diff.mean())

                print("\nPopulation vs sample correlation:")
                print(f"Maximum absolute difference: {max_diff:.6f}")
                print(f"Mean absolute difference:    {mean_diff:.6f}")

                summary_rows.append({
                    "name": f"Population-sample correlation difference, n={n}",
                    "dimension": p,
                    "symmetric": None,
                    "positive_definite": None,
                    "positive_semidefinite": None,
                    "minimum_eigenvalue": np.nan,
                    "maximum_eigenvalue": np.nan,
                    "unit_diagonal": None,
                    "matrix_type": "population_sample_correlation_difference",
                    "n": n,
                    "max_abs_difference": max_diff,
                    "mean_abs_difference": mean_diff,
                })

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------
    summary = pd.DataFrame(summary_rows)
    summary_path = VISUALIZATION_DIR / "diagnostics_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "#" * 80)
    print("DIAGNOSTICS COMPLETED")
    print("#" * 80)
    print(f"Population heatmaps: {POPULATION_DIR}")
    print(f"Sample heatmaps:     {SAMPLE_DIR}")
    print(f"Summary CSV:         {summary_path}")


if __name__ == "__main__":
    main()