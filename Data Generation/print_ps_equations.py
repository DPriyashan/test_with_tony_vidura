"""
print_ps_equations.py

Print the TRUE logistic propensity-score equations used in the simulation
for the independent and correlated covariate structures.
"""

from pathlib import Path
import json


# LOAD CALIBRATED COEFFICIENTS

SCRIPT_DIR = Path(__file__).resolve().parent

COEFFICIENTS_FILE = SCRIPT_DIR / "ps_coefficients.json"

with open(COEFFICIENTS_FILE, "r", encoding="utf-8") as f:
    results = json.load(f)


# GET COEFFICIENTS

beta_independent = results["independent"]["coefficients"]
beta_correlated = results["correlated"]["coefficients"]


# FUNCTION TO CREATE EQUATION

def create_equation(beta):
    return (
        f"eta(X) = "
        f"{beta['beta0']:.6f} + "
        f"{beta['X1']:.6f} X1 + "
        f"{beta['X2']:.6f} X2 + "
        f"{beta['X3']:.6f} X3 + "
        f"{beta['X4']:.6f} X4 + "
        f"{beta['X5']:.6f} X5 + "
        f"{beta['X6']:.6f} X6 + "
        f"{beta['X7']:.6f} X7 + "
        f"{beta['X1_X2']:.6f} X1X2 + "
        f"{beta['X3_X6']:.6f} X3X6"
    )


# PRINT EQUATIONS

print("=" * 80)
print("TRUE LOGISTIC PROPENSITY-SCORE EQUATIONS")
print("=" * 80)

for number, label, key, beta in [
    (1, "INDEPENDENT COVARIATES", "independent", beta_independent),
    (2, "CORRELATED COVARIATES", "correlated", beta_correlated),
]:

    print(f"\n{number}. {label}")
    print("-" * 80)

    print(create_equation(beta))

    print("\nTRUE PROPENSITY SCORE (logistic, no clipping):")
    print("e(X) = 1 / (1 + exp(-eta(X)))")

    print(f"beta0 (calibrated intercept) = {beta['beta0']:.6f}")

    ps_mean = results[key]["diagnostics"]["ps_mean"]
    print(f"mean e(X) in reference sample = {ps_mean:.6f}")

    print()

print("=" * 80)