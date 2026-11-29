"""
generate_datasets_by_n.py

Generate separate datasets for every combination of:
    Covariate structures: independent, correlated
    CATE settings: S1 (complex linear), S2, S3, S4
    Sample sizes: 500, 2500, 5000

Output:
    24 dataset CSV files (2 structures x 4 settings x 3 sample sizes)
    1 summary CSV file

Each file is ONE example dataset per scenario (for inspection and EDA). It is
not the Monte Carlo study itself.

Random numbers: ONE generator, np.random.default_rng(BASE_SEED), is created
once before the loops and never reset. Every dataset is drawn from it one after
another, so the 24 datasets differ and re-running the script reproduces
exactly the same files.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from treatment_outcome import generate_dataset


# ============================================================
# 1. CONFIGURATION
# ============================================================

SAMPLE_SIZES = [500, 2500, 5000]

STRUCTURES = ["independent", "correlated"]

CATE_SETTINGS = ["S1", "S2", "S3", "S4"]

BASE_SEED = 42

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = SCRIPT_DIR / "generated_datasets"


# ============================================================
# 2. GENERATE ONE DATASET
# ============================================================

def build_one_dataset(n, structure, setting, rng):

    dataset = generate_dataset(
        n=n,
        structure=structure,
        setting=setting,
        rng=rng,
    )

    # Add scenario information
    dataset.insert(0, "setting", setting)
    dataset.insert(0, "structure", structure)
    dataset.insert(0, "n", n)

    return dataset


# ============================================================
# 3. GENERATE ALL DATASETS
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []

    # ONE generator for the whole script: created once here, outside the
    # loops, and never reset. Its stream moves forward with every dataset.
    rng = np.random.default_rng(BASE_SEED)

    for structure_index, structure in enumerate(STRUCTURES):

        for setting_index, setting in enumerate(CATE_SETTINGS):

            for n_index, n in enumerate(SAMPLE_SIZES):

                print(
                    f"\nGenerating: structure={structure}, "
                    f"setting={setting}, n={n}"
                )

                dataset = build_one_dataset(
                    n=n,
                    structure=structure,
                    setting=setting,
                    rng=rng,
                )

                filename = (
                    f"dataset_{structure}_{setting}_n{n}.csv"
                )

                output_path = OUTPUT_DIR / filename

                dataset.to_csv(output_path, index=False)

                print(f"Saved: {output_path}")
                print(f"Shape: {dataset.shape}")

                summary_rows.append({
                    "structure": structure,
                    "setting": setting,
                    "n": n,
                    "rows": len(dataset),
                    "treated_share": dataset["D"].mean(),
                    "mean_propensity_score": dataset["e_X"].mean(),
                    "mean_true_CATE": dataset["CATE_true"].mean(),
                    "mean_outcome": dataset["Y"].mean(),
                    "file": filename,
                })

    # Save summary
    summary = pd.DataFrame(summary_rows)

    summary_path = OUTPUT_DIR / "dataset_summary.csv"

    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 60)
    print("ALL DATASETS GENERATED SUCCESSFULLY")
    print("=" * 60)
    print(f"Number of datasets: {len(summary)}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Summary file: {summary_path}")


# CHANGED: removed the stray line "OUTPUT_DIR.mkdir(...)" that followed this
# block. It is already done inside main(), and as written it ran after main().
if __name__ == "__main__":
    main()