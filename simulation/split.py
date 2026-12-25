"""
simulation/split.py  --  THE ONE TRAIN/TEST SPLIT USED BY THE WHOLE PROJECT

Purpose
-------
Every dataset is split 80% train / 20% test. The split is made ONCE, by
simulation/tune_all.py, and the test row numbers are saved. The main run reads
the saved row numbers, so the tuning and the fitting always use exactly the
same people. This file holds the split function so there is a single copy.

Relation to other scripts
-------------------------
    simulation/tune_all.py       calls make_split() for every dataset and saves
                                 the test rows (plus split_fingerprint()).
    simulation/run_monte_carlo.py  (next step) reads those saved rows.

Seeds
-----
    fit_seed    drawn from the main seed-42 stream, one per dataset.
    split_seed  computed from fit_seed by a FIXED formula (split_seed_from_fit_seed),
                so it never uses up the main random stream and can be recomputed
                by anyone from the saved fit_seed.
"""

import hashlib                                   # fingerprints
from pathlib import Path                         # saved tuning files

import numpy as np                               # arrays and the seed formula
import pandas as pd                              # reads the saved tuning CSVs
from sklearn.model_selection import train_test_split  # the stratified split

TEST_SIZE = 0.20                                 # 20% test, 80% train


def split_seed_from_fit_seed(fit_seed):
    """Turn a dataset's fit_seed into its split seed (fixed formula).

    The same fit_seed always gives the same split_seed. The result differs from
    fit_seed, so the split does not share a seed with the forests / CV folds.
    """
    return int(np.random.SeedSequence(int(fit_seed)).generate_state(1)[0] % (2**31 - 1))


def make_split(D, fit_seed, test_size=TEST_SIZE):
    """Stratified train/test split of one dataset.

    Stratified on the treatment D, so treated AND control people appear in both
    parts. Returns (train_idx, test_idx, split_seed), both index arrays sorted.
    """
    D = np.asarray(D).reshape(-1)
    split_seed = split_seed_from_fit_seed(fit_seed)
    train_idx, test_idx = train_test_split(
        np.arange(len(D)),
        test_size=test_size,
        random_state=split_seed,
        shuffle=True,
        stratify=D,
    )
    return np.sort(train_idx), np.sort(test_idx), split_seed


def split_fingerprint(test_idx):
    """SHA-256 of the test row numbers (to check a regenerated split matches)."""
    return hashlib.sha256(np.asarray(test_idx, dtype=np.int64).tobytes()).hexdigest()


def data_fingerprint(X, A, Y) -> str:
    """SHA-256 of one generated dataset (covariates, treatment, outcome)."""
    h = hashlib.sha256()
    for arr in (np.asarray(X), np.asarray(A), np.asarray(Y)):
        a = np.ascontiguousarray(arr)
        h.update(str(a.shape).encode())
        h.update(str(a.dtype).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def load_cell_tuning(tuning_dir, structure, setting, n):
    """Read what simulation/tune_all.py saved for one design cell.

    Returns {replication (1, 2, ...): record}. Each record holds fit_seed,
    data_sha256, split_sha256, the three tuned forest settings and the saved
    test row numbers. Returns {} if the cell's files do not exist.
    """
    label = f"{structure}_{setting}_{int(n)}"
    folder = Path(tuning_dir) / label
    selected_path = folder / f"{label}_selected.csv"
    split_path = folder / f"{label}_test_rows.csv"
    if not (selected_path.is_file() and split_path.is_file()):
        return {}
    selected = pd.read_csv(selected_path).drop_duplicates("replication", keep="last")
    splits = pd.read_csv(split_path, dtype={"test_rows": str}).drop_duplicates(
        "replication", keep="last").set_index("replication")
    out = {}
    for row in selected.itertuples(index=False):
        rep = int(row.replication)
        if rep not in splits.index:
            continue
        srow = splits.loc[rep]
        out[rep] = {
            "fit_seed": int(row.fit_seed),
            "split_seed": int(row.split_seed),
            "data_sha256": str(row.data_sha256),
            "split_sha256": str(srow["split_sha256"]),
            "settings": {
                "n_estimators": int(row.n_estimators),
                "min_samples_leaf": int(row.min_samples_leaf),
                "max_features": float(row.max_features),
            },
            "test_rows": np.array(str(srow["test_rows"]).split(), dtype=np.int64),
        }
    return out
