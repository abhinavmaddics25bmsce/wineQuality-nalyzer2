"""DataLoader and preprocessing."""
import numpy as np
import pandas as pd
import config

NAMES = list(config.FEATURES)


def load_data(path=config.DATA_PATH):
    df = pd.read_csv(path)
    missing = [c for c in NAMES + ["quality"] if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    return df


def clean_data(df):
    """Drop the Id column, fill missing values with the median, remove duplicate rows.
    Duplicates are removed BEFORE splitting so one wine cannot be in train and test."""
    df = df[NAMES + ["quality"]].copy()
    df[NAMES] = df[NAMES].fillna(df[NAMES].median())
    df = df.dropna(subset=["quality"])
    return df.drop_duplicates().reset_index(drop=True)


def oversample(X, y, seed=config.SEED):
    """Balance classes by repeating random rows of the smaller classes.
    Call this on TRAINING data only."""
    X, y = np.asarray(X), np.asarray(y)
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    keep = []
    for c, n in zip(classes, counts):
        idx = np.flatnonzero(y == c)
        keep.append(idx)
        if n < counts.max():
            keep.append(rng.choice(idx, counts.max() - n, replace=True))
    keep = np.concatenate(keep)
    rng.shuffle(keep)
    return X[keep], y[keep]
