"""Divisão temporal centralizada (treino / validação / teste)."""

from __future__ import annotations

import pandas as pd

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15


def temporal_split(
    df: pd.DataFrame,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> dict[str, pd.DataFrame]:
    """Divide cronologicamente, sem shuffle, e descarta fronteiras vazadas.

    Garante que a ``target_date`` de cada conjunto seja estritamente anterior
    à primeira ``Date`` do conjunto seguinte.
    """
    df = df.sort_values("Date").reset_index(drop=True)
    n = len(df)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    train = df.iloc[:n_train].copy()
    val = df.iloc[n_train : n_train + n_val].copy()
    test = df.iloc[n_train + n_val :].copy()

    # Purga de fronteira: remove amostras cujo alvo invade o conjunto seguinte
    if len(val):
        train = train[train["target_date"] < val["Date"].min()]
    if len(test):
        val = val[val["target_date"] < test["Date"].min()]
    if len(val) and len(test):
        train = train[train["target_date"] < val["Date"].min()]

    return {
        "train": train.reset_index(drop=True),
        "validation": val.reset_index(drop=True),
        "test": test.reset_index(drop=True),
    }


def load_splits(dataset_path) -> dict[str, pd.DataFrame]:
    """Lê ``dataset.csv`` e devolve os conjuntos da divisão temporal."""
    df = pd.read_csv(dataset_path, parse_dates=["Date", "target_date"])
    return temporal_split(df)
