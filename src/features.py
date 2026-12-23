"""Engenharia de atributos e divisão temporal do StockFlow."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from src import config
from src.split import temporal_split

FEATURE_COLUMNS = [
    "Close",
    "Volume",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_5",
    "sma_5",
    "sma_10",
    "sma_20",
    "return_1d",
    "volatility_5",
    "volatility_20",
    "daily_range",
]


def load_raw() -> pd.DataFrame:
    """Lê o CSV bruto local (não altera o arquivo)."""
    df = pd.read_csv(
        config.RAW_CSV,
        parse_dates=["Date"],
    )
    return df.sort_values("Date").reset_index(drop=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Constrói atributos usando apenas informação disponível após o fechamento."""
    out = df[["Date", "Close", "High", "Low", "Volume"]].copy()

    close = out["Close"]
    for lag in (1, 2, 3, 5):
        out[f"lag_{lag}"] = close.shift(lag)

    for window in (5, 10, 20):
        out[f"sma_{window}"] = close.rolling(window, min_periods=window).mean()

    out["return_1d"] = close.pct_change()
    ret = out["return_1d"]
    for window in (5, 20):
        out[f"volatility_{window}"] = ret.rolling(
            window, min_periods=window
        ).std()

    out["daily_range"] = out["High"] - out["Low"]

    # Alvo: fechamento do próximo pregão e sua data
    out["target"] = close.shift(-1)
    out["target_date"] = out["Date"].shift(-1)

    return out


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separa dataset supervisionado e última linha válida para inferência."""
    feat = build_features(df)

    has_features = feat[FEATURE_COLUMNS].notna().all(axis=1)

    # Última linha com atributos completos (mesmo sem target)
    valid_features = feat[has_features]
    if valid_features.empty:
        raise ValueError("Nenhuma linha com atributos completos")

    latest = valid_features.iloc[[-1]].copy()

    supervised = feat[has_features & feat["target"].notna()].copy()
    supervised = supervised.dropna(subset=["target", "target_date"])
    supervised = supervised.reset_index(drop=True)

    ordered = (
        ["Date", "target_date"]
        + FEATURE_COLUMNS
        + ["target"]
    )
    supervised = supervised[ordered]
    latest = latest[["Date"] + FEATURE_COLUMNS]

    return supervised, latest


def validate(raw: pd.DataFrame, supervised: pd.DataFrame, splits: dict) -> None:
    """Validações funcionais essenciais."""
    num = supervised[FEATURE_COLUMNS + ["target"]]
    if num.isna().any().any():
        raise ValueError(
            f"NaN no dataset: {num.isna().sum()[num.isna().sum() > 0].to_dict()}"
        )
    if np.isinf(num.to_numpy()).any():
        raise ValueError("Infinitos no dataset supervisionado")

    if not supervised["Date"].is_monotonic_increasing:
        raise ValueError("Dates fora de ordem")

    # target deve igualar o próximo Close da série bruta
    expected = (
        raw.set_index("Date")["Close"]
        .shift(-1)
        .reindex(supervised["Date"])
        .to_numpy()
    )
    if not np.allclose(supervised["target"].to_numpy(), expected):
        raise ValueError("target não corresponde ao próximo Close")

    # Separação temporal entre conjuntos
    order = ["train", "validation", "test"]
    for cur, nxt in zip(order[:-1], order[1:]):
        if splits[cur].empty or splits[nxt].empty:
            raise ValueError(f"Conjunto vazio: {cur}/{nxt}")
        if splits[cur]["target_date"].max() >= splits[nxt]["Date"].min():
            raise ValueError(f"Vazamento temporal entre {cur} e {nxt}")


def main() -> None:
    raw = load_raw()
    supervised, latest = prepare(raw)
    splits = temporal_split(supervised)
    validate(raw, supervised, splits)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    supervised.to_csv(config.PROCESSED_DIR / "dataset.csv", index=False)
    for name, frame in splits.items():
        frame.to_csv(config.PROCESSED_DIR / f"{name}.csv", index=False)
    latest.to_csv(
        config.PROCESSED_DIR / "latest_features.csv", index=False
    )

    print(f"[ok] dataset supervisionado: {len(supervised)} linhas")
    for name in ("train", "validation", "test"):
        f = splits[name]
        print(
            f"     {name:10s}: {len(f):4d} linhas "
            f"({f['Date'].min():%Y-%m-%d} a {f['Date'].max():%Y-%m-%d}, "
            f"target_date até {f['target_date'].max():%Y-%m-%d})"
        )
    print(
        f"[ok] última linha para inferência: {latest['Date'].iloc[0]:%Y-%m-%d}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[erro] {exc}", file=sys.stderr)
        sys.exit(1)
