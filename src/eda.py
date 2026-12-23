"""Análise exploratória do período de treinamento (sem tocar em teste)."""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.split import load_splits

FIGURES_DIR = config.ROOT_DIR / "reports" / "figures"


def _save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=120, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {path}")


def describe(train: pd.DataFrame, raw: pd.DataFrame) -> None:
    close = train["Close"]
    ret = train["return_1d"].dropna()

    print("=== Período de treinamento ===")
    print(f"Registros: {len(train)}")
    print(
        f"Período: {train['Date'].min():%Y-%m-%d} a "
        f"{train['Date'].max():%Y-%m-%d}"
    )
    print("\n=== Close ===")
    print(
        f"média={close.mean():.2f} mediana={close.median():.2f} "
        f"min={close.min():.2f} max={close.max():.2f} "
        f"desvio={close.std():.2f}"
    )

    print("\n=== Retornos diários ===")
    print(
        f"n={len(ret)} média={ret.mean():.5f} desvio={ret.std():.5f} "
        f"min={ret.min():.5f} max={ret.max():.5f}"
    )
    print(
        f"p05={ret.quantile(0.05):.4f} p25={ret.quantile(0.25):.4f} "
        f"p50={ret.quantile(0.50):.4f} p75={ret.quantile(0.75):.4f} "
        f"p95={ret.quantile(0.95):.4f} assimetria={ret.skew():.2f}"
    )
    print(f"% retornos positivos: {(ret > 0).mean() * 100:.1f}%")

    ranked = train.loc[ret.index, ["Date", "return_1d"]]
    print("\n=== Maiores altas ===")
    print(ranked.nlargest(3, "return_1d").to_string(index=False))
    print("\n=== Maiores quedas ===")
    print(ranked.nsmallest(3, "return_1d").to_string(index=False))

    # Divergência Close x Adj Close (apenas observação, sem atribuir causa)
    sub = raw[
        (raw["Date"] >= train["Date"].min())
        & (raw["Date"] <= train["Date"].max())
    ].copy()
    sub["diff"] = sub["Adj Close"] - sub["Close"]
    div = sub[sub["diff"].abs() > 1e-9]
    print("\n=== Close x Adj Close (treino) ===")
    print(
        f"linhas com divergência: {len(div)} de {len(sub)} "
        f"({len(div) / len(sub) * 100:.1f}%)"
    )
    if len(div):
        first = div.iloc[0]
        print(
            f"primeira divergência: {first['Date']:%Y-%m-%d} "
            f"(Close={first['Close']:.2f}, Adj Close={first['Adj Close']:.2f})"
        )
        print(
            f"diferença mínima={div['diff'].min():.2f} "
            f"máxima={div['diff'].max():.2f}"
        )
        print(
            f"datas com mudança de diferença: "
            f"{int((div['diff'].diff().abs() > 1e-6).sum())}"
        )

    # Possíveis anomalias (apenas sinalizadas)
    print("\n=== Possíveis anomalias (não removidas) ===")
    z = (ret - ret.mean()) / ret.std()
    outliers_ret = train.loc[ret.index[ret.abs() > 0.10], ["Date", "return_1d"]]
    print(f"retornos > 10% em módulo: {len(outliers_ret)}")
    if len(outliers_ret):
        print(outliers_ret.to_string(index=False))
    print(f"retornos |z| > 3: {int((z.abs() > 3).sum())}")

    vol_med = train["Volume"].median()
    vol_out = train[train["Volume"] > 5 * vol_med]
    print(
        f"volume > 5x mediana ({vol_med:,.0f}): {len(vol_out)} "
        f"datas: {[f'{d:%Y-%m-%d}' for d in vol_out['Date']]}"
    )

    bad_ohlc = sub[sub["High"] < sub[["Open", "Close"]].max(axis=1)]
    print(f"High menor que Open/Close: {len(bad_ohlc)}")
    neg_range = train[train["daily_range"] < 0]
    print(f"daily_range negativo: {len(neg_range)}")


def plots(train: pd.DataFrame, raw: pd.DataFrame) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "font.size": 11,
        }
    )

    # 1) Histórico do fechamento com médias móveis
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(train["Date"], train["Close"], label="Fechamento", color="#1f2937")
    for col, color in (("sma_5", "#2563eb"), ("sma_10", "#16a34a"), ("sma_20", "#dc2626")):
        ax.plot(train["Date"], train[col], label=f"Média móvel {col[4:]}", linewidth=1.2, color=color)
    ax.set_title("PETR4 — Fechamento e médias móveis (período de treinamento)")
    ax.set_xlabel("Data")
    ax.set_ylabel("Preço de fechamento (R$)")
    ax.legend()
    fig.autofmt_xdate()
    _save(fig, "close_history.png")

    # 2) Distribuição dos retornos diários
    ret = train["return_1d"].dropna()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(ret * 100, bins=50, color="#2563eb", edgecolor="white")
    ax.axvline(0, color="#374151", linestyle="--", linewidth=1)
    ax.set_title("Distribuição dos retornos diários (período de treinamento)")
    ax.set_xlabel("Retorno diário (%)")
    ax.set_ylabel("Frequência")
    _save(fig, "returns_distribution.png")

    # 3) Volume negociado
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(train["Date"], train["Volume"] / 1e6, color="#64748b", width=1.0)
    ax.set_title("Volume negociado (período de treinamento)")
    ax.set_xlabel("Data")
    ax.set_ylabel("Volume (milhões de ações)")
    fig.autofmt_xdate()
    _save(fig, "volume.png")


def main() -> None:
    if not (config.PROCESSED_DIR / "dataset.csv").exists():
        raise FileNotFoundError("Execute python -m src.features antes do EDA")

    raw = pd.read_csv(config.RAW_CSV, parse_dates=["Date"])
    splits = load_splits(config.PROCESSED_DIR / "dataset.csv")
    train = splits["train"]

    describe(train, raw)
    plots(train, raw)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[erro] {exc}", file=sys.stderr)
        sys.exit(1)
