"""Coleta do histórico de preços da PETR4 via yfinance."""

from __future__ import annotations

import sys
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from src import config

# Fechamento do pregão na B3 (horário de São Paulo)
MARKET_CLOSE = dtime(18, 0)


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Achata MultiIndex de colunas retornado pelo yfinance."""
    if isinstance(df.columns, pd.MultiIndex):
        # Mantém o primeiro nível (ex.: 'Close') e descarta ticker
        df.columns = [
            col[0] if isinstance(col, tuple) else col for col in df.columns
        ]
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _drop_running_session(df: pd.DataFrame) -> pd.DataFrame:
    """Exclui o pregão corrente se ainda estiver em andamento.

    Critério conservador: em fuso America/Sao_Paulo, descarta a última data
    quando ela é hoje e o horário atual é anterior ao fechamento (18:00).
    """
    if df.empty:
        return df

    tz = ZoneInfo(config.TIMEZONE)
    now = datetime.now(tz)
    last_date = df["Date"].iloc[-1]

    if last_date.date() == now.date() and now.time() < MARKET_CLOSE:
        df = df.iloc[:-1]

    return df


def fetch_history(
    ticker: str = config.TICKER,
    period: str = config.PERIOD,
    interval: str = config.INTERVAL,
) -> pd.DataFrame:
    """Baixa o histórico e devolve DataFrame normalizado (pode estar vazio)."""
    try:
        raw = yf.download(
            ticker,
            period=period,
            interval=interval,
            auto_adjust=False,
            progress=False,
        )
    except Exception as exc:  # erro de conexão/rede
        raise RuntimeError(f"Falha ao baixar {ticker}: {exc}") from exc

    if raw is None or raw.empty:
        return pd.DataFrame()

    df = raw.reset_index()
    df = _normalize_columns(df)

    # Normaliza nome da coluna de data
    date_candidates = [c for c in df.columns if c.lower() in ("date", "datetime")]
    if date_candidates:
        df = df.rename(columns={date_candidates[0]: "Date"})

    missing = [c for c in config.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas ausentes no retorno: {missing}")

    df = df[config.REQUIRED_COLUMNS].copy()
    return df


def clean(df: pd.DataFrame, ticker: str = config.TICKER) -> pd.DataFrame:
    """Ordena, valida e remove pregão em andamento (sem imputar dados)."""
    if df.empty:
        return df

    df["Date"] = pd.to_datetime(df["Date"], utc=False)
    # Remove fuso se vier embutido, mantendo a data do pregão
    if getattr(df["Date"].dt, "tz", None) is not None:
        df["Date"] = df["Date"].dt.tz_localize(None)
    df["Date"] = df["Date"].dt.normalize()

    df = df.sort_values("Date").reset_index(drop=True)
    df = _drop_running_session(df).reset_index(drop=True)

    # Diagnóstico de qualidade
    if df["Date"].duplicated().any():
        dup = df.loc[df["Date"].duplicated(), "Date"].dt.strftime("%Y-%m-%d").tolist()
        raise ValueError(f"Datas duplicadas: {dup[:5]}")

    nulls = df.isna().sum()
    if int(nulls.sum()) > 0:
        raise ValueError(f"Valores ausentes: {nulls[nulls > 0].to_dict()}")

    price_cols = ["Open", "High", "Low", "Close", "Adj Close"]
    invalid = (df[price_cols] <= 0).any(axis=1) | (df["Volume"] < 0)
    if invalid.any():
        bad = df.loc[invalid, "Date"].dt.strftime("%Y-%m-%d").tolist()
        raise ValueError(f"Preços/volume inválidos em: {bad[:5]}")

    return df


def save(df: pd.DataFrame, path=config.RAW_CSV) -> None:
    """Salva CSV de forma atômica: só substitui se o resultado for válido."""
    if df.empty:
        raise ValueError("Nada para salvar: DataFrame vazio")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def run() -> pd.DataFrame:
    """Executa a coleta completa e devolve o DataFrame salvo."""
    df = fetch_history()

    if df.empty:
        print(
            f"[erro] yfinance retornou vazio para {config.TICKER}. "
            "Arquivo existente preservado."
        )
        return pd.DataFrame()

    df = clean(df)
    save(df)
    print(
        f"[ok] {config.TICKER}: {len(df)} registros "
        f"({df['Date'].min():%Y-%m-%d} a {df['Date'].max():%Y-%m-%d}) "
        f"-> {config.RAW_CSV}"
    )
    return df


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:  # noqa: BLE001
        print(f"[erro] {exc}", file=sys.stderr)
        sys.exit(1)
