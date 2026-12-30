"""Atualização incremental do histórico operacional de fechamentos."""

from __future__ import annotations

import json
import time as time_module
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf

from api import database
from src import calendar_b3, config

CLOSE_COLUMN = "Close"


class MarketDataError(RuntimeError):
    """Falha ao obter fechamentos da fonte externa."""


def _production_metadata() -> dict:
    path = config.MODELS_DIR / "production" / "metadata.json"
    if not path.exists():
        raise MarketDataError("Metadata do modelo de produção ausente")
    return json.loads(path.read_text(encoding="utf-8"))


def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = [col[0] for col in df.columns]
    return df.reset_index()


def _download(start: date) -> pd.DataFrame:
    """Baixa com espera progressiva limitada em caso de 429/erro."""
    attempts = config.YAHOO_MAX_RETRIES + 1
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            raw = yf.download(
                config.TICKER,
                start=start.isoformat(),
                interval=config.INTERVAL,
                auto_adjust=False,
                progress=False,
            )
            if raw is not None and not raw.empty:
                return raw
            last_error = MarketDataError("retorno vazio da fonte")
        except Exception as exc:  # noqa: BLE001
            last_error = exc
        if attempt < attempts - 1:
            wait = config.YAHOO_RETRY_BASE_WAIT * (2**attempt)
            time_module.sleep(wait)
    raise MarketDataError(f"Falha ao obter dados: {last_error}")


def fetch_new_closes(
    since: date, now: datetime | None = None
) -> tuple[list[tuple[str, float]], list[str]]:
    """Retorna fechamentos válidos de pregões encerrados após ``since``."""
    raw = _download(since + timedelta(days=1))
    df = _flatten(raw)

    date_col = next(
        (c for c in df.columns if str(c).lower() in ("date", "datetime")), None
    )
    if date_col is None or CLOSE_COLUMN not in df.columns:
        raise MarketDataError("Resposta da fonte sem Date/Close")

    df["date"] = pd.to_datetime(df[date_col], utc=False)
    if getattr(df["date"].dt, "tz", None) is not None:
        df["date"] = df["date"].dt.tz_localize(None)
    df["date"] = df["date"].dt.normalize()

    local_now = calendar_b3.now_local(now)
    today = local_now.date()
    market_closed_today = local_now.time() >= calendar_b3.MARKET_CLOSE

    rows: list[tuple[str, float]] = []
    notes: list[str] = []
    for _, row in df.sort_values("date").iterrows():
        day: date = row["date"].date()
        if day <= since:
            continue
        if day > today or (day == today and not market_closed_today):
            notes.append(f"{day} ignorado (sessão em andamento/futura)")
            continue
        if not calendar_b3.is_session(day):
            notes.append(f"{day} ignorado (não é pregão da B3)")
            continue
        close = row[CLOSE_COLUMN]
        try:
            value = float(close)
        except (TypeError, ValueError):
            notes.append(f"{day} ignorado (Close inválido)")
            continue
        if not np.isfinite(value) or value <= 0:
            notes.append(f"{day} ignorado (preço inválido)")
            continue
        rows.append((day.isoformat(), value))

    return rows, notes


def update_market_history(
    now: datetime | None = None, path=None
) -> dict:
    """Atualiza market_history com fechamentos posteriores ao training_end."""
    database.init_db(path)
    metadata = _production_metadata()
    training_end = metadata["training_end"]

    last_stored = database.last_market_date(config.TICKER, path)
    reference = max(training_end, last_stored or training_end)

    rows, notes = fetch_new_closes(
        date.fromisoformat(reference), now=now
    )
    inserted, identical, conflicts = database.upsert_market_closes(
        config.TICKER, rows, path
    )

    return {
        "reference": reference,
        "fetched": len(rows),
        "inserted": inserted,
        "identical": identical,
        "conflicts": conflicts,
        "notes": notes,
    }
