"""Série histórica de fechamentos reconstruída sem o CSV bruto."""

from __future__ import annotations

import json
from datetime import date
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src import calendar_b3, config

PRODUCTION_DIR = config.MODELS_DIR / "production"
TRAINING_DATES_CSV = PRODUCTION_DIR / "training_dates.csv"


@lru_cache(maxsize=1)
def training_series() -> tuple[tuple[str, float], ...]:
    """Fechamentos de treinamento (data, close) em ordem cronológica.

    Com o CSV bruto (desenvolvimento), usa datas e fechamentos do arquivo.
    Sem o CSV bruto, usa as datas preservadas em ``training_dates.csv``
    (ou, na ausência destas, os pregões do calendário B3) associadas aos
    fechamentos embutidos no artefato de produção, com validações rígidas.
    """
    if config.RAW_CSV.exists():
        raw = pd.read_csv(config.RAW_CSV, parse_dates=["Date"]).sort_values("Date")
        return tuple(
            (d.strftime("%Y-%m-%d"), float(c))
            for d, c in zip(raw["Date"], raw["Close"])
        )

    metadata = json.loads(
        (PRODUCTION_DIR / "metadata.json").read_text(encoding="utf-8")
    )
    model = joblib.load(PRODUCTION_DIR / "model.joblib")
    closes = np.asarray(model.model.endog, dtype=float).ravel()
    dates = _validated_dates(metadata, len(closes))
    return tuple(
        (day, float(close)) for day, close in zip(dates, closes)
    )


def _validated_dates(metadata: dict, expected: int) -> list[str]:
    """Datas em ordem, únicas, dentro dos limites e alinhadas ao calendário B3."""
    if TRAINING_DATES_CSV.exists():
        frame = pd.read_csv(TRAINING_DATES_CSV)
        if "date" not in frame.columns:
            raise ValueError("training_dates.csv sem coluna 'date'")
        dates = (
            pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d").tolist()
        )
        source = "training_dates.csv"
    else:
        sessions = calendar_b3.sessions_between(
            date.fromisoformat(metadata["training_start"]),
            date.fromisoformat(metadata["training_end"]),
        )
        dates = [day.isoformat() for day in sessions]
        source = "calendário B3"

    if len(dates) != expected:
        raise ValueError(
            f"{source}: {len(dates)} datas != {expected} observações do modelo"
        )
    if len(set(dates)) != len(dates) or dates != sorted(dates):
        raise ValueError(f"{source}: datas duplicadas ou fora de ordem")
    if (
        dates[0] != metadata["training_start"]
        or dates[-1] != metadata["training_end"]
    ):
        raise ValueError(f"{source}: limites não correspondem ao metadata")

    sessions = calendar_b3.sessions_between(
        date.fromisoformat(metadata["training_start"]),
        date.fromisoformat(metadata["training_end"]),
    )
    if [day.isoformat() for day in sessions] != dates:
        raise ValueError(f"{source}: datas não correspondem a pregões da B3")
    return dates
