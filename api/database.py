"""Persistência operacional em SQLite (sqlite3 nativo, sem ORM)."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src import config

UNIQUE_KEY = ("ticker", "model_sha256", "reference_date", "horizon")

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticker TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_sha256 TEXT NOT NULL,
    reference_date TEXT NOT NULL,
    reference_close REAL NOT NULL,
    target_date TEXT,
    horizon INTEGER NOT NULL,
    predicted_close REAL NOT NULL,
    predicted_change_pct REAL NOT NULL,
    lower_bound REAL NOT NULL,
    upper_bound REAL NOT NULL,
    confidence_level REAL NOT NULL,
    actual_close REAL,
    absolute_error REAL,
    percentage_error REAL,
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    evaluated_at TEXT,
    UNIQUE (ticker, model_sha256, reference_date, horizon)
);
CREATE INDEX IF NOT EXISTS idx_predictions_created
    ON predictions (created_at DESC, id DESC);
"""


def db_path() -> Path:
    """Caminho do banco operacional (configurável por variável de ambiente)."""
    return Path(
        os.getenv("STOCKFLOW_DB_PATH", str(config.DATA_DIR / "stockflow.db"))
    )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@contextmanager
def connect(path: Path | None = None):
    target = Path(path) if path else db_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(path: Path | None = None) -> None:
    with connect(path) as conn:
        conn.executescript(SCHEMA)


def check_db(path: Path | None = None) -> bool:
    try:
        with connect(path) as conn:
            conn.execute("SELECT 1").fetchone()
        return True
    except Exception:  # noqa: BLE001
        return False


def _row_to_dict(row: sqlite3.Row) -> dict:
    return {key: row[key] for key in row.keys()}


def insert_prediction(record: dict, path: Path | None = None) -> tuple[dict, bool]:
    """Insere previsão de forma idempotente; devolve (registro, criado)."""
    columns = [
        "ticker",
        "model_name",
        "model_version",
        "model_sha256",
        "reference_date",
        "reference_close",
        "target_date",
        "horizon",
        "predicted_close",
        "predicted_change_pct",
        "lower_bound",
        "upper_bound",
        "confidence_level",
        "status",
        "created_at",
    ]
    placeholders = ", ".join("?" for _ in columns)
    sql = (
        f"INSERT INTO predictions ({', '.join(columns)}) "
        f"VALUES ({placeholders}) "
        "ON CONFLICT (ticker, model_sha256, reference_date, horizon) DO NOTHING"
    )
    with connect(path) as conn:
        cursor = conn.execute(
            sql, [record.get(col) for col in columns]
        )
        created = cursor.rowcount > 0
        row = conn.execute(
            "SELECT * FROM predictions WHERE ticker = ? AND model_sha256 = ? "
            "AND reference_date = ? AND horizon = ?",
            (
                record["ticker"],
                record["model_sha256"],
                record["reference_date"],
                record["horizon"],
            ),
        ).fetchone()
    return _row_to_dict(row), created


def list_predictions(
    limit: int = 20,
    offset: int = 0,
    status: str | None = None,
    path: Path | None = None,
) -> tuple[list[dict], int]:
    where = " WHERE status = ?" if status else ""
    params: list = [status] if status else []
    with connect(path) as conn:
        total = conn.execute(
            f"SELECT COUNT(*) AS n FROM predictions{where}", params
        ).fetchone()["n"]
        rows = conn.execute(
            f"SELECT * FROM predictions{where} "
            "ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
            [*params, limit, offset],
        ).fetchall()
    return [_row_to_dict(r) for r in rows], int(total)


def latest_prediction(path: Path | None = None) -> dict | None:
    with connect(path) as conn:
        row = conn.execute(
            "SELECT * FROM predictions ORDER BY created_at DESC, id DESC LIMIT 1"
        ).fetchone()
    return _row_to_dict(row) if row else None


def operational_metrics(path: Path | None = None) -> dict:
    """Métricas calculadas apenas sobre previsões operacionais persistidas."""
    with connect(path) as conn:
        total = conn.execute("SELECT COUNT(*) AS n FROM predictions").fetchone()["n"]
        rows = conn.execute(
            "SELECT * FROM predictions WHERE status = 'evaluated' "
            "AND actual_close IS NOT NULL"
        ).fetchall()

    pending = int(total) - len(rows)
    if not rows:
        return {
            "total_predictions": int(total),
            "pending_predictions": int(pending),
            "evaluated_predictions": 0,
            "mae": None,
            "rmse": None,
            "mape": None,
            "directional_accuracy": None,
        }

    errors = [
        (float(r["predicted_close"]) - float(r["actual_close"])) for r in rows
    ]
    n = len(errors)
    mae = sum(abs(e) for e in errors) / n
    rmse = (sum(e**2 for e in errors) / n) ** 0.5
    mape = (
        sum(abs(e) / float(r["actual_close"]) for e, r in zip(errors, rows))
        / n
        * 100
    )

    hits = 0
    moves = 0
    for r in rows:
        ref = float(r["reference_close"])
        real_move = float(r["actual_close"]) - ref
        if real_move == 0:  # exclui apenas movimentos reais nulos
            continue
        moves += 1
        pred_move = float(r["predicted_close"]) - ref
        if (pred_move > 0) == (real_move > 0) and pred_move != 0:
            hits += 1
    directional = (hits / moves * 100) if moves else None

    return {
        "total_predictions": int(total),
        "pending_predictions": int(pending),
        "evaluated_predictions": n,
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "directional_accuracy": directional,
    }
