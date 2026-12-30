"""Persistência operacional em SQLite (sqlite3 nativo, sem ORM)."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src import config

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
    exclusion_reason TEXT,
    UNIQUE (ticker, model_sha256, reference_date, horizon)
);
CREATE INDEX IF NOT EXISTS idx_predictions_created
    ON predictions (created_at DESC, id DESC);

CREATE TABLE IF NOT EXISTS market_history (
    ticker TEXT NOT NULL,
    date TEXT NOT NULL,
    close REAL NOT NULL,
    collected_at TEXT NOT NULL,
    UNIQUE (ticker, date)
);

CREATE TABLE IF NOT EXISTS update_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    new_closes INTEGER NOT NULL DEFAULT 0,
    reconciled INTEGER NOT NULL DEFAULT 0,
    excluded INTEGER NOT NULL DEFAULT 0,
    prediction_id INTEGER,
    message TEXT
);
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
    """Cria schema de forma idempotente e aplica migrações seguras."""
    with connect(path) as conn:
        conn.executescript(SCHEMA)
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(predictions)").fetchall()
        }
        if "exclusion_reason" not in columns:
            conn.execute("ALTER TABLE predictions ADD COLUMN exclusion_reason TEXT")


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
        cursor = conn.execute(sql, [record.get(col) for col in columns])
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


def pending_predictions(path: Path | None = None) -> list[dict]:
    with connect(path) as conn:
        rows = conn.execute(
            "SELECT * FROM predictions WHERE status = 'pending' ORDER BY id"
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def count_pending(path: Path | None = None) -> int:
    with connect(path) as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM predictions WHERE status = 'pending'"
        ).fetchone()
    return int(row["n"])


def update_prediction_evaluation(
    prediction_id: int,
    *,
    target_date: str | None,
    actual_close: float | None,
    absolute_error: float | None,
    percentage_error: float | None,
    status: str,
    exclusion_reason: str | None = None,
    evaluated_at: str | None = None,
    path: Path | None = None,
) -> None:
    """Atualiza apenas campos de avaliação; nunca altera a previsão original."""
    with connect(path) as conn:
        conn.execute(
            "UPDATE predictions SET target_date = ?, actual_close = ?, "
            "absolute_error = ?, percentage_error = ?, status = ?, "
            "exclusion_reason = ?, evaluated_at = ? WHERE id = ?",
            (
                target_date,
                actual_close,
                absolute_error,
                percentage_error,
                status,
                exclusion_reason,
                evaluated_at,
                prediction_id,
            ),
        )


# --------------------------------------------------------------------------
# Histórico operacional de fechamentos
# --------------------------------------------------------------------------

def market_history_rows(
    ticker: str | None = None,
    after: str | None = None,
    path: Path | None = None,
) -> list[dict]:
    clauses, params = [], []
    if ticker:
        clauses.append("ticker = ?")
        params.append(ticker)
    if after:
        clauses.append("date > ?")
        params.append(after)
    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    with connect(path) as conn:
        rows = conn.execute(
            f"SELECT * FROM market_history{where} ORDER BY date ASC", params
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def last_market_date(ticker: str, path: Path | None = None) -> str | None:
    with connect(path) as conn:
        row = conn.execute(
            "SELECT MAX(date) AS d FROM market_history WHERE ticker = ?",
            (ticker,),
        ).fetchone()
    return row["d"] if row and row["d"] else None


def upsert_market_closes(
    ticker: str, rows: list[tuple[str, float]], path: Path | None = None
) -> tuple[int, int, list[str]]:
    """Insere fechamentos em ordem; não sobrescreve; detecta divergências."""
    inserted = 0
    identical = 0
    conflicts: list[str] = []
    collected_at = utc_now_iso()
    with connect(path) as conn:
        for day, close in sorted(rows):
            existing = conn.execute(
                "SELECT close FROM market_history WHERE ticker = ? AND date = ?",
                (ticker, day),
            ).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO market_history (ticker, date, close, collected_at) "
                    "VALUES (?, ?, ?, ?)",
                    (ticker, day, float(close), collected_at),
                )
                inserted += 1
            elif abs(float(existing["close"]) - float(close)) <= 1e-6:
                identical += 1
            else:
                conflicts.append(
                    f"{day}: registrado={existing['close']} novo={close}"
                )
    return inserted, identical, conflicts


# --------------------------------------------------------------------------
# Registro das execuções
# --------------------------------------------------------------------------

def start_update_run(path: Path | None = None) -> int:
    with connect(path) as conn:
        cursor = conn.execute(
            "INSERT INTO update_runs (started_at, status) VALUES (?, 'running')",
            (utc_now_iso(),),
        )
        return int(cursor.lastrowid)


def finish_update_run(
    run_id: int,
    *,
    status: str,
    new_closes: int = 0,
    reconciled: int = 0,
    excluded: int = 0,
    prediction_id: int | None = None,
    message: str | None = None,
    path: Path | None = None,
) -> None:
    with connect(path) as conn:
        conn.execute(
            "UPDATE update_runs SET finished_at = ?, status = ?, new_closes = ?, "
            "reconciled = ?, excluded = ?, prediction_id = ?, message = ? "
            "WHERE id = ?",
            (
                utc_now_iso(),
                status,
                new_closes,
                reconciled,
                excluded,
                prediction_id,
                (message or "")[:500] or None,
                run_id,
            ),
        )


def last_successful_update(path: Path | None = None) -> str | None:
    with connect(path) as conn:
        row = conn.execute(
            "SELECT finished_at FROM update_runs WHERE status = 'success' "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()
    return row["finished_at"] if row else None


def list_update_runs(limit: int = 10) -> list[dict]:
    """Últimas execuções do daily_update (sem dados sensíveis)."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, started_at, finished_at, status, new_closes, reconciled, "
            "excluded, prediction_id, message FROM update_runs "
            "ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    items = []
    for row in rows:
        item = _row_to_dict(row)
        duration = None
        if item["finished_at"]:
            start = datetime.strptime(
                item["started_at"], "%Y-%m-%dT%H:%M:%SZ"
            ).replace(tzinfo=timezone.utc)
            end = datetime.strptime(
                item["finished_at"], "%Y-%m-%dT%H:%M:%SZ"
            ).replace(tzinfo=timezone.utc)
            duration = (end - start).total_seconds()
        item["duration_seconds"] = duration
        items.append(item)
    return items


def combined_market_history(
    start: str | None = None, end: str | None = None
) -> list[dict]:
    """Série local: histórico de treinamento + fechamentos operacionais."""
    from src.market_series import training_series

    series = dict(training_series())
    for row in market_history_rows(config.TICKER):
        series.setdefault(row["date"], float(row["close"]))

    items = sorted(series.items())
    if start:
        items = [(d, c) for d, c in items if d >= start]
    if end:
        items = [(d, c) for d, c in items if d <= end]
    return [{"date": d, "close": c} for d, c in items]


# --------------------------------------------------------------------------
# Métricas operacionais
# --------------------------------------------------------------------------

def _data_status(latest_date: str | None) -> str:
    if not latest_date:
        return "empty"
    from src import calendar_b3

    expected = calendar_b3.last_completed_session()
    return "ok" if latest_date >= expected.isoformat() else "stale"


def operational_metrics(path: Path | None = None) -> dict:
    """Métricas calculadas apenas sobre previsões operacionais legítimas."""
    with connect(path) as conn:
        total = conn.execute("SELECT COUNT(*) AS n FROM predictions").fetchone()["n"]
        excluded = conn.execute(
            "SELECT COUNT(*) AS n FROM predictions WHERE status = 'excluded'"
        ).fetchone()["n"]
        rows = [
            _row_to_dict(r)
            for r in conn.execute(
                "SELECT * FROM predictions WHERE status = 'evaluated' "
                "AND actual_close IS NOT NULL ORDER BY target_date ASC, id ASC"
            ).fetchall()
        ]

    pending = int(total) - int(excluded) - len(rows)
    latest_date = last_market_date(config.TICKER, path)
    last_update = last_successful_update(path)

    metrics = {
        "total_predictions": int(total),
        "pending_predictions": int(pending),
        "evaluated_predictions": len(rows),
        "excluded_predictions": int(excluded),
        "mae": None,
        "rmse": None,
        "mape": None,
        "directional_accuracy": None,
        "baseline_mae": None,
        "improvement_vs_naive_pct": None,
        "rolling_mae_20": None,
        "interval_coverage_pct": None,
        "latest_market_date": latest_date,
        "last_successful_update": last_update,
        "data_status": _data_status(latest_date),
        "monitoring_status": "insufficient_data",
    }

    if not rows:
        return metrics

    n = len(rows)
    errors = [float(r["predicted_close"]) - float(r["actual_close"]) for r in rows]
    abs_errors = [abs(e) for e in errors]
    mae = sum(abs_errors) / n
    rmse = (sum(e**2 for e in errors) / n) ** 0.5
    mape = (
        sum(abs(e) / float(r["actual_close"]) for e, r in zip(errors, rows))
        / n
        * 100
    )
    baseline_mae = (
        sum(abs(float(r["reference_close"]) - float(r["actual_close"])) for r in rows)
        / n
    )

    hits = moves = 0
    for r in rows:
        ref = float(r["reference_close"])
        real_move = float(r["actual_close"]) - ref
        if real_move == 0:
            continue
        moves += 1
        pred_move = float(r["predicted_close"]) - ref
        if pred_move != 0 and (pred_move > 0) == (real_move > 0):
            hits += 1
    directional = (hits / moves * 100) if moves else None

    covered = sum(
        1
        for r in rows
        if float(r["lower_bound"]) <= float(r["actual_close"]) <= float(r["upper_bound"])
    )

    window = config.ROLLING_EVAL_WINDOW
    rolling_mae = sum(abs_errors[-window:]) / window if n >= window else None

    metrics.update(
        {
            "mae": mae,
            "rmse": rmse,
            "mape": mape,
            "directional_accuracy": directional,
            "baseline_mae": baseline_mae,
            "improvement_vs_naive_pct": (
                100 * (baseline_mae - mae) / baseline_mae
                if baseline_mae > 0
                else None
            ),
            "rolling_mae_20": rolling_mae,
            "interval_coverage_pct": covered / n * 100,
        }
    )

    if rolling_mae is not None:
        limit = config.TEST_MAE_REFERENCE * (1 + config.MAE_DRIFT_THRESHOLD)
        metrics["monitoring_status"] = "normal" if rolling_mae <= limit else "attention"

    return metrics
