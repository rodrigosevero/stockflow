"""Conciliação de previsões pendentes com fechamentos realizados."""

from __future__ import annotations

from datetime import date, datetime, timezone

from api import database
from src import calendar_b3, config

CREATED_FMT = "%Y-%m-%dT%H:%M:%SZ"


def _parse_utc(value: str) -> datetime:
    return datetime.strptime(value, CREATED_FMT).replace(tzinfo=timezone.utc)


def reconcile_pending(now: datetime | None = None, path=None) -> dict:
    """Avalia pendências: legítimas, retroativas (excluídas) ou aguardando."""
    database.init_db(path)
    history = {
        row["date"]: float(row["close"])
        for row in database.market_history_rows(config.TICKER, path=path)
    }

    stats = {"evaluated": 0, "excluded": 0, "pending": 0, "details": []}
    for pred in database.pending_predictions(path):
        ref_date = date.fromisoformat(pred["reference_date"])
        target = calendar_b3.next_session(ref_date)
        target_iso = target.isoformat()
        actual = history.get(target_iso)
        created_at = _parse_utc(pred["created_at"])
        close_utc = calendar_b3.session_close_utc(target)

        abs_err = (
            abs(float(pred["predicted_close"]) - actual)
            if actual is not None
            else None
        )
        pct_err = (
            abs_err / actual * 100 if actual not in (None, 0) else None
        )

        if created_at >= close_utc:
            # Previsão registrada depois do fechamento alvo: sem comprovação
            # temporal, permanece auditável mas fora das métricas.
            database.update_prediction_evaluation(
                pred["id"],
                target_date=target_iso,
                actual_close=actual,
                absolute_error=abs_err,
                percentage_error=pct_err,
                status="excluded",
                exclusion_reason="retroactive",
                evaluated_at=database.utc_now_iso(),
                path=path,
            )
            stats["excluded"] += 1
            stats["details"].append(f"id={pred['id']} excluída (retroativa)")
        elif actual is not None:
            database.update_prediction_evaluation(
                pred["id"],
                target_date=target_iso,
                actual_close=actual,
                absolute_error=abs_err,
                percentage_error=pct_err,
                status="evaluated",
                exclusion_reason=None,
                evaluated_at=database.utc_now_iso(),
                path=path,
            )
            stats["evaluated"] += 1
            stats["details"].append(
                f"id={pred['id']} avaliada (alvo {target_iso}, close {actual:.2f})"
            )
        else:
            stats["pending"] += 1
            stats["details"].append(
                f"id={pred['id']} pendente (aguardando fechamento {target_iso})"
            )

    return stats
