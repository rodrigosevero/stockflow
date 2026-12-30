"""Execução diária: histórico, conciliação, estado ARIMA e previsão."""

from __future__ import annotations

import sys
from datetime import date, datetime

from api import database
from api.services import PredictionService, StaleHistoryError
from src import calendar_b3, config, market_history, reconcile


def run(now: datetime | None = None, path=None) -> dict:
    database.init_db(path)
    run_id = database.start_update_run(path)
    try:
        history_error: str | None = None
        update = {
            "inserted": 0,
            "identical": 0,
            "fetched": 0,
            "conflicts": [],
            "notes": [],
        }
        try:
            update = market_history.update_market_history(now=now, path=path)
        except market_history.MarketDataError as exc:
            history_error = str(exc)

        rec = reconcile.reconcile_pending(now=now, path=path)

        service = PredictionService()
        _, last_date = service.operational_state(path=path)
        data_status = service.data_status(last_date, path=path)

        prediction_row = None
        prediction_created = False
        stale_message = None
        if history_error is None and data_status == "ok":
            try:
                result = service.predict(config.TICKER, 1)
                record = {
                    **result,
                    "target_date": None,
                    "status": "pending",
                    "created_at": database.utc_now_iso(),
                }
                prediction_row, prediction_created = database.insert_prediction(
                    record, path
                )
            except StaleHistoryError as exc:
                stale_message = str(exc)
        else:
            stale_message = (
                history_error
                or "histórico operacional desatualizado; previsão não gerada"
            )

        pending_after = database.count_pending(path)

        status = "success" if history_error is None else "failed"
        message = stale_message or (
            f"novos={update['inserted']} avaliadas={rec['evaluated']} "
            f"excluidas={rec['excluded']} "
            f"pendencias_anteriores={rec['pending']} "
            f"pendentes_total={pending_after}"
        )
        database.finish_update_run(
            run_id,
            status=status,
            new_closes=update["inserted"],
            reconciled=rec["evaluated"],
            excluded=rec["excluded"],
            prediction_id=prediction_row["id"] if prediction_row else None,
            message=message,
            path=path,
        )

        return {
            "run_id": run_id,
            "status": status,
            "update": update,
            "reconcile": rec,
            "last_observation": last_date,
            "data_status": data_status,
            "prediction": prediction_row,
            "prediction_created": prediction_created,
            "pending_after": pending_after,
            "message": message,
        }
    except Exception as exc:  # noqa: BLE001
        database.finish_update_run(
            run_id, status="failed", message=str(exc), path=path
        )
        raise


def main() -> None:
    summary = run()
    upd, rec = summary["update"], summary["reconcile"]
    print(
        f"[histórico] +{upd['inserted']} novos | "
        f"{upd['identical']} idênticos | {upd['fetched']} recebidos"
    )
    if upd["conflicts"]:
        print(f"[histórico] divergências: {upd['conflicts']}")
    for note in upd["notes"]:
        print(f"[histórico] {note}")

    print(
        f"[conciliação] avaliadas={rec['evaluated']} "
        f"excluídas={rec['excluded']} "
        f"pendências anteriores={rec['pending']}"
    )
    for detail in rec["details"]:
        print(f"  - {detail}")

    if summary["prediction"] is not None:
        row = summary["prediction"]
        target = calendar_b3.next_session(
            date.fromisoformat(row["reference_date"])
        )
        tag = "nova" if summary["prediction_created"] else "já existente"
        print(
            f"[previsão] {tag} id={row['id']} ref={row['reference_date']} "
            f"(R$ {row['reference_close']:.2f}) -> próximo pregão {target} "
            f"previsto R$ {row['predicted_close']:.2f}"
        )
    else:
        print(f"[previsão] não gerada: {summary['message']}")

    print(
        f"[estado] última observação={summary['last_observation']} "
        f"pendentes totais={summary['pending_after']} "
        f"data_status={summary['data_status']} run={summary['status']}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[erro] {exc}", file=sys.stderr)
        sys.exit(1)
