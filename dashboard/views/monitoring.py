"""Página 2 — Monitoramento operacional."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pandas as pd
import streamlit as st

from dashboard import charts, components
from dashboard.client import ApiError
from src import calendar_b3, config

STATUS_FILTERS = {
    "Todos": None,
    "Avaliadas": "evaluated",
    "Pendentes": "pending",
    "Excluídas": "excluded",
}

STATUS_LABELS = {
    "pending": "● Pendente",
    "evaluated": "● Avaliada",
    "excluded": "● Excluída",
}

STATUS_COLORS = {
    "● Pendente": "#F59E0B",
    "● Avaliada": "#10B981",
    "● Excluída": "#94A3B8",
}


def _parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def _target_session(row: dict) -> str | None:
    if row.get("target_date"):
        return row["target_date"]
    try:
        return calendar_b3.next_session(
            date.fromisoformat(row["reference_date"])
        ).isoformat()
    except Exception:  # noqa: BLE001
        return None


def _note(row: dict) -> str:
    if row.get("exclusion_reason") == "retroactive":
        return "Retroativa — excluída das métricas"
    created = _parse_utc(row.get("created_at"))
    target = _target_session(row)
    if not target:
        return "Sessão alvo não confirmada"
    if not created:
        return "—"
    try:
        day = date.fromisoformat(target)
        open_utc = calendar_b3.session_open_utc(day)
        close_utc = calendar_b3.session_close_utc(day)
    except Exception:  # noqa: BLE001
        return "—"
    if created < open_utc:
        return "Emitida antes da abertura do pregão alvo"
    if created < close_utc:
        return "Emitida durante o pregão alvo"
    if row.get("status") == "pending":
        return "Aguardando fechamento consolidado"
    return "Emitida após o fechamento do pregão alvo"


def _table(rows: list[dict]):
    records = []
    for row in rows:
        records.append(
            {
                "ID": row["id"],
                "Emissão": components.format_datetime_utc(row["created_at"]),
                "Referência": components.format_date(row["reference_date"]),
                "Alvo": components.format_date(_target_session(row)),
                "Previsto": components.format_brl(row["predicted_close"]),
                "Realizado": components.format_brl(row.get("actual_close")),
                "Erro (R$)": components.format_brl(row.get("absolute_error")),
                "Erro (%)": components.format_pct(row.get("percentage_error")),
                "Status": STATUS_LABELS.get(row["status"], row["status"]),
                "Observação": _note(row),
            }
        )
    frame = pd.DataFrame(records)
    return frame.style.map(
        lambda v: f"color: {STATUS_COLORS.get(v, '#F1F5F9')}; font-weight: 600;",
        subset=["Status"],
    )


def render(client) -> None:
    try:
        metrics = client.metrics()
        payload = client.predictions(limit=100)
    except ApiError as exc:
        components.empty_state("API indisponível", str(exc))
        return

    rows = payload.get("items", [])
    evaluated_rows = [
        r
        for r in rows
        if r["status"] == "evaluated" and r.get("actual_close") is not None
    ]

    monitoring = metrics.get("monitoring_status", "insufficient_data")
    monitoring_label = {
        "normal": "Normal",
        "attention": "Atenção",
        "insufficient_data": "Aguardando dados",
    }.get(monitoring, monitoring)
    components.page_header(
        "Monitoramento",
        "Desempenho operacional — somente previsões legítimas e avaliadas",
        components.badge(
            f"Monitoramento: {monitoring_label}",
            {"normal": "ok", "attention": "warn"}.get(monitoring, "off"),
        ),
    )

    components.render_cards(
        [
            components.card(
                "Total de previsões",
                str(metrics.get("total_predictions", 0)),
                "Registros operacionais no banco",
            ),
            components.card(
                "Avaliadas",
                str(metrics.get("evaluated_predictions", 0)),
                "Conciliadas com fechamento real",
            ),
            components.card(
                "Pendentes",
                str(metrics.get("pending_predictions", 0)),
                "Aguardando fechamento do pregão alvo",
            ),
            components.card(
                "Excluídas",
                str(metrics.get("excluded_predictions", 0)),
                "Retroativas, fora das métricas",
            ),
        ]
    )

    window = config.ROLLING_EVAL_WINDOW
    evaluated_count = int(metrics.get("evaluated_predictions", 0))
    progress = min(evaluated_count, window) / window
    if evaluated_count < window:
        progress_text = (
            f"{evaluated_count} de {window} avaliações para monitoramento móvel"
        )
    else:
        progress_text = (
            f"Janela móvel completa ({window} avaliações) · status: {monitoring_label}"
        )
    st.progress(progress, text=progress_text)

    if not evaluated_rows:
        components.empty_state(
            "Sem avaliações operacionais ainda",
            "Os indicadores de desempenho aparecem após a conciliação das previsões "
            "com o fechamento real do pregão alvo. Previsões pendentes e excluídas "
            "não entram nos indicadores. Referência acadêmica do teste independente "
            f"(não operacional): MAE {components.format_brl(config.TEST_MAE_REFERENCE, 4)}.",
        )
    else:
        components.render_cards(
            [
                components.card(
                    "MAE",
                    components.format_brl(metrics.get("mae"), 4),
                    "Erro absoluto médio (previsões avaliadas)",
                ),
                components.card(
                    "RMSE",
                    components.format_brl(metrics.get("rmse"), 4),
                    "Raiz do erro quadrático médio",
                ),
                components.card(
                    "MAPE",
                    components.format_pct(metrics.get("mape")),
                    "Erro percentual absoluto médio",
                ),
                components.card(
                    "Acurácia direcional",
                    components.format_pct(metrics.get("directional_accuracy")),
                    "Acerto de sinal do movimento",
                ),
            ]
        )
        components.render_cards(
            [
                components.card(
                    "MAE do baseline (Naive)",
                    components.format_brl(metrics.get("baseline_mae"), 4),
                    "Referência: último fechamento conhecido",
                ),
                components.card(
                    "Ganho contra Naive",
                    components.format_pct(
                        metrics.get("improvement_vs_naive_pct"), signed=True
                    ),
                    "Positivo indica erro menor que o baseline",
                    tone=(
                        "positive"
                        if (metrics.get("improvement_vs_naive_pct") or 0) > 0
                        else "negative"
                        if (metrics.get("improvement_vs_naive_pct") or 0) < 0
                        else ""
                    ),
                ),
                components.card(
                    "MAE móvel (20 avaliações)",
                    components.format_brl(metrics.get("rolling_mae_20"), 4),
                    f"Requer {window} avaliações válidas",
                ),
                components.card(
                    "Cobertura do intervalo 95%",
                    components.format_pct(metrics.get("interval_coverage_pct")),
                    "Realizado dentro do intervalo previsto",
                ),
            ]
        )
        st.caption(
            "Critério de monitoramento: MAE móvel de 20 avaliações comparado ao MAE de "
            f"referência do teste acadêmico (R$ {config.TEST_MAE_REFERENCE:.4f}) com "
            f"limiar heurístico de {int(config.MAE_DRIFT_THRESHOLD * 100)}% acima. "
            "É uma heurística operacional inicial, não prova estatística de drift."
        )

        evaluated = pd.DataFrame(evaluated_rows).copy()
        evaluated["target_date"] = pd.to_datetime(evaluated["target_date"])
        evaluated = evaluated.sort_values("target_date")

        components.section("Previsto versus realizado")
        st.plotly_chart(
            charts.pred_vs_actual_chart(
                evaluated.rename(
                    columns={"actual_close": "target", "predicted_close": "predicted"}
                )
            ),
            theme=None,
        )

        components.section("Evolução dos erros absolutos")
        st.plotly_chart(charts.abs_error_chart(evaluated), theme=None)

    components.section("Histórico de previsões")
    choice = st.radio(
        "Filtrar por status",
        options=list(STATUS_FILTERS),
        horizontal=True,
        label_visibility="collapsed",
        key="monitoring_status_filter",
    )
    status_value = STATUS_FILTERS[choice]
    filtered = [r for r in rows if status_value is None or r["status"] == status_value]
    if not filtered:
        components.empty_state(
            "Nenhuma previsão para o filtro selecionado",
            "Ajuste o filtro de status para visualizar outros registros.",
        )
    else:
        st.dataframe(_table(filtered), hide_index=True, width="stretch")
    st.caption(
        "Previsões retroativas (emissão após o fechamento do pregão alvo) são "
        "excluídas das métricas e gráficos operacionais de desempenho."
    )
    if payload.get("total", 0) > len(rows):
        st.caption(
            f"Exibindo as {len(rows)} previsões mais recentes de "
            f"{payload['total']} registradas."
        )
