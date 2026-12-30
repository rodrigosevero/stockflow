"""Página 1 — Visão geral."""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from dashboard import charts, components
from dashboard.client import ApiError
from src import calendar_b3

PERIODS = {"30D": 30, "90D": 90, "6M": 182, "1A": 365, "5A": 1825}


def _confirmed_target_date(prediction: dict | None) -> str | None:
    """Sessão alvo apenas quando confirmada (registrada ou calendário B3)."""
    if not prediction:
        return None
    if prediction.get("target_date"):
        return prediction["target_date"]
    try:
        reference = date.fromisoformat(prediction["reference_date"])
        return calendar_b3.next_session(reference).isoformat()
    except Exception:  # noqa: BLE001
        return None


def _session_phase(target_date: str | None) -> str:
    """'closed' se o pregão alvo já encerrou; 'open' se ainda está por vir."""
    if not target_date:
        return "unknown"
    try:
        close_utc = calendar_b3.session_close_utc(date.fromisoformat(target_date))
    except Exception:  # noqa: BLE001
        return "unknown"
    now_utc = calendar_b3.now_local().astimezone(close_utc.tzinfo)
    return "closed" if now_utc >= close_utc else "open"


def _variation_display(change: float) -> tuple[str, str]:
    if change > 0:
        return f"▲ {components.format_pct(change, signed=True)}", "positive"
    if change < 0:
        return f"▼ {components.format_pct(change, signed=True)}", "negative"
    return "▬ 0,00%", "neutral"


def render(client) -> None:
    try:
        info = client.model_info()
        metrics = client.metrics()
        history = client.market_history()
        latest = client.latest_prediction()
    except ApiError as exc:
        components.empty_state("API indisponível", str(exc))
        return

    items = history.get("items", [])
    if not items:
        components.empty_state(
            "Sem histórico disponível",
            "Nenhum fechamento local encontrado no momento.",
        )
        return

    history_df = pd.DataFrame(items)
    history_df["date"] = pd.to_datetime(history_df["date"])
    last_date = items[-1]["date"]
    last_close = items[-1]["close"]

    data_status = metrics.get("data_status", "empty")
    status_label = {
        "ok": "Dados atualizados",
        "stale": "Dados desatualizados",
        "empty": "Sem dados de mercado",
    }.get(data_status, data_status)
    status_tone = {"ok": "ok", "stale": "warn"}.get(data_status, "off")

    target_date = _confirmed_target_date(latest)
    phase = _session_phase(target_date)
    awaiting = (
        latest is not None
        and latest.get("status") == "pending"
        and phase == "closed"
    )
    header_badge = components.badge(status_label, status_tone)
    if awaiting:
        header_badge += " " + components.badge("Aguardando consolidação", "warn")

    components.page_header(
        "Visão geral",
        "Previsão de fechamento para o próximo pregão",
        header_badge,
    )
    components.asset_header("PETR4", "Petrobras PN", "B3 • BRL")

    if latest is None:
        cards = [
            components.card(
                "Último fechamento observado",
                components.format_brl(last_close),
                f"Pregão de {components.format_date(last_date)}",
            ),
            components.card(
                "Fechamento previsto", "—", "Nenhuma previsão registrada", big=True
            ),
            components.card("Variação prevista", "—", "Nenhuma previsão registrada"),
            components.card("Intervalo de previsão de 95%", "—", "—"),
        ]
    else:
        change = latest["predicted_change_pct"]
        variation_text, variation_tone = _variation_display(change)

        if latest.get("status") == "evaluated" and latest.get("actual_close"):
            pred_hint = (
                f"Sessão {components.format_date(target_date)} conciliada · "
                f"realizado {components.format_brl(latest['actual_close'])}"
            )
        elif awaiting:
            pred_hint = (
                f"Aguardando fechamento consolidado da sessão de "
                f"{components.format_date(target_date)}"
            )
        elif target_date:
            pred_hint = f"Próximo pregão: {components.format_date(target_date)} (calendário B3)"
        else:
            pred_hint = "Sessão alvo não confirmada"

        cards = [
            components.card(
                "Último fechamento observado",
                components.format_brl(last_close),
                f"Pregão de {components.format_date(last_date)}",
            ),
            components.card(
                "Fechamento previsto",
                components.format_brl(latest["predicted_close"]),
                pred_hint,
                tone="accent",
                big=True,
            ),
            components.card(
                "Variação prevista",
                variation_text,
                f"Referência: {components.format_date(latest['reference_date'])}",
                tone=variation_tone,
            ),
            components.card(
                "Intervalo de previsão de 95%",
                f"{components.format_brl(latest['lower_bound'])} – "
                f"{components.format_brl(latest['upper_bound'])}",
                "Faixa estimada pelo modelo ARIMA",
            ),
        ]
    components.render_cards(cards)

    components.section("Série histórica de fechamento")
    period = st.segmented_control(
        "Período",
        options=list(PERIODS),
        default="90D",
        label_visibility="collapsed",
        key="overview_period",
    ) or "90D"
    cutoff = date.fromisoformat(last_date) - timedelta(days=PERIODS[period])
    filtered = history_df[history_df["date"].dt.date >= cutoff]

    forecast = None
    if latest is not None and target_date:
        forecast = {
            "target_date": target_date,
            "reference_date": latest["reference_date"],
            "reference_close": latest["reference_close"],
            "predicted_close": latest["predicted_close"],
            "lower_bound": latest["lower_bound"],
            "upper_bound": latest["upper_bound"],
        }

    st.plotly_chart(charts.price_history_chart(filtered, forecast), theme=None)
    st.caption(
        "Fechamentos históricos consolidados (não é cotação em tempo real). "
        "O marcador destacado na última observação indica o fechamento mais recente; "
        "o losango indica a previsão de 1 passo e a barra vertical, o intervalo de 95%."
    )

    components.section("Modelo ativo")
    order = info.get("order") or []
    order_text = f"ARIMA({','.join(str(v) for v in order)})" if order else "ARIMA"
    model_label = (
        order_text
        if info.get("model_name") == "ARIMA"
        else f"{info.get('model_name')} {order_text}"
    )
    components.render_cards(
        [
            components.card(
                "Modelo",
                model_label,
                f"Versão {info.get('version')} · horizonte {info.get('horizon')} pregão",
            ),
            components.card(
                "Treinamento",
                f"{components.format_date(info.get('training_start'))} – "
                f"{components.format_date(info.get('training_end'))}",
                f"{components.format_number(info.get('training_samples'), 0)} observações",
            ),
            components.card(
                "Referência dos dados",
                components.format_date(
                    latest["reference_date"] if latest else last_date
                ),
                f"Última observação: {components.format_date(last_date)}",
            ),
            components.card(
                "Última atualização",
                components.format_datetime_utc(metrics.get("last_successful_update")),
                "Horário de Brasília",
            ),
        ]
    )
