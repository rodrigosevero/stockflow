"""Página 4 — MLOps e operação."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import components
from dashboard.client import ApiError

STATUS_LABELS = {
    "success": "Sucesso",
    "failed": "Falha",
    "running": "Em execução",
}

STATUS_COLORS = {
    "Sucesso": "#10B981",
    "Falha": "#F43F5E",
    "Em execução": "#F59E0B",
}

LIFECYCLE = [
    "Coleta",
    "Preparação",
    "Treinamento",
    "Validação",
    "Versionamento",
    "Inferência",
    "Monitoramento",
]

LIFECYCLE_DETAILS = """
**Coleta** — histórico diário da PETR4 via yfinance em `src/collect.py`.
**Preparação** — atributos temporais e divisão cronológica 70/15/15 sem
embaralhamento (`src/features.py`, `src/split.py`).
**Treinamento** — comparação de Naive, ARIMA e XGBoost na validação
(`src/train.py`, `src/evaluate.py`).
**Validação** — seleção por MAE com desempate por RMSE.
**Versionamento** — congelamento do ARIMA(1,1,1), teste independente,
serialização com hash SHA256 e registro no MLflow (`src/finalize.py`).
**Inferência** — FastAPI carrega o artefato e persiste previsões em SQLite
(`api/`).
**Monitoramento** — atualização diária, conciliação e métricas operacionais
(`src/daily_update.py`, `GET /api/v1/metrics`).
"""


def _updates_table(runs: list[dict]):
    frame = pd.DataFrame(
        [
            {
                "ID": run["id"],
                "Início": components.format_datetime_utc(run["started_at"]),
                "Duração (s)": (
                    components.format_number(run.get("duration_seconds"), 1)
                    if run.get("duration_seconds") is not None
                    else "—"
                ),
                "Status": STATUS_LABELS.get(run["status"], run["status"]),
                "Novos fechamentos": run.get("new_closes", 0),
                "Conciliadas": run.get("reconciled", 0),
                "Excluídas": run.get("excluded", 0),
                "Previsão": (
                    str(run["prediction_id"])
                    if run.get("prediction_id") is not None
                    else "—"
                ),
                "Resumo": run.get("message") or "—",
            }
            for run in runs
        ]
    )
    return frame.style.map(
        lambda v: f"color: {STATUS_COLORS.get(v, '#F1F5F9')}; font-weight: 600;",
        subset=["Status"],
    )


def render(client) -> None:
    healthy = client.health()
    components.page_header(
        "MLOps",
        "Saúde do serviço, estado do modelo e histórico de execuções",
        components.badge(
            "API conectada" if healthy else "API indisponível",
            "ok" if healthy else "warn",
        ),
    )

    try:
        info = client.model_info()
        metrics = client.metrics()
        updates = client.updates(limit=10)
    except ApiError as exc:
        components.empty_state(
            "Sem dados do serviço",
            f"{exc} Verifique se a API está em execução.",
        )
        return

    order = info.get("order") or []
    order_text = f"ARIMA({','.join(str(v) for v in order)})" if order else "ARIMA"
    model_label = (
        order_text
        if info.get("model_name") == "ARIMA"
        else f"{info.get('model_name')} {order_text}"
    )
    data_status = metrics.get("data_status", "empty")

    components.render_cards(
        [
            components.card(
                "Saúde da API",
                "Disponível" if healthy else "Indisponível",
                "GET /health",
                tone="positive" if healthy else "negative",
            ),
            components.card(
                "Banco operacional",
                "Disponível" if healthy else "Indisponível",
                "Verificado via API",
            ),
            components.card(
                "Modelo",
                model_label,
                f"Versão {info.get('version')} · horizonte {info.get('horizon')}",
            ),
            components.card(
                "Observações de treinamento",
                components.format_number(info.get("training_samples"), 0),
                f"{components.format_date(info.get('training_start'))} – "
                f"{components.format_date(info.get('training_end'))}",
            ),
        ]
    )

    components.render_cards(
        [
            components.card(
                "Última sessão incorporada",
                components.format_date(metrics.get("latest_market_date")),
                "Fechamento operacional mais recente",
            ),
            components.card(
                "Última atualização bem-sucedida",
                components.format_datetime_utc(metrics.get("last_successful_update")),
                "Horário de Brasília",
            ),
            components.card(
                "Estado dos dados",
                {
                    "ok": "Atualizado",
                    "stale": "Desatualizado",
                    "empty": "Sem dados",
                }.get(data_status, data_status),
                "ok = última sessão encerrada incorporada",
                tone="positive" if data_status == "ok" else "warning",
            ),
            components.card(
                "Referência do modelo",
                components.format_date(info.get("last_observation_date")),
                "Última observação usada no treinamento",
            ),
        ]
    )

    components.section("Ciclo de vida do modelo")
    st.markdown(components.steps_html(LIFECYCLE), unsafe_allow_html=True)

    components.section("Histórico de execuções")
    runs = updates.get("items", [])
    if not runs:
        components.empty_state(
            "Nenhuma execução registrada",
            "O comando diário de atualização registra cada execução.",
        )
    else:
        st.dataframe(_updates_table(runs), hide_index=True, width="stretch")
        st.caption(
            "Registros reais, incluindo falhas. O resumo apresenta contagens da "
            "execução e a última mensagem registrada."
        )

    components.section("Documentação e rastreamento")
    st.markdown(
        f"- **Swagger / OpenAPI:** [{client.docs_url}]({client.docs_url})  \n"
        "- **MLflow:** experimento local `stockflow-petr4` (armazenamento local). "
        "Não é exposto publicamente e o dashboard não depende de um servidor "
        "MLflow ativo."
    )

    with st.expander("Informações técnicas"):
        st.markdown(LIFECYCLE_DETAILS)
        st.markdown(
            "**Comando operacional:** `python -m src.daily_update` "
            "(adequado a agendamento externo como cron ou EasyPanel).  \n"
            "**Persistência operacional:** SQLite local, acessado somente pela API; "
            "o dashboard não consulta o banco diretamente.  \n"
            "**Artefatos do modelo:** modelo serializado local com validação de "
            "integridade por SHA256."
        )
