"""Página 3 — Experimentos (resultados acadêmicos históricos)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard import charts, components

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"

LABELS = charts.LABELS


def _load(name: str) -> pd.DataFrame | None:
    path = REPORTS / name
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception:  # noqa: BLE001
        return None


def render(client=None) -> None:
    components.page_header(
        "Experimentos",
        "Resultados acadêmicos históricos — validação e teste independente",
        components.badge("Acadêmico / congelado", "off"),
    )
    st.caption(
        "Resultados dos experimentos congelados. Separe-os dos indicadores "
        "operacionais exibidos na página de Monitoramento."
    )

    validation = _load("validation_metrics.csv")
    test_metrics = _load("test_metrics.csv")
    test_preds = _load("test_predictions.csv")
    missing = [
        name
        for name, frame in (
            ("validation_metrics.csv", validation),
            ("test_metrics.csv", test_metrics),
            ("test_predictions.csv", test_preds),
        )
        if frame is None
    ]
    if missing:
        st.warning("Artefatos ausentes: " + ", ".join(missing) + ".")
        if not any(
            frame is not None for frame in (validation, test_metrics, test_preds)
        ):
            return

    if validation is not None:
        components.section("Validação — comparação dos cinco candidatos")
        ranked = validation.sort_values(["MAE", "RMSE"]).reset_index(drop=True)
        winner = ranked.iloc[0]
        winner_label = LABELS.get(winner["modelo"], winner["modelo"])

        components.render_cards(
            [
                components.card("Vencedor da validação", winner_label, "Menor MAE"),
                components.card(
                    "MAE",
                    components.format_brl(winner["MAE"], 4),
                    f"RMSE {components.format_brl(winner['RMSE'], 4)}",
                ),
                components.card(
                    "MAPE",
                    components.format_pct(winner["MAPE"]),
                    f"Direcional {components.format_pct(winner['direcional'])}",
                ),
                components.card(
                    "Ganho sobre o Naive",
                    components.format_pct(winner.get("ganho_mae_pct"), signed=True),
                    "Vantagem marginal — sem prova estatística",
                ),
            ]
        )

        view = ranked.copy()
        view["modelo"] = view["modelo"].map(lambda m: LABELS.get(m, m))
        view = view.rename(
            columns={
                "modelo": "Modelo",
                "MAE": "MAE (R$)",
                "RMSE": "RMSE (R$)",
                "MAPE": "MAPE (%)",
                "direcional": "Direcional (%)",
                "ganho_mae_pct": "Ganho vs Naive (%)",
                "empates": "Empates",
            }
        )
        def _fmt(value, digits: int) -> str:
            if pd.isna(value):
                return "N/A"
            return f"{float(value):,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")

        display = view.copy()
        display["MAE (R$)"] = display["MAE (R$)"].map(lambda v: _fmt(v, 4))
        display["RMSE (R$)"] = display["RMSE (R$)"].map(lambda v: _fmt(v, 4))
        display["MAPE (%)"] = display["MAPE (%)"].map(lambda v: _fmt(v, 2))
        display["Direcional (%)"] = display["Direcional (%)"].map(
            lambda v: _fmt(v, 2)
        )
        display["Ganho vs Naive (%)"] = display["Ganho vs Naive (%)"].map(
            lambda v: _fmt(v, 2)
        )
        display["Empates"] = display["Empates"].map(lambda v: _fmt(v, 0))
        st.dataframe(display, hide_index=True, width="stretch")
        st.caption(
            "Empates: previsões com movimento previsto igual a zero entre as "
            "observações elegíveis à acurácia direcional (movimento real ≠ 0); "
            "contam como erro nessa métrica. O Naive prevê movimento zero em "
            "todas as observações."
        )
        st.plotly_chart(charts.model_comparison_chart(ranked), theme=None)
        st.plotly_chart(charts.mae_gain_chart(validation), theme=None)

    if test_metrics is not None:
        components.section("Teste independente — 185 observações")
        arima = test_metrics[test_metrics["modelo"] == "arima111"]
        naive = test_metrics[test_metrics["modelo"] == "naive"]
        if not arima.empty:
            row = arima.iloc[0]
            components.render_cards(
                [
                    components.card(
                        "ARIMA(1,1,1) — MAE",
                        components.format_brl(row["MAE"], 4),
                        "Erro absoluto médio no teste",
                    ),
                    components.card(
                        "RMSE",
                        components.format_brl(row["RMSE"], 4),
                        "Raiz do erro quadrático médio",
                    ),
                    components.card(
                        "MAPE",
                        components.format_pct(row["MAPE"]),
                        f"Direcional {components.format_pct(row['direcional'])}",
                    ),
                    components.card(
                        "Ganho vs Naive",
                        components.format_pct(row.get("ganho_mae_pct"), signed=True),
                        "Vantagem marginal no teste",
                    ),
                ]
            )
        if not naive.empty:
            st.caption(
                f"Naive no teste — MAE {components.format_brl(naive.iloc[0]['MAE'], 4)} · "
                f"RMSE {components.format_brl(naive.iloc[0]['RMSE'], 4)}. "
                "Previsão de um passo (walk-forward) sem reajuste de parâmetros."
            )

        if test_preds is not None and "arima111" in test_preds.columns:
            frame = test_preds.copy()
            frame["target_date"] = pd.to_datetime(frame["target_date"])
            st.plotly_chart(charts.test_predictions_chart(frame), theme=None)
        else:
            st.info("Previsões do teste indisponíveis para o gráfico.")

    importance_path = REPORTS / "feature_importance.csv"
    if importance_path.exists():
        importance = pd.read_csv(importance_path)
        if {"feature", "importance"}.issubset(importance.columns):
            components.section("Importância das features")
            st.plotly_chart(charts.feature_importance_chart(importance), theme=None)

    with st.expander("Como ler estas métricas"):
        st.markdown(
            "- **MAE**: erro absoluto médio, em reais — quanto o preço previsto "
            "se afasta do realizado, em média.\n"
            "- **RMSE**: raiz do erro quadrático médio; penaliza mais erros grandes.\n"
            "- **MAPE**: erro percentual absoluto médio, em % do preço.\n"
            "- **Baseline (Naive)**: previsão igual ao último fechamento conhecido; "
            "serve de piso de comparação.\n"
            "- **Walk-forward**: previsão de um passo usando apenas fechamentos "
            "conhecidos até a data corrente, sem reajustar parâmetros.\n"
            "- **Separação temporal**: treino, validação e teste são contíguos no "
            "tempo, sem embaralhamento, com descarte de fronteira para evitar vazamento."
        )
    st.caption(
        "A vantagem do ARIMA(1,1,1) sobre o Naive é marginal (≈0,68% de MAE na "
        "validação e ≈0,11% no teste). Não há alegação de superioridade estatística "
        "comprovada nem de rentabilidade financeira. Projeto acadêmico/educacional."
    )
