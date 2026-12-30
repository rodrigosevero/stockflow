"""Gráficos Plotly do dashboard StockFlow."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from dashboard.components import COLORS

LABELS = {
    "naive": "Naive",
    "arima110": "ARIMA(1,1,0)",
    "arima011": "ARIMA(0,1,1)",
    "arima111": "ARIMA(1,1,1)",
    "xgboost": "XGBoost",
}

GRID = "#1B2840"


def _layout(fig: go.Figure, title: str = "", **extra) -> go.Figure:
    has_title = bool(title)
    fig.update_layout(
        title=(
            dict(
                text=title,
                font=dict(size=15, color=COLORS["text"]),
                x=0.01,
                xanchor="left",
                y=0.98,
                yanchor="top",
            )
            if has_title
            else None
        ),
        paper_bgcolor=COLORS["card"],
        plot_bgcolor=COLORS["card"],
        font=dict(color=COLORS["text"], size=12),
        margin=dict(l=64, r=20, t=58 if has_title else 16, b=92),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#0F172A", bordercolor="#1E3A5F", font=dict(color=COLORS["text"])
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
        ),
        xaxis=dict(gridcolor=GRID, linecolor="#334155", automargin=True),
        yaxis=dict(gridcolor=GRID, linecolor="#334155", automargin=True),
        **extra,
    )
    return fig


def _date_axis(date_format: str = "%d/%m") -> dict:
    return dict(
        tickformat=date_format,
        gridcolor=GRID,
        linecolor="#334155",
        automargin=True,
    )


def _brl_axis() -> dict:
    return dict(
        tickprefix="R$ ",
        tickformat=",.2f",
        gridcolor=GRID,
        linecolor="#334155",
        automargin=True,
    )


def price_history_chart(
    history: pd.DataFrame, forecast: dict | None = None
) -> go.Figure:
    """Série histórica de fechamento com destaque do último ponto e previsão."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history["date"],
            y=history["close"],
            mode="lines",
            name="Fechamento observado",
            line=dict(color=COLORS["accent"], width=2),
            hovertemplate="%{x|%d/%m/%Y}<br>Fechamento: R$ %{y:,.2f}<extra></extra>",
        )
    )

    if not history.empty:
        last = history.iloc[-1]
        fig.add_trace(
            go.Scatter(
                x=[last["date"]],
                y=[last["close"]],
                mode="markers",
                name="Último fechamento",
                marker=dict(
                    color=COLORS["accent"],
                    size=9,
                    line=dict(color="#0B1120", width=2),
                ),
                hovertemplate=(
                    "%{x|%d/%m/%Y}<br>Último fechamento: R$ %{y:,.2f}<extra></extra>"
                ),
            )
        )

    if forecast and forecast.get("target_date"):
        ref_x = pd.Timestamp(forecast["reference_date"])
        ref_y = forecast["reference_close"]
        target_x = pd.Timestamp(forecast["target_date"])
        pred_y = forecast["predicted_close"]
        lower, upper = forecast["lower_bound"], forecast["upper_bound"]

        fig.add_trace(
            go.Scatter(
                x=[ref_x, target_x],
                y=[ref_y, pred_y],
                mode="lines",
                name="Conexão à previsão",
                line=dict(color=COLORS["warning"], width=1.5, dash="dash"),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[target_x],
                y=[pred_y],
                mode="markers",
                name="Fechamento previsto",
                marker=dict(
                    color=COLORS["warning"],
                    size=12,
                    symbol="diamond",
                    line=dict(color="#0B1120", width=1.5),
                ),
                error_y=dict(
                    type="data",
                    array=[(upper - lower) / 2],
                    symmetric=False,
                    arrayminus=[(upper - lower) / 2],
                    color=COLORS["warning"],
                    thickness=1.2,
                    width=7,
                ),
                hovertemplate=(
                    "%{x|%d/%m/%Y}<br>Previsto: R$ %{y:,.2f}"
                    f"<br>IC 95%: R$ {lower:,.2f} a R$ {upper:,.2f}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        xaxis=_date_axis("%d/%m"),
        yaxis=_brl_axis(),
    )
    return _layout(fig)


def pred_vs_actual_chart(evaluated: pd.DataFrame) -> go.Figure:
    """Previsto versus realizado nas previsões operacionais avaliadas."""
    fig = go.Figure()
    lo = min(evaluated["target"].min(), evaluated["predicted"].min())
    hi = max(evaluated["target"].max(), evaluated["predicted"].max())
    fig.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[lo, hi],
            mode="lines",
            name="Linha de identidade",
            line=dict(color=COLORS["muted"], dash="dot", width=1),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=evaluated["target"],
            y=evaluated["predicted"],
            mode="markers",
            name="Previsões avaliadas",
            marker=dict(color=COLORS["accent"], size=8),
            hovertemplate=(
                "Realizado: R$ %{x:,.2f}<br>Previsto: R$ %{y:,.2f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(xaxis=_brl_axis(), yaxis=_brl_axis(), hovermode="closest")
    return _layout(fig, "Previsto versus realizado (R$)")


def abs_error_chart(evaluated: pd.DataFrame) -> go.Figure:
    """Evolução do erro absoluto por pregão alvo."""
    fig = go.Figure(
        go.Bar(
            x=evaluated["target_date"],
            y=evaluated["absolute_error"],
            marker_color=COLORS["accent"],
            name="Erro absoluto",
            hovertemplate="%{x|%d/%m/%Y}<br>Erro absoluto: R$ %{y:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(xaxis=_date_axis(), yaxis=_brl_axis(), hovermode="closest")
    return _layout(fig, "Evolução do erro absoluto (R$)")


def model_comparison_chart(metrics: pd.DataFrame) -> go.Figure:
    """MAE e RMSE dos candidatos na validação (dados acadêmicos)."""
    labels = [LABELS.get(m, m) for m in metrics["modelo"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=metrics["MAE"],
            name="MAE (R$)",
            marker_color=COLORS["accent"],
            hovertemplate="%{x}<br>MAE: R$ %{y:,.4f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=metrics["RMSE"],
            name="RMSE (R$)",
            marker_color=COLORS["warning"],
            hovertemplate="%{x}<br>RMSE: R$ %{y:,.4f}<extra></extra>",
        )
    )
    fig.update_layout(barmode="group", hovermode="closest", yaxis=_brl_axis())
    return _layout(fig, "Validação — MAE e RMSE por modelo")


def mae_gain_chart(metrics: pd.DataFrame) -> go.Figure:
    """Ganho percentual de MAE em relação ao baseline Naive (validação)."""
    ordered = metrics.sort_values("ganho_mae_pct").reset_index(drop=True)
    labels = [LABELS.get(m, m) for m in ordered["modelo"]]
    values = ordered["ganho_mae_pct"].astype(float).tolist()
    colors = []
    for model, value in zip(ordered["modelo"], values):
        if model == "naive":
            colors.append(COLORS["muted"])
        elif value > 0:
            colors.append(COLORS["positive"])
        elif value < 0:
            colors.append(COLORS["negative"])
        else:
            colors.append(COLORS["muted"])

    text = [f"{v:+.2f}%".replace(".", ",") for v in values]
    limit = max(abs(v) for v in values) * 1.35 if values else 1.0

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=text,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Ganho de MAE: %{x:+.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis=dict(
            range=[-limit, limit],
            zeroline=True,
            zerolinecolor="#475569",
            zerolinewidth=1,
            ticksuffix="%",
            gridcolor=GRID,
            automargin=True,
        ),
        yaxis=dict(gridcolor=GRID, automargin=True),
        hovermode="closest",
    )
    return _layout(fig, "Ganho de MAE em relação ao baseline (validação)")


def test_predictions_chart(test_preds: pd.DataFrame) -> go.Figure:
    """Teste independente: real versus ARIMA e Naive (185 observações)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=test_preds["target_date"],
            y=test_preds["target"],
            mode="lines",
            name="Real",
            line=dict(color=COLORS["text"], width=2),
            hovertemplate="%{x|%d/%m/%Y}<br>Real: R$ %{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_preds["target_date"],
            y=test_preds["arima111"],
            mode="lines",
            name="ARIMA(1,1,1)",
            line=dict(color=COLORS["accent"], width=1.4),
            hovertemplate="%{x|%d/%m/%Y}<br>ARIMA: R$ %{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_preds["target_date"],
            y=test_preds["naive"],
            mode="lines",
            name="Naive",
            line=dict(color=COLORS["muted"], width=1.1, dash="dot"),
            hovertemplate="%{x|%d/%m/%Y}<br>Naive: R$ %{y:,.2f}<extra></extra>",
        )
    )
    fig.update_layout(xaxis=_date_axis(), yaxis=_brl_axis())
    return _layout(fig, "Teste independente — preço real vs previsto")


def feature_importance_chart(importance: pd.DataFrame) -> go.Figure:
    """Importância das features do XGBoost (se artefato disponível)."""
    ordered = importance.sort_values("importance")
    fig = go.Figure(
        go.Bar(
            x=ordered["importance"],
            y=ordered["feature"],
            orientation="h",
            marker_color=COLORS["accent"],
            hovertemplate="%{y}: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis=dict(gridcolor=GRID, automargin=True),
        yaxis=dict(gridcolor=GRID, automargin=True),
        hovermode="closest",
    )
    return _layout(fig, "Importância das features — XGBoost (validação)")
