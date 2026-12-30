"""Componentes visuais e formatação pt-BR do dashboard."""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import streamlit as st

COLORS = {
    "bg": "#0B1120",
    "card": "#141C2F",
    "accent": "#38BDF8",
    "positive": "#10B981",
    "negative": "#F43F5E",
    "warning": "#F59E0B",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
}

TZ = ZoneInfo("America/Sao_Paulo")

LOGO_SVG = (
    '<svg class="sf-logo" width="30" height="30" viewBox="0 0 32 32" '
    'fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<rect width="32" height="32" rx="8" fill="#0F2038" stroke="#1E3A5F"/>'
    '<path d="M7 22L12.2 16.4L16.6 18.9L24 10.2" stroke="#38BDF8" '
    'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M19.6 10H24V14.4" stroke="#38BDF8" stroke-width="2.4" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="24" cy="10.2" r="1.9" fill="#38BDF8"/>'
    "</svg>"
)

CSS = """
<style>
.stApp { background-color: #0B1120; }
[data-testid="stMainBlockContainer"] {
    padding-top: 1.3rem;
    padding-bottom: 2rem;
}
.sf-brand { display: flex; align-items: center; gap: 10px; }
.sf-brand-text {
    font-size: 1.32rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    line-height: 1;
}
.sf-brand-stock { color: #F1F5F9; }
.sf-brand-flow { color: #38BDF8; }
.sf-brand-sub {
    color: #94A3B8;
    font-size: 0.72rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-top: 2px;
}
.sf-card {
    background: #141C2F;
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 16px 18px;
    margin-bottom: 12px;
}
.sf-card-big { padding: 20px 22px; border-color: #1E3A5F; }
.sf-label {
    color: #94A3B8;
    font-size: 0.74rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    margin-bottom: 6px;
}
.sf-value {
    color: #F1F5F9;
    font-size: 1.35rem;
    font-weight: 600;
    line-height: 1.25;
    overflow-wrap: anywhere;
}
.sf-card-big .sf-value { font-size: 2rem; letter-spacing: -0.01em; }
.sf-value.positive { color: #10B981; }
.sf-value.negative { color: #F43F5E; }
.sf-value.warning { color: #F59E0B; }
.sf-value.accent { color: #38BDF8; }
.sf-value.neutral { color: #94A3B8; }
.sf-hint {
    color: #94A3B8;
    font-size: 0.78rem;
    margin-top: 6px;
    line-height: 1.35;
}
.sf-badge {
    display: inline-block;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.74rem;
    font-weight: 600;
    border: 1px solid transparent;
    vertical-align: middle;
}
.sf-badge-ok { color: #10B981; border-color: #10B98155; background: #10B98114; }
.sf-badge-warn { color: #F59E0B; border-color: #F59E0B55; background: #F59E0B14; }
.sf-badge-off { color: #94A3B8; border-color: #94A3B855; background: #94A3B814; }
.sf-asset {
    display: flex;
    align-items: baseline;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 10px;
}
.sf-asset-ticker {
    color: #F1F5F9;
    font-size: 1.7rem;
    font-weight: 700;
    letter-spacing: -0.01em;
}
.sf-asset-name { color: #CBD5E1; font-size: 0.98rem; }
.sf-asset-meta { color: #94A3B8; font-size: 0.82rem; letter-spacing: 0.04em; }
.sf-section {
    color: #F1F5F9;
    font-size: 1.02rem;
    font-weight: 600;
    margin: 18px 0 8px 0;
}
.sf-steps { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 6px 0 4px 0; }
.sf-step {
    background: #141C2F;
    border: 1px solid #1E3A5F;
    color: #E2E8F0;
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 0.82rem;
    font-weight: 600;
    white-space: nowrap;
}
.sf-step-arrow { color: #38BDF8; font-size: 0.85rem; }
.sf-footer {
    color: #94A3B8;
    font-size: 0.76rem;
    border-top: 1px solid #1E293B;
    padding-top: 12px;
    margin-top: 28px;
    line-height: 1.5;
}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def format_brl(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    text = f"{value:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {text}"


def format_pct(value: float | None, digits: int = 2, signed: bool = False) -> str:
    if value is None:
        return "—"
    fmt = f"{value:+.{digits}f}%" if signed else f"{value:.{digits}f}%"
    return fmt.replace(".", ",")


def format_number(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value:,.{digits}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def format_date(value: str | None) -> str:
    if not value:
        return "—"
    try:
        return datetime.fromisoformat(str(value)[:10]).strftime("%d/%m/%Y")
    except ValueError:
        return str(value)


def format_datetime_utc(value: str | None) -> str:
    if not value:
        return "—"
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(TZ).strftime("%d/%m/%Y %H:%M")
    except ValueError:
        return str(value)


def badge(text: str, tone: str = "off") -> str:
    css = {"ok": "sf-badge-ok", "warn": "sf-badge-warn", "off": "sf-badge-off"}.get(
        tone, "sf-badge-off"
    )
    return f'<span class="sf-badge {css}">{text}</span>'


def card(
    label: str, value: str, hint: str = "", tone: str = "", big: bool = False
) -> str:
    tone_css = f" {tone}" if tone else ""
    card_css = " sf-card-big" if big else ""
    hint_html = f'<div class="sf-hint">{hint}</div>' if hint else ""
    return (
        f'<div class="sf-card{card_css}">'
        f'<div class="sf-label">{label}</div>'
        f'<div class="sf-value{tone_css}">{value}</div>'
        f"{hint_html}</div>"
    )


def render_cards(cards: list[str], columns: int = 4) -> None:
    cols = st.columns(columns)
    for idx, html in enumerate(cards):
        with cols[idx % columns]:
            st.markdown(html, unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="sf-section">{title}</div>', unsafe_allow_html=True)


def brand_html(compact: bool = False) -> str:
    sub = "" if compact else '<div class="sf-brand-sub">Inteligência Preditiva &amp; MLOps</div>'
    return (
        '<div class="sf-brand">'
        f"{LOGO_SVG}"
        f'<div><div class="sf-brand-text">'
        '<span class="sf-brand-stock">Stock</span>'
        '<span class="sf-brand-flow">Flow</span></div>'
        f"{sub}</div></div>"
    )


def asset_header(ticker: str, name: str, market: str, badge_html: str = "") -> None:
    st.markdown(
        '<div class="sf-asset">'
        f'<span class="sf-asset-ticker">{ticker}</span>'
        f'<span class="sf-asset-name">{name}</span>'
        f'<span class="sf-asset-meta">{market}</span>'
        f"{badge_html}</div>",
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, badge_html: str = "") -> None:
    badge_part = f" {badge_html}" if badge_html else ""
    st.markdown(
        f"### {title}"
        f'<div style="color:#94A3B8;font-size:0.88rem;margin:-6px 0 10px 0;">'
        f"{subtitle}{badge_part}</div>",
        unsafe_allow_html=True,
    )


def empty_state(title: str, message: str) -> None:
    st.markdown(
        '<div class="sf-card">'
        f'<div class="sf-value" style="font-size:1.02rem;">{title}</div>'
        f'<div class="sf-hint" style="margin-top:8px;">{message}</div>'
        "</div>",
        unsafe_allow_html=True,
    )


def steps_html(steps: list[str]) -> str:
    items = []
    for idx, step in enumerate(steps):
        items.append(f'<span class="sf-step">{step}</span>')
        if idx < len(steps) - 1:
            items.append('<span class="sf-step-arrow">→</span>')
    return f'<div class="sf-steps">{"".join(items)}</div>'


def footer() -> None:
    st.markdown(
        '<div class="sf-footer">StockFlow | Machine Learning Engineering — FIAP<br>'
        "Projeto acadêmico para fins educacionais. "
        "Não constitui recomendação de investimento.</div>",
        unsafe_allow_html=True,
    )
