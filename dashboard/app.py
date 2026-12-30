"""StockFlow — dashboard profissional (Streamlit)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from dashboard import components  # noqa: E402
from dashboard.client import ApiError, StockFlowClient  # noqa: E402
from dashboard.views import experiments, mlops, monitoring, overview  # noqa: E402

NAV_ITEMS = [
    ("Visão geral", ":material/dashboard:"),
    ("Monitoramento", ":material/monitoring:"),
    ("Experimentos", ":material/science:"),
    ("MLOps", ":material/settings_suggest:"),
]

PAGES = {
    "Visão geral": overview.render,
    "Monitoramento": monitoring.render,
    "Experimentos": experiments.render,
    "MLOps": mlops.render,
}

st.set_page_config(
    page_title="StockFlow",
    layout="wide",
    initial_sidebar_state="expanded",
)
components.inject_css()

if "stockflow_client" not in st.session_state:
    st.session_state.stockflow_client = StockFlowClient()
client = st.session_state.stockflow_client
if "page" not in st.session_state:
    st.session_state.page = "Visão geral"

try:
    system_version = client.root().get("version", "1.0.0")
except ApiError:
    system_version = "1.0.0"

with st.sidebar:
    st.markdown(components.brand_html(), unsafe_allow_html=True)
    st.write("")
    for name, icon in NAV_ITEMS:
        active = st.session_state.page == name
        if st.button(
            name,
            key=f"nav::{name}",
            icon=icon,
            width="stretch",
            type="primary" if active else "secondary",
        ):
            st.session_state.page = name
            st.rerun()
    st.divider()
    if st.button(
        "Atualizar painel",
        key="refresh_dashboard",
        icon=":material/refresh:",
        width="stretch",
    ):
        client.clear_cache()
        st.rerun()
    online = client.health()
    st.markdown(
        components.badge("API online" if online else "API offline", "ok" if online else "warn"),
        unsafe_allow_html=True,
    )
    st.caption(f"StockFlow · v{system_version}")

PAGES[st.session_state.page](client)
components.footer()
