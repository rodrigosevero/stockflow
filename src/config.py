"""Configuração central do StockFlow."""

from __future__ import annotations

import os
from pathlib import Path

try:  # python-dotenv é opcional em tempo de import
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


# Raiz do projeto: .../stockflow
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"

# Parâmetros de coleta
TICKER = os.getenv("STOCKFLOW_TICKER", "PETR4.SA")
PERIOD = os.getenv("STOCKFLOW_PERIOD", "5y")
INTERVAL = os.getenv("STOCKFLOW_INTERVAL", "1d")

# Fuso usado no critério de exclusão do pregão em andamento
TIMEZONE = os.getenv("STOCKFLOW_TIMEZONE", "America/Sao_Paulo")

# Arquivo de saída da coleta
RAW_CSV = RAW_DIR / f"{TICKER}.csv"

# Colunas obrigatórias preservadas no CSV
REQUIRED_COLUMNS = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
]

# Monitoramento operacional (F5A)
# MAE de referência do teste acadêmico (ARIMA 1,1,1) e limiar heurístico inicial.
TEST_MAE_REFERENCE = float(os.getenv("STOCKFLOW_TEST_MAE_REFERENCE", "0.7634"))
MAE_DRIFT_THRESHOLD = float(os.getenv("STOCKFLOW_MAE_DRIFT_THRESHOLD", "0.30"))
ROLLING_EVAL_WINDOW = int(os.getenv("STOCKFLOW_ROLLING_EVAL_WINDOW", "20"))

# Horário de fechamento do pregão na B3 (America/Sao_Paulo)
MARKET_CLOSE_HOUR = 18
MARKET_CLOSE_MINUTE = 0

# Coleta incremental de histórico operacional
YAHOO_MAX_RETRIES = int(os.getenv("STOCKFLOW_YAHOO_MAX_RETRIES", "3"))
YAHOO_RETRY_BASE_WAIT = float(os.getenv("STOCKFLOW_YAHOO_RETRY_BASE_WAIT", "5"))
