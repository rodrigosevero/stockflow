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
