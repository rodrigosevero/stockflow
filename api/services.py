"""Serviço de inferência separado da camada HTTP."""

from __future__ import annotations

import numpy as np

from api import database
from src import calendar_b3, config, predict

SUPPORTED_HORIZON = 1
SUPPORTED_TICKERS = (config.TICKER,)
CONFIDENCE_LEVEL = 0.95


class StaleHistoryError(RuntimeError):
    """Histórico operacional desatualizado: previsão operacional bloqueada."""


class PredictionService:
    """Carrega o modelo local uma vez e expõe inferência de 1 passo.

    O artefato serializado nunca é alterado: novos fechamentos operacionais
    (tabela ``market_history``) são incorporados em memória ao estado ARIMA,
    em ordem e sem reajustar parâmetros.
    """

    def __init__(self, model_dir=None) -> None:
        self.model, self.metadata = predict.load_model(model_dir)
        self._validate_compatibility()
        self.training_end = self.metadata["training_end"]
        self._base_history = [
            float(v)
            for v in np.asarray(self.model.model.endog, dtype=float).ravel()
        ]

    def _validate_compatibility(self) -> None:
        meta = self.metadata
        if not hasattr(self.model, "forecast"):
            raise ValueError("Artefato não é um modelo ARIMA válido")
        if int(meta.get("forecast_horizon", 0)) != SUPPORTED_HORIZON:
            raise ValueError("Horizonte do artefato incompatível")
        if meta.get("ticker") not in SUPPORTED_TICKERS:
            raise ValueError("Ticker do artefato não suportado")
        order = meta.get("order")
        if not isinstance(order, list) or len(order) != 3:
            raise ValueError("Ordem ARIMA inválida no metadata")
        if not meta.get("model_sha256") or not meta.get("training_end"):
            raise ValueError("Metadata incompleta")

    def operational_state(self, path=None) -> tuple[list[float], str]:
        """Histórico base + fechamentos operacionais posteriores ao treino."""
        rows = database.market_history_rows(
            self.metadata["ticker"], after=self.training_end, path=path
        )
        closes = [float(r["close"]) for r in rows]
        last_date = rows[-1]["date"] if rows else self.training_end
        return self._base_history + closes, last_date

    def data_status(self, last_date: str | None = None, path=None) -> str:
        if last_date is None:
            rows = database.market_history_rows(
                self.metadata["ticker"], after=self.training_end, path=path
            )
            last_date = rows[-1]["date"] if rows else self.training_end
        expected = calendar_b3.last_completed_session().isoformat()
        return "ok" if last_date >= expected else "stale"

    def info(self) -> dict:
        meta = self.metadata
        return {
            "model_name": meta["model_name"],
            "order": meta["order"],
            "version": meta["model_version"],
            "ticker": meta["ticker"],
            "training_start": meta["training_start"],
            "training_end": meta["training_end"],
            "training_samples": meta["training_samples"],
            "horizon": meta["forecast_horizon"],
            "last_observation_date": meta["training_end"],
        }

    def forecast(
        self,
        history=None,
        reference_date: str | None = None,
        require_fresh: bool = True,
    ) -> dict:
        """Inferência de 1 passo a partir do estado atualizado."""
        if history is None:
            history, last_date = self.operational_state()
            if require_fresh and self.data_status(last_date) != "ok":
                raise StaleHistoryError(
                    "Histórico operacional desatualizado; execute "
                    "python -m src.daily_update antes de gerar nova previsão"
                )
            reference_date = last_date
        else:
            history = [float(v) for v in history]
            reference_date = reference_date or self.training_end

        price = predict.forecast_one_step(self.model, history=history)
        lower, upper = predict.forecast_interval(
            self.model, alpha=1 - CONFIDENCE_LEVEL, history=history
        )
        reference = float(history[-1])
        return {
            "reference_date": reference_date,
            "reference_close": reference,
            "predicted_close": price,
            "predicted_change_pct": 100 * (price - reference) / reference,
            "lower_bound": lower,
            "upper_bound": upper,
            "confidence_level": CONFIDENCE_LEVEL,
        }

    def predict(
        self,
        ticker: str,
        horizon: int,
        history=None,
        reference_date: str | None = None,
    ) -> dict:
        if ticker not in SUPPORTED_TICKERS:
            raise ValueError(f"Ticker não suportado: {ticker}")
        if horizon != SUPPORTED_HORIZON:
            raise ValueError(f"Horizonte não suportado: {horizon}")
        result = self.forecast(history=history, reference_date=reference_date)
        result.update(
            {
                "ticker": ticker,
                "model_name": self.metadata["model_name"],
                "model_version": self.metadata["model_version"],
                "model_sha256": self.metadata["model_sha256"],
                "horizon": horizon,
            }
        )
        return result
