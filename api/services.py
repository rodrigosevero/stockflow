"""Serviço de inferência separado da camada HTTP."""

from __future__ import annotations

from src import config, predict

SUPPORTED_HORIZON = 1
SUPPORTED_TICKERS = (config.TICKER,)
CONFIDENCE_LEVEL = 0.95


class PredictionService:
    """Carrega o modelo local uma única vez e expõe inferência de 1 passo.

    A função ``forecast`` aceita ``history`` opcional (lista de fechamentos),
    o que permite, em fase futura, incorporar novas observações ao estado
    ARIMA sem reajustar parâmetros e sem alterar o artefato serializado.
    """

    def __init__(self, model_dir=None) -> None:
        self.model, self.metadata = predict.load_model(model_dir)
        self._validate_compatibility()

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

    def forecast(self, history=None) -> dict:
        """Inferência de 1 passo com intervalo de confiança de 95%."""
        price = predict.forecast_one_step(self.model, history=history)
        lower, upper = predict.forecast_interval(
            self.model, alpha=1 - CONFIDENCE_LEVEL, history=history
        )
        reference = float(self.metadata["last_close"])
        return {
            "reference_date": self.metadata["training_end"],
            "reference_close": reference,
            "predicted_close": price,
            "predicted_change_pct": 100 * (price - reference) / reference,
            "lower_bound": lower,
            "upper_bound": upper,
            "confidence_level": CONFIDENCE_LEVEL,
        }

    def predict(self, ticker: str, horizon: int, history=None) -> dict:
        if ticker not in SUPPORTED_TICKERS:
            raise ValueError(f"Ticker não suportado: {ticker}")
        if horizon != SUPPORTED_HORIZON:
            raise ValueError(f"Horizonte não suportado: {horizon}")
        result = self.forecast(history=history)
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
