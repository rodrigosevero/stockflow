"""Schemas Pydantic da StockFlow API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictRequest(BaseModel):
    """Payload de solicitação de previsão (somente campos conhecidos)."""

    model_config = ConfigDict(extra="forbid")

    ticker: Literal["PETR4.SA"] = Field(
        ..., description="Ativo suportado (exclusivamente PETR4.SA)"
    )
    horizon: Literal[1] = Field(
        1, description="Horizonte de previsão em pregões (exclusivamente 1)"
    )


class PredictionInterval(BaseModel):
    level: float = Field(..., description="Nível de confiança (0.95)")
    lower: float = Field(..., description="Limite inferior do intervalo")
    upper: float = Field(..., description="Limite superior do intervalo")


class PredictResponse(BaseModel):
    id: int = Field(..., description="Identificador da previsão persistida")
    ticker: str
    model: str
    version: str
    reference_date: str = Field(
        ..., description="Data da última observação usada como referência"
    )
    reference_close: float = Field(
        ..., description="Fechamento de referência (R$)"
    )
    predicted_close: float = Field(
        ..., description="Fechamento previsto para o próximo pregão (R$)"
    )
    predicted_change_pct: float = Field(
        ..., description="Variação percentual prevista sobre a referência"
    )
    prediction_interval: PredictionInterval
    horizon: int
    currency: str = Field("BRL", description="Moeda dos preços")
    status: str = Field(..., description="Status operacional (pending/evaluated)")
    created_at: str = Field(..., description="Timestamp UTC de criação")


class ModelInfo(BaseModel):
    model_name: str
    order: list[int]
    version: str
    ticker: str
    training_start: str
    training_end: str
    training_samples: int
    horizon: int
    last_observation_date: str


class HealthResponse(BaseModel):
    status: str
    model: str
    database: str


class PredictionRecord(BaseModel):
    id: int
    ticker: str
    model_name: str
    model_version: str
    model_sha256: str
    reference_date: str
    reference_close: float
    target_date: str | None
    horizon: int
    predicted_close: float
    predicted_change_pct: float
    lower_bound: float
    upper_bound: float
    confidence_level: float
    actual_close: float | None
    absolute_error: float | None
    percentage_error: float | None
    status: str
    created_at: str
    evaluated_at: str | None
    exclusion_reason: str | None = None


class PredictionList(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[PredictionRecord]


class MarketPoint(BaseModel):
    date: str = Field(..., description="Data do pregão (AAAA-MM-DD)")
    close: float = Field(..., description="Fechamento observado (R$)")


class MarketHistoryResponse(BaseModel):
    ticker: str
    count: int
    items: list[MarketPoint]


class UpdateRun(BaseModel):
    id: int
    started_at: str
    finished_at: str | None
    duration_seconds: float | None
    status: str
    new_closes: int
    reconciled: int
    excluded: int
    prediction_id: int | None
    message: str | None


class UpdateList(BaseModel):
    count: int
    items: list[UpdateRun]


class MetricsResponse(BaseModel):
    total_predictions: int
    pending_predictions: int
    evaluated_predictions: int
    excluded_predictions: int = 0
    mae: float | None
    rmse: float | None
    mape: float | None
    directional_accuracy: float | None
    baseline_mae: float | None = None
    improvement_vs_naive_pct: float | None = None
    rolling_mae_20: float | None = None
    interval_coverage_pct: float | None = None
    latest_market_date: str | None = None
    last_successful_update: str | None = None
    data_status: str | None = None
    monitoring_status: str | None = None
