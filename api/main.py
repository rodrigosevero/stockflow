"""StockFlow API — inferência e histórico operacional de previsões."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query

from api import database, schemas
from api.services import PredictionService, StaleHistoryError
from src import config

DESCRIPTION = (
    "API de previsão do fechamento da PETR4 para o próximo pregão, "
    "com persistência operacional das previsões em SQLite."
)

OPENAPI_TAGS = [
    {"name": "Sistema", "description": "Identificação e estado do serviço."},
    {
        "name": "Modelo",
        "description": "Informações públicas do modelo em produção.",
    },
    {
        "name": "Predições",
        "description": "Geração e consulta de previsões operacionais.",
    },
    {
        "name": "Mercado",
        "description": "Série histórica local de fechamentos consolidados.",
    },
    {
        "name": "Monitoramento",
        "description": "Métricas operacionais e execuções de atualização.",
    },
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.service = None
    app.state.startup_error = None
    try:
        database.init_db()
        app.state.service = PredictionService()
    except Exception as exc:  # noqa: BLE001
        app.state.startup_error = str(exc)
    yield


app = FastAPI(
    title="StockFlow API",
    version="1.0.0",
    description=DESCRIPTION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_tags=OPENAPI_TAGS,
)


def _service() -> PredictionService:
    service = getattr(app.state, "service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Serviço indisponível")
    return service


@app.get("/", summary="Identificação da API", tags=["Sistema"])
def root() -> dict:
    """Retorna identificação, versão e endereços da documentação."""
    return {
        "name": "StockFlow API",
        "version": "1.0.0",
        "docs": "/docs",
        "redoc": "/redoc",
    }


@app.get(
    "/health",
    response_model=schemas.HealthResponse,
    summary="Estado do serviço",
    tags=["Sistema"],
)
def health() -> dict:
    """Verifica disponibilidade do modelo e do banco operacional."""
    service = getattr(app.state, "service", None)
    db_ok = database.check_db()
    if service is None or not db_ok:
        raise HTTPException(status_code=503, detail="Serviço indisponível")
    return {"status": "ok", "model": "ok", "database": "ok"}


@app.get(
    "/api/v1/model",
    response_model=schemas.ModelInfo,
    summary="Informações públicas do modelo",
    tags=["Modelo"],
)
def model_info() -> dict:
    """Informações públicas do modelo em produção (sem caminhos locais)."""
    return _service().info()


@app.post(
    "/api/v1/predict",
    response_model=schemas.PredictResponse,
    summary="Gerar previsão do próximo pregão",
    tags=["Predições"],
    responses={503: {"description": "Serviço ou histórico operacional indisponível"}},
)
def create_prediction(request: schemas.PredictRequest) -> dict:
    """Gera e persiste a previsão de 1 passo.

    Utiliza o estado ARIMA atualizado com os fechamentos operacionais.
    Requisições repetidas para a mesma referência retornam a previsão já
    registrada, sem duplicar nem alterar dados. Se o histórico estiver
    desatualizado, a previsão operacional é bloqueada (503).
    """
    service = _service()
    try:
        result = service.predict(request.ticker, request.horizon)
    except StaleHistoryError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    record = {
        **result,
        "target_date": None,
        "status": "pending",
        "created_at": database.utc_now_iso(),
    }
    row, _ = database.insert_prediction(record)
    return {
        "id": row["id"],
        "ticker": row["ticker"],
        "model": row["model_name"],
        "version": row["model_version"],
        "reference_date": row["reference_date"],
        "reference_close": row["reference_close"],
        "predicted_close": row["predicted_close"],
        "predicted_change_pct": row["predicted_change_pct"],
        "prediction_interval": {
            "level": row["confidence_level"],
            "lower": row["lower_bound"],
            "upper": row["upper_bound"],
        },
        "horizon": row["horizon"],
        "currency": "BRL",
        "status": row["status"],
        "created_at": row["created_at"],
    }


@app.get(
    "/api/v1/predictions",
    response_model=schemas.PredictionList,
    summary="Histórico de previsões",
    tags=["Predições"],
)
def list_predictions(
    limit: int = Query(20, ge=1, le=100, description="Itens por página"),
    offset: int = Query(0, ge=0, description="Deslocamento da página"),
    status: str | None = Query(
        None,
        pattern="^(pending|evaluated|excluded)$",
        description="Filtro por status",
    ),
) -> dict:
    """Lista as previsões registradas, da mais recente para a mais antiga."""
    items, total = database.list_predictions(
        limit=limit, offset=offset, status=status
    )
    return {"total": total, "limit": limit, "offset": offset, "items": items}


@app.get(
    "/api/v1/predictions/latest",
    response_model=schemas.PredictionRecord,
    summary="Última previsão registrada",
    tags=["Predições"],
    responses={404: {"description": "Nenhuma previsão registrada"}},
)
def latest_prediction() -> dict:
    """Retorna a previsão mais recente ou 404 se não houver registros."""
    row = database.latest_prediction()
    if row is None:
        raise HTTPException(status_code=404, detail="Nenhuma previsão registrada")
    return row


@app.get(
    "/api/v1/market/history",
    response_model=schemas.MarketHistoryResponse,
    summary="Série histórica de fechamentos",
    tags=["Mercado"],
)
def market_history(
    start: str | None = Query(
        None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="Data inicial (AAAA-MM-DD)"
    ),
    end: str | None = Query(
        None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="Data final (AAAA-MM-DD)"
    ),
) -> dict:
    """Combina o histórico de treinamento local com os fechamentos operacionais.

    Sem duplicar datas e sem consulta externa durante a requisição.
    """
    items = database.combined_market_history(start=start, end=end)
    return {"ticker": config.TICKER, "count": len(items), "items": items}


@app.get(
    "/api/v1/updates",
    response_model=schemas.UpdateList,
    summary="Execuções da atualização diária",
    tags=["Monitoramento"],
)
def updates(limit: int = Query(10, ge=1, le=50, description="Execuções retornadas")) -> dict:
    """Últimas execuções do daily_update com duração e resumo."""
    runs = database.list_update_runs(limit=limit)
    return {"count": len(runs), "items": runs}


@app.get(
    "/api/v1/metrics",
    response_model=schemas.MetricsResponse,
    summary="Métricas e monitoramento operacional",
    tags=["Monitoramento"],
)
def metrics() -> dict:
    """Métricas calculadas exclusivamente sobre previsões operacionais legítimas.

    Previsões pendentes, retroativas ou excluídas não entram no desempenho.
    ``monitoring_status`` usa o MAE de teste acadêmico como referência e um
    limiar heurístico inicial de 30% acima dele (não é prova estatística de
    drift). Enquanto não houver avaliações suficientes, retorna
    ``insufficient_data`` e métricas ``null``.
    """
    return database.operational_metrics()
