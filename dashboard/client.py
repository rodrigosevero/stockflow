"""Cliente HTTP da API do StockFlow (dados operacionais via FastAPI)."""

from __future__ import annotations

import os
import time

import requests

DEFAULT_API_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT = 5.0
CACHE_TTL = 30.0  # segundos (limite de 60s)


class ApiError(RuntimeError):
    """Falha de comunicação com a API."""


class StockFlowClient:
    def __init__(
        self,
        base_url: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        ttl: float = CACHE_TTL,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("STOCKFLOW_API_URL", DEFAULT_API_URL)
        ).rstrip("/")
        # URL pública da documentação (separada da URL interna p/ Docker futuro)
        self.docs_url = os.getenv(
            "STOCKFLOW_API_DOCS_URL", f"{self.base_url}/docs"
        )
        self.timeout = timeout
        self.ttl = ttl
        self._cache: dict = {}

    def clear_cache(self) -> None:
        self._cache.clear()

    def _request(self, path: str, params: dict | None = None) -> requests.Response:
        try:
            return requests.get(
                f"{self.base_url}{path}", params=params, timeout=self.timeout
            )
        except requests.RequestException as exc:
            raise ApiError("Não foi possível conectar à API do StockFlow.") from exc

    def _get(self, path: str, params: dict | None = None) -> dict:
        key = (path, tuple(sorted((params or {}).items())))
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached and now - cached[0] < self.ttl:
            return cached[1]

        response = self._request(path, params)
        if response.status_code >= 400:
            raise ApiError(f"A API retornou erro {response.status_code}.")
        data = response.json()
        self._cache[key] = (now, data)
        return data

    def health(self) -> bool:
        try:
            response = self._request("/health")
            return response.status_code == 200
        except ApiError:
            return False

    def root(self) -> dict:
        return self._get("/")

    def model_info(self) -> dict:
        return self._get("/api/v1/model")

    def metrics(self) -> dict:
        return self._get("/api/v1/metrics")

    def latest_prediction(self) -> dict | None:
        response = self._request("/api/v1/predictions/latest")
        if response.status_code == 404:
            return None
        if response.status_code >= 400:
            raise ApiError(f"A API retornou erro {response.status_code}.")
        return response.json()

    def predictions(
        self, limit: int = 100, offset: int = 0, status: str | None = None
    ) -> dict:
        params: dict = {"limit": limit, "offset": offset}
        if status:
            params["status"] = status
        return self._get("/api/v1/predictions", params=params)

    def market_history(
        self, start: str | None = None, end: str | None = None
    ) -> dict:
        params = {k: v for k, v in {"start": start, "end": end}.items() if v}
        return self._get("/api/v1/market/history", params=params or None)

    def updates(self, limit: int = 10) -> dict:
        return self._get("/api/v1/updates", params={"limit": limit})
