"""Inferência reutilizável a partir do modelo serializado local."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np

from src import config

MODEL_DIRS = {
    "production": config.MODELS_DIR / "production",
    "evaluation": config.MODELS_DIR / "evaluation",
}

REQUIRED_METADATA = (
    "model_name",
    "model_version",
    "ticker",
    "order",
    "training_end",
    "last_close",
    "forecast_horizon",
    "model_sha256",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model(model_dir=None) -> tuple:
    """Carrega modelo e metadata locais, validando integridade SHA256."""
    directory = Path(model_dir) if model_dir else MODEL_DIRS["production"]
    meta_path = directory / "metadata.json"
    model_path = directory / "model.joblib"
    if not meta_path.exists() or not model_path.exists():
        raise FileNotFoundError(f"Artefatos ausentes em {directory}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED_METADATA if k not in metadata]
    if missing:
        raise ValueError(f"Metadata incompleta: {missing}")
    if sha256_file(model_path) != metadata["model_sha256"]:
        raise ValueError("Integridade do artefato violada (SHA256 divergente)")

    model = joblib.load(model_path)
    return model, metadata


def forecast_one_step(model, history=None) -> float:
    """Previsão pontual de 1 passo (próximo pregão)."""
    if history is None:
        return float(model.forecast(1)[0])
    return float(model.apply(np.asarray(history, dtype=float)).forecast(1)[0])


def forecast_interval(
    model, alpha: float = 0.05, history=None
) -> tuple[float, float]:
    """Intervalo de confiança (default 95%) para a previsão de 1 passo."""
    res = (
        model
        if history is None
        else model.apply(np.asarray(history, dtype=float))
    )
    ci = np.asarray(res.get_forecast(1).conf_int(alpha=alpha))
    return float(ci[0, 0]), float(ci[0, 1])


def predict_next(model_dir=None) -> dict:
    """Inferência para o próximo pregão a partir do modelo carregado."""
    model, metadata = load_model(model_dir)
    price = forecast_one_step(model)
    lower, upper = forecast_interval(model, alpha=0.05)
    reference = float(metadata["last_close"])
    return {
        "ticker": metadata["ticker"],
        "model_name": metadata["model_name"],
        "model_version": metadata["model_version"],
        "order": metadata["order"],
        "last_observation_date": metadata["training_end"],
        "reference_close": reference,
        "forecast_next_session": price,
        "ci95_lower": lower,
        "ci95_upper": upper,
        "expected_pct_change": 100 * (price - reference) / reference,
        "forecast_horizon": metadata["forecast_horizon"],
    }


def main() -> None:
    result = predict_next()
    print(f"Ativo: {result['ticker']}")
    print(
        f"Modelo: {result['model_name']} {result['order']} "
        f"v{result['model_version']}"
    )
    print(f"Última observação: {result['last_observation_date']}")
    print(f"Fechamento de referência: R$ {result['reference_close']:.2f}")
    print(
        f"Previsão próximo pregão: R$ {result['forecast_next_session']:.2f} "
        f"(IC 95%: R$ {result['ci95_lower']:.2f} a R$ {result['ci95_upper']:.2f})"
    )
    print(f"Variação prevista: {result['expected_pct_change']:+.2f}%")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[erro] {exc}", file=sys.stderr)
        sys.exit(1)
