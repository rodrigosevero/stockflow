"""Treinamento e comparação de modelos (Naive, ARIMA, XGBoost)."""

from __future__ import annotations

import sys
import time
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor

from src import config, evaluate

FEATURE_COLUMNS = [
    "Close",
    "Volume",
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_5",
    "sma_5",
    "sma_10",
    "sma_20",
    "return_1d",
    "volatility_5",
    "volatility_20",
    "daily_range",
]

ARIMA_ORDERS = [(1, 1, 0), (0, 1, 1), (1, 1, 1)]


def load_sets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carrega apenas treino e validação (teste não é lido)."""
    train = pd.read_csv(
        config.PROCESSED_DIR / "train.csv",
        parse_dates=["Date", "target_date"],
    )
    val = pd.read_csv(
        config.PROCESSED_DIR / "validation.csv",
        parse_dates=["Date", "target_date"],
    )
    for name, df in (("train", train), ("validation", val)):
        if df["Date"].duplicated().any() or df["target_date"].duplicated().any():
            raise ValueError(f"Datas duplicadas em {name}")
    if val["Date"].min() <= train["Date"].max():
        raise ValueError("Sobreposição temporal entre treino e validação")
    return train, val


def naive_predict(val: pd.DataFrame) -> np.ndarray:
    """Baseline: preço previsto = último fechamento conhecido."""
    return val["Close"].to_numpy()


def arima_predict(
    train: pd.DataFrame, val: pd.DataFrame, order: tuple[int, int, int]
) -> tuple[np.ndarray, dict]:
    """Walk-forward de 1 passo sem reajustar parâmetros do modelo."""
    # Série histórica: treino + último fechamento conhecido do treino
    # (target da última linha do treino = fechamento da fronteira).
    boundary_close = float(train["target"].iloc[-1])
    boundary_date = train["target_date"].iloc[-1]
    if boundary_date >= val["Date"].min():
        raise ValueError("Fronteira ARIMA inválida")

    train_series = train["Close"].to_numpy(dtype=float)
    history = list(train_series) + [boundary_close]

    with warnings.catch_warnings(record=True) as fit_warnings:
        warnings.simplefilter("always")
        fitted = ARIMA(train_series, order=order).fit()

    converged = bool(fitted.mle_retvals.get("converged", True))
    preds = np.empty(len(val), dtype=float)

    for i, row in enumerate(val.itertuples(index=False)):
        if i == 0:
            # Fechamento de t já conhecido (após o pregão t)
            history.append(float(row.Close))
        updated = fitted.apply(np.asarray(history))
        preds[i] = float(updated.forecast(1)[0])
        # Observação real de t+1 disponível antes da próxima previsão
        history.append(float(row.target))

    info = {
        "order": order,
        "converged": converged,
        "fit_warnings": len(fit_warnings),
        "warning_msgs": sorted({str(w.message)[:120] for w in fit_warnings}),
    }
    return preds, info


def xgb_predict(train: pd.DataFrame, val: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """XGBoost prevê a variação target - Close; preço = Close + delta."""
    model = XGBRegressor(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=2,
    )
    X_train = train[FEATURE_COLUMNS].to_numpy(dtype=float)
    y_train = (train["target"] - train["Close"]).to_numpy(dtype=float)
    model.fit(X_train, y_train)

    delta = model.predict(val[FEATURE_COLUMNS].to_numpy(dtype=float))
    preds = val["Close"].to_numpy(dtype=float) + delta
    importance = dict(
        sorted(
            zip(FEATURE_COLUMNS, model.feature_importances_.tolist()),
            key=lambda kv: kv[1],
            reverse=True,
        )
    )
    return preds, {"importance": importance}


def main() -> None:
    t0 = time.perf_counter()
    train, val = load_sets()

    predictions: dict[str, np.ndarray] = {"naive": naive_predict(val)}

    for order in ARIMA_ORDERS:
        name = f"arima{order[0]}{order[1]}{order[2]}"
        preds, info = arima_predict(train, val, order)
        predictions[name] = preds
        print(
            f"[arima] {name}: converged={info['converged']} "
            f"warnings={info['fit_warnings']}"
        )
        for msg in info["warning_msgs"]:
            print(f"        warning: {msg}")

    xgb_preds, xgb_meta = xgb_predict(train, val)
    predictions["xgboost"] = xgb_preds

    elapsed = time.perf_counter() - t0
    print(f"\n[ok] treinamento concluído em {elapsed:.1f}s")

    evaluate.run(val, predictions, xgb_meta["importance"])

    print("\n=== Top 5 features (XGBoost) ===")
    for name, value in list(xgb_meta["importance"].items())[:5]:
        print(f"  {name:15s} {value:.4f}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[erro] {exc}", file=sys.stderr)
        sys.exit(1)
