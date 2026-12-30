"""Avaliação final (teste), serialização e registro no MLflow."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import warnings
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from src import config, evaluate

ARIMA_ORDER = (1, 1, 1)
ARIMA_NAME = "arima111"
MLFLOW_EXPERIMENT = "stockflow-petr4"
MLFLOW_DB = config.ROOT_DIR / "mlflow.db"

REPORTS = config.ROOT_DIR / "reports"
FIGURES = REPORTS / "figures"
EVAL_DIR = config.MODELS_DIR / "evaluation"
PROD_DIR = config.MODELS_DIR / "production"

LIB_KEYS = ("statsmodels", "pandas", "numpy", "scipy")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(config.ROOT_DIR), "rev-parse", "--short", "HEAD"],
            text=True,
        ).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def library_versions() -> dict:
    import importlib.metadata as md

    return {k: md.version(k) for k in LIB_KEYS}


def fit_arima(closes: np.ndarray) -> tuple:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = ARIMA(closes, order=ARIMA_ORDER).fit()
    info = {
        "converged": bool(res.mle_retvals.get("converged", True)),
        "warnings": [str(w.message)[:120] for w in caught],
    }
    return res, info


def walk_forward(fitted, history: list[float], rows: pd.DataFrame) -> np.ndarray:
    """Previsão de 1 passo, sem reajuste, usando só fechamentos conhecidos."""
    preds = np.empty(len(rows), dtype=float)
    for i, row in enumerate(rows.itertuples(index=False)):
        if i == 0:
            history.append(float(row.Close))  # fechamento de t, já conhecido
        preds[i] = float(fitted.apply(np.asarray(history)).forecast(1)[0])
        history.append(float(row.target))  # fechamento real de t+1
    return preds


def _save_fig(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=120, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {path}")


def make_figures(test: pd.DataFrame, preds: dict[str, np.ndarray]) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "font.size": 11,
        }
    )
    dates = test["target_date"]

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(dates, test["target"], label="Real", color="#111827", linewidth=1.8)
    ax.plot(dates, preds["naive"], label="Naive", color="#9ca3af", linewidth=1.0)
    ax.plot(dates, preds[ARIMA_NAME], label="ARIMA(1,1,1)", color="#2563eb", linewidth=1.0)
    ax.set_title("Teste — preço real vs previsto (próximo pregão)")
    ax.set_xlabel("Data do pregão previsto")
    ax.set_ylabel("Preço de fechamento (R$)")
    ax.legend()
    fig.autofmt_xdate()
    _save_fig(fig, "test_predictions.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    actual = test["target"].to_numpy(dtype=float)
    for name, label, color in (
        (ARIMA_NAME, "ARIMA(1,1,1)", "#2563eb"),
        ("naive", "Naive", "#9ca3af"),
    ):
        ax.plot(dates, preds[name] - actual, label=f"Erro {label}", color=color, linewidth=1.0)
    ax.axhline(0, color="#111827", linewidth=1, linestyle="--")
    ax.set_title("Teste — erros de previsão (previsto − real)")
    ax.set_xlabel("Data do pregão previsto")
    ax.set_ylabel("Erro (R$)")
    ax.legend()
    fig.autofmt_xdate()
    _save_fig(fig, "test_errors.png")


def build_metadata(
    *,
    version: str,
    train_dates: pd.Series,
    last_close: float,
    model_path,
    run_id: str,
) -> dict:
    return {
        "model_name": "ARIMA",
        "model_version": version,
        "ticker": config.TICKER,
        "order": list(ARIMA_ORDER),
        "training_start": train_dates.min().strftime("%Y-%m-%d"),
        "training_end": train_dates.max().strftime("%Y-%m-%d"),
        "training_samples": int(len(train_dates)),
        "last_close": float(last_close),
        "forecast_horizon": 1,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "library_versions": library_versions(),
        "git_commit": git_commit(),
        "dataset_sha256": sha256_file(config.RAW_CSV),
        "model_sha256": sha256_file(model_path),
        "mlflow_run_id": run_id,
    }


def save_bundle(out_dir, fitted, metadata_kwargs: dict, *, run_id: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "model.joblib"
    joblib.dump(fitted, model_path)
    metadata = build_metadata(
        model_path=model_path, run_id=run_id, **metadata_kwargs
    )
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return metadata


def verify_serialization(out_dir, expected: float) -> float:
    loaded = joblib.load(out_dir / "model.joblib")
    value = float(loaded.forecast(1)[0])
    if not np.allclose(value, expected):
        raise ValueError(
            f"Previsão divergente após serialização: {value} vs {expected}"
        )
    return value


def log_artifacts(paths) -> None:
    for path in paths:
        mlflow.log_artifact(str(path))


def log_table_metrics(table: pd.DataFrame, metric_cols) -> None:
    for row in table.itertuples(index=False):
        for metric in metric_cols:
            value = getattr(row, metric)
            if pd.notna(value):
                mlflow.log_metric(f"{row.modelo}_{metric.lower()}", float(value))


def main() -> None:
    raw = pd.read_csv(config.RAW_CSV, parse_dates=["Date"]).sort_values("Date")
    raw = raw.reset_index(drop=True)
    test = pd.read_csv(
        config.PROCESSED_DIR / "test.csv", parse_dates=["Date", "target_date"]
    ).sort_values("Date").reset_index(drop=True)

    if len(test) != 185:
        raise ValueError(f"Esperado 185 registros de teste, obtido {len(test)}")
    if not np.allclose(
        test["target"].iloc[:-1].to_numpy(), test["Close"].iloc[1:].to_numpy()
    ):
        raise ValueError("test.csv não é contíguo")

    cutoff = test["Date"].min()
    train_hist = raw[raw["Date"] < cutoff]
    if train_hist.empty or train_hist["Date"].max() >= cutoff:
        raise ValueError("Corte temporal inválido para reajuste pré-teste")
    print(
        f"[info] ajuste pré-teste: {len(train_hist)} fechamentos "
        f"({train_hist['Date'].min():%Y-%m-%d} a {train_hist['Date'].max():%Y-%m-%d})"
    )

    # Modelo de avaliação: reajustado apenas com histórico anterior ao teste
    eval_model, eval_info = fit_arima(train_hist["Close"].to_numpy(dtype=float))
    print(f"[arima] pré-teste converged={eval_info['converged']}")

    arima_preds = walk_forward(
        eval_model, train_hist["Close"].astype(float).tolist(), test
    )
    naive_preds = test["Close"].to_numpy(dtype=float)
    preds = {"naive": naive_preds, ARIMA_NAME: arima_preds}
    if len(arima_preds) != len(test) or not np.isfinite(arima_preds).all():
        raise ValueError("Previsões de teste inválidas")

    actual = test["target"].to_numpy(dtype=float)
    close = test["Close"].to_numpy(dtype=float)
    table = pd.DataFrame(
        [
            {"modelo": name, **evaluate.compute_metrics(actual, preds[name], close)}
            for name in ("naive", ARIMA_NAME)
        ]
    )
    naive_mae = float(table.loc[table["modelo"] == "naive", "MAE"].iloc[0])
    table["ganho_mae_pct"] = 100 * (naive_mae - table["MAE"]) / naive_mae
    table["direcional"] = table.apply(
        lambda r: np.nan if r["modelo"] == "naive" else r["direcional"], axis=1
    )
    table = table[
        ["modelo", "MAE", "RMSE", "MAPE", "direcional", "ganho_mae_pct", "empates"]
    ].sort_values(["MAE", "RMSE"]).reset_index(drop=True)

    REPORTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS / "test_metrics.csv", index=False)
    pred_df = test[["Date", "target_date", "Close", "target"]].copy()
    pred_df["naive"] = naive_preds
    pred_df[ARIMA_NAME] = arima_preds
    pred_df.to_csv(REPORTS / "test_predictions.csv", index=False)

    make_figures(test, preds)
    print("\n=== Métricas de teste (185 obs) ===")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # MLflow: tracking local em SQLite + artefatos locais
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB}")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    commit = git_commit()
    dataset_sha = sha256_file(config.RAW_CSV)
    metric_cols = ("MAE", "RMSE", "MAPE", "direcional", "ganho_mae_pct")

    # Run 1: validação (reaproveita artefatos da F3A, sem retreinar)
    val_table = pd.read_csv(REPORTS / "validation_metrics.csv")
    with mlflow.start_run(run_name="validation_selection") as run:
        mlflow.set_tags(
            {
                "stage": "validation",
                "selected_model": "ARIMA(1,1,1)",
                "git_commit": commit,
            }
        )
        mlflow.log_params(
            {
                "model_name": "ARIMA",
                "model_version": "1.0.0-eval",
                "arima_order": str(ARIMA_ORDER),
                "ticker": config.TICKER,
                "frequency": config.INTERVAL,
                "horizon": 1,
                "dataset_sha256": dataset_sha,
                "selection_metric": "MAE",
            }
        )
        log_table_metrics(val_table, metric_cols)
        log_artifacts(
            [
                REPORTS / "validation_metrics.csv",
                REPORTS / "validation_predictions.csv",
                FIGURES / "validation_predictions.png",
                FIGURES / "model_comparison.png",
            ]
        )
        print(f"[mlflow] validation_selection run={run.info.run_id}")

    # Run 2: avaliação final + modelo de avaliação congelado
    expected_eval = float(eval_model.forecast(1)[0])
    with mlflow.start_run(run_name="final_test_evaluation") as run:
        eval_meta = save_bundle(
            EVAL_DIR,
            eval_model,
            {
                "version": "1.0.0-eval",
                "train_dates": train_hist["Date"],
                "last_close": float(train_hist["Close"].iloc[-1]),
            },
            run_id=run.info.run_id,
        )
        loaded_eval = verify_serialization(EVAL_DIR, expected_eval)
        mlflow.set_tags(
            {
                "stage": "test",
                "note": "métricas do teste pertencem ao modelo ajustado antes do teste",
                "git_commit": commit,
            }
        )
        mlflow.log_params(
            {
                "model_name": eval_meta["model_name"],
                "model_version": eval_meta["model_version"],
                "arima_order": str(ARIMA_ORDER),
                "ticker": config.TICKER,
                "frequency": config.INTERVAL,
                "horizon": 1,
                "training_start": eval_meta["training_start"],
                "training_end": eval_meta["training_end"],
                "training_samples": eval_meta["training_samples"],
                "dataset_sha256": dataset_sha,
                "model_sha256": eval_meta["model_sha256"],
                "git_commit": commit,
            }
        )
        log_table_metrics(table, metric_cols)
        log_artifacts(
            [
                REPORTS / "test_metrics.csv",
                REPORTS / "test_predictions.csv",
                FIGURES / "test_predictions.png",
                FIGURES / "test_errors.png",
                EVAL_DIR / "model.joblib",
                EVAL_DIR / "metadata.json",
            ]
        )
        print(f"[mlflow] final_test_evaluation run={run.info.run_id}")
    print(f"[ok] serialização de avaliação verificada: {loaded_eval:.4f}")

    # Run 3: modelo de produção (todo o histórico até 2026-12-22)
    prod_closes = raw["Close"].to_numpy(dtype=float)
    prod_model, prod_info = fit_arima(prod_closes)
    print(f"[arima] produção converged={prod_info['converged']}")
    expected_prod = float(prod_model.forecast(1)[0])

    with mlflow.start_run(run_name="production_training") as run:
        prod_meta = save_bundle(
            PROD_DIR,
            prod_model,
            {
                "version": "1.0.0",
                "train_dates": raw["Date"],
                "last_close": float(prod_closes[-1]),
            },
            run_id=run.info.run_id,
        )
        loaded_prod = verify_serialization(PROD_DIR, expected_prod)
        mlflow.set_tags({"stage": "production", "git_commit": commit})
        mlflow.log_params(
            {
                "model_name": prod_meta["model_name"],
                "model_version": prod_meta["model_version"],
                "arima_order": str(ARIMA_ORDER),
                "ticker": config.TICKER,
                "frequency": config.INTERVAL,
                "horizon": 1,
                "training_start": prod_meta["training_start"],
                "training_end": prod_meta["training_end"],
                "training_samples": prod_meta["training_samples"],
                "last_close": prod_meta["last_close"],
                "dataset_sha256": dataset_sha,
                "model_sha256": prod_meta["model_sha256"],
                "git_commit": commit,
            }
        )
        log_artifacts(
            [PROD_DIR / "model.joblib", PROD_DIR / "metadata.json"]
        )
        print(f"[mlflow] production_training run={run.info.run_id}")

    print(
        f"[ok] produção: {prod_meta['training_samples']} amostras, "
        f"último fechamento {prod_meta['last_close']:.2f} em "
        f"{prod_meta['training_end']}, previsão {loaded_prod:.4f}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[erro] {exc}", file=sys.stderr)
        sys.exit(1)
