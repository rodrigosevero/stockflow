"""Métricas, relatórios e gráficos de validação dos modelos."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

REPORTS_DIR = config.ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

LABELS = {
    "naive": "Naive",
    "arima110": "ARIMA(1,1,0)",
    "arima011": "ARIMA(0,1,1)",
    "arima111": "ARIMA(1,1,1)",
    "xgboost": "XGBoost",
}


def compute_metrics(
    actual: np.ndarray, pred: np.ndarray, close: np.ndarray
) -> dict:
    err = pred - actual
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.mean(np.abs(err) / actual) * 100)

    # Regra direcional: exclui apenas movimentos reais iguais a zero.
    # Previsão de movimento zero com movimento real não zero conta como erro.
    real_move = actual - close
    pred_move = pred - close
    mask = real_move != 0
    if not mask.any():
        directional = float("nan")
    else:
        directional = float(
            np.mean(
                np.sign(pred_move[mask]) == np.sign(real_move[mask])
            )
            * 100
        )
    predicted_zero = int((pred_move[mask] == 0).sum())

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "direcional": directional,
        "empates": predicted_zero,
    }


def _save(fig, name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.savefig(path, dpi=120, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] {path}")


def run(
    val: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    importance: dict[str, float],
) -> pd.DataFrame:
    actual = val["target"].to_numpy(dtype=float)
    close = val["Close"].to_numpy(dtype=float)

    rows = []
    for name, pred in predictions.items():
        m = compute_metrics(actual, pred, close)
        rows.append({"modelo": name, **m})
    table = pd.DataFrame(rows)

    naive_mae = float(table.loc[table["modelo"] == "naive", "MAE"].iloc[0])
    table["ganho_mae_pct"] = (
        100 * (naive_mae - table["MAE"]) / naive_mae
    )
    # Ganho do Naive contra si mesmo é 0; direcional do Naive é N/A
    table["direcional"] = table.apply(
        lambda r: np.nan if r["modelo"] == "naive" else r["direcional"],
        axis=1,
    )

    table = table[
        ["modelo", "MAE", "RMSE", "MAPE", "direcional", "ganho_mae_pct", "empates"]
    ]
    table = table.sort_values(["MAE", "RMSE"]).reset_index(drop=True)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(REPORTS_DIR / "validation_metrics.csv", index=False)

    pred_df = val[["Date", "target_date", "Close", "target"]].copy()
    for name, pred in predictions.items():
        pred_df[name] = pred
    pred_df.to_csv(REPORTS_DIR / "validation_predictions.csv", index=False)

    best_row = table.iloc[0]
    best_model = str(best_row["modelo"])
    trained = table[table["modelo"] != "naive"]
    best_trained = str(trained.iloc[0]["modelo"])
    best_arima = str(
        table[table["modelo"].str.startswith("arima")].iloc[0]["modelo"]
    )

    print("\n=== Métricas de validação ===")
    show = table.copy()
    show["modelo"] = show["modelo"].map(lambda m: LABELS.get(m, m))
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(
        f"\nMelhor modelo (MAE): {LABELS.get(best_model, best_model)} | "
        f"melhor treinado: {LABELS.get(best_trained, best_trained)} | "
        f"melhor ARIMA: {LABELS.get(best_arima, best_arima)}"
    )
    if best_model == "naive":
        print(
            "[info] Naive venceu; melhor modelo treinado: "
            f"{LABELS.get(best_trained, best_trained)}"
        )

    # Gráficos
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.3,
            "font.size": 11,
        }
    )

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(val["target_date"], actual, label="Real", color="#111827", linewidth=1.8)
    ax.plot(val["target_date"], predictions["naive"], label="Naive", color="#9ca3af", linewidth=1.0)
    ax.plot(
        val["target_date"],
        predictions[best_arima],
        label=f"Melhor ARIMA ({LABELS[best_arima]})",
        color="#2563eb",
        linewidth=1.0,
    )
    ax.plot(val["target_date"], predictions["xgboost"], label="XGBoost", color="#dc2626", linewidth=1.0)
    ax.set_title("Validação — preço real vs previsto (próximo pregão)")
    ax.set_xlabel("Data do pregão previsto")
    ax.set_ylabel("Preço de fechamento (R$)")
    ax.legend()
    fig.autofmt_xdate()
    _save(fig, "validation_predictions.png")

    fig, ax = plt.subplots(figsize=(9, 5))
    labels = [LABELS.get(m, m) for m in table["modelo"]]
    x = np.arange(len(labels))
    width = 0.38
    ax.bar(x - width / 2, table["MAE"], width, label="MAE (R$)", color="#2563eb")
    ax.bar(x + width / 2, table["RMSE"], width, label="RMSE (R$)", color="#f59e0b")
    ax.set_xticks(x, labels)
    ax.set_title("Comparação de modelos — MAE e RMSE (validação)")
    ax.set_ylabel("Erro (R$)")
    ax.legend()
    _save(fig, "model_comparison.png")

    return table
