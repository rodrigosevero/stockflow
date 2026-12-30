# StockFlow

Projeto acadêmico de Machine Learning Engineering (FIAP — Pós-graduação, Fase 5).

**Objetivo:** prever o preço de fechamento da PETR4 no próximo pregão e
disponibilizar o modelo em produção utilizando práticas de MLOps.

## Escopo atual (F1 e F2)

- F1 — estrutura, ambiente virtual, configuração central (`src/config.py`) e
  coleta do histórico diário via `yfinance` (`src/collect.py`), gerando
  `data/raw/PETR4.SA.csv`.
- F2 — engenharia de atributos (`src/features.py`), divisão temporal
  centralizada (`src/split.py`) e análise exploratória (`src/eda.py`),
  restrita ao período de treinamento.
- F3A — comparação de modelos (`src/train.py`, `src/evaluate.py`) usando
  apenas treino e validação: Naive, ARIMA(1,1,0), ARIMA(0,1,1),
  ARIMA(1,1,1) walk-forward de 1 passo e XGBoost Regressor sobre
  `target - Close`. Métricas em `reports/validation_metrics.csv`,
  previsões em `reports/validation_predictions.csv` e gráficos em
  `reports/figures/`.

```bash
python -m src.train   # treina, avalia e gera relatórios/gráficos da F3A
```

## F3B — avaliação final, MLflow e inferência

Modelo congelado: ARIMA(1,1,1) (menor MAE na validação).

- `python -m src.finalize` — reajusta o modelo com o histórico anterior ao
  teste, avalia em `test.csv` (185 obs.), salva
  `reports/test_metrics.csv`, `reports/test_predictions.csv`,
  `reports/figures/test_predictions.png`, `reports/figures/test_errors.png`,
  serializa `models/evaluation/` e `models/production/` (com `metadata.json`)
  e registra 3 runs no experimento MLflow `stockflow-petr4`
  (`validation_selection`, `final_test_evaluation`, `production_training`).
- `python -m src.predict` — carrega o modelo de produção, valida o SHA256
  e informa previsão de 1 passo, intervalo de 95%, fechamento de referência,
  variação percentual, data da última observação e versão do modelo.

Tracking MLflow local (SQLite `mlflow.db` + artefatos em `mlartifacts/`,
ambos fora do Git):

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## F4 — API REST e persistência operacional

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- Swagger em `/docs`, ReDoc em `/redoc`.
- O modelo de produção e o banco são carregados no `lifespan` da aplicação;
  o artefato tem integridade (SHA256) e compatibilidade validadas na subida.

### Endpoints

| Método | Rota | Descrição |
| --- | --- | --- |
| GET | `/` | Identificação, versão e links da documentação |
| GET | `/health` | Disponibilidade do modelo e do banco (503 se indisponível) |
| GET | `/api/v1/model` | Informações públicas do modelo em produção |
| POST | `/api/v1/predict` | Gera e persiste a previsão do próximo pregão (idempotente) |
| GET | `/api/v1/predictions` | Histórico em ordem decrescente (`limit` 1–100, `offset`, `status`) |
| GET | `/api/v1/predictions/latest` | Última previsão registrada (404 se vazia) |
| GET | `/api/v1/metrics` | Métricas apenas das previsões operacionais avaliadas |

### Exemplo

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"ticker": "PETR4.SA", "horizon": 1}'
```

### Persistência

- Banco operacional SQLite: `data/stockflow.db` (sobrescrevível por
  `STOCKFLOW_DB_PATH`), independente do `mlflow.db`.
- Tabela `predictions` criada de forma idempotente; unicidade por
  `ticker + model_sha256 + reference_date + horizon`. Requisições repetidas
  retornam o registro existente sem duplicar nem alterar dados.
- `target_date` permanece `null` até existir calendário/observação real;
  timestamps em UTC.

### Limitações atuais

- Apenas `PETR4.SA` e horizonte 1.
- A previsão usa o modelo congelado cuja última observação é `2026-12-22`;
  a `reference_date` é sempre exposta e o modelo não é apresentado como
  baseado no pregão corrente.
- Ainda não há incorporação automática de novos fechamentos ao estado ARIMA
  (previsto para a F5) nem conciliação de `actual_close`.
- Sem autenticação, scheduler ou Docker (fora do escopo desta fase).

## Dados e atributos (F2)

- Features numéricas: `Close`, `Volume`, `lag_1`, `lag_2`, `lag_3`, `lag_5`,
  `sma_5`, `sma_10`, `sma_20`, `return_1d`, `volatility_5`, `volatility_20`,
  `daily_range` (sem `Adj Close`, sem normalização e sem imputação).
- Alvo: `target = Close.shift(-1)` com `target_date` do próximo pregão.
- Divisão cronológica sem shuffle (~70/15/15) com descarte de fronteira para
  evitar vazamento: `target_date` de cada conjunto é sempre anterior à
  primeira `Date` do conjunto seguinte.
- Saídas em `data/processed/`: `dataset.csv`, `train.csv`, `validation.csv`,
  `test.csv` e `latest_features.csv` (última linha válida para inferência,
  sem target).
- Gráficos exploratórios em `reports/figures/`.

```bash
python -m src.features   # gera atributos e divisão temporal
python -m src.eda        # estatísticas do treino + gráficos em reports/figures/
```

## Requisitos

- Python 3.12 ou superior (validado em Python 3.14.4).
- Acesso à internet para a coleta via Yahoo Finance.
- Git.

## Instalação

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> Se `ensurepip` não estiver disponível no sistema (ex.: Debian/Ubuntu sem
> `python3.X-venv`), crie o venv com `python3 -m venv --without-pip .venv` e
> instale com `pip3 --python .venv/bin/python install -r requirements.txt`.

## Configuração

Copie o arquivo de exemplo e ajuste se necessário:

```bash
cp .env.example .env
```

| Variável | Padrão | Descrição |
| --- | --- | --- |
| `STOCKFLOW_TICKER` | `PETR4.SA` | Ticker coletado |
| `STOCKFLOW_PERIOD` | `5y` | Período do histórico |
| `STOCKFLOW_INTERVAL` | `1d` | Intervalo das barras |
| `STOCKFLOW_TIMEZONE` | `America/Sao_Paulo` | Fuso do critério de corte |

## Execução da coleta

```bash
python -m src.collect
```

Saída: `data/raw/PETR4.SA.csv` com as colunas
`Date, Open, High, Low, Close, Adj Close, Volume`
(`Close` é o preço de fechamento nominal; `auto_adjust=False`).

Regras aplicadas na coleta:

- Ordenação cronológica e validação de duplicidades, ausentes e preços inválidos.
- Nenhum preenchimento artificial de dados ausentes.
- O pregão corrente é descartado se ainda estiver em andamento
  (critério conservador: data igual a hoje e horário < 18:00 em `America/Sao_Paulo`).
- O arquivo só é substituído (de forma atômica) se a coleta for válida;
  falhas de rede ou retorno vazio preservam o arquivo existente.

## Estrutura

```
stockflow/
  data/raw/          # CSV coletado (fora do versionamento)
  data/processed/    # dados tratados (fases futuras)
  models/            # artefatos de modelos (fases futuras)
  notebooks/         # análise exploratória (fases futuras)
  src/config.py      # configuração central
  src/collect.py     # coleta de dados
  api/               # FastAPI (fases futuras)
  dashboard/         # Streamlit (fases futuras)
  requirements.txt
  .env.example
```
