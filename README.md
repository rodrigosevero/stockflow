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
- Sem autenticação, scheduler ou Docker (fora do escopo desta fase).

## F5A — automação e monitoramento operacional

Comando diário (adequado para cron/EasyPanel externo; não há scheduler interno):

```bash
python -m src.daily_update
```

Fluxo idempotente: atualiza `market_history` (yfinance incremental,
`auto_adjust=False`, calendário B3 via `pandas_market_calendars`/BMF, ignora
pregão em andamento e não preenche lacunas), concilia previsões pendentes,
incorpora em memória os fechamentos operacionais ao estado ARIMA (sem reajustar
parâmetros nem alterar o artefato) e gera previsão apenas para o próximo pregão
válido. Se o histórico estiver desatualizado, a previsão operacional é bloqueada
(503 na API) e o estado é sinalizado.

- Tabelas adicionais: `market_history` (único por `ticker + date`) e
  `update_runs` (última atualização bem-sucedida e falhas).
- `predictions.status`: `pending`, `evaluated` ou `excluded`
  (`exclusion_reason = retroactive` quando `created_at` não antecede o
  fechamento do pregão alvo); excluídas não entram nas métricas.
- `GET /api/v1/metrics` passa a incluir `excluded_predictions`, `baseline_mae`
  (Naive = `reference_close`), `improvement_vs_naive_pct`, `rolling_mae_20`
  (exige 20 avaliações), `interval_coverage_pct`, `latest_market_date`,
  `last_successful_update`, `data_status` (`ok`/`stale`/`empty`) e
  `monitoring_status`.
- `monitoring_status`: `insufficient_data` (< 20 avaliações), `normal` ou
  `attention` quando o MAE rolante de 20 excede em mais de 30% o MAE de
  referência do teste (0.7634). É um limiar heurístico operacional inicial,
  não prova estatística de drift. Não há retreinamento automático.
- Variáveis opcionais: `STOCKFLOW_DB_PATH`, `STOCKFLOW_TEST_MAE_REFERENCE`,
  `STOCKFLOW_MAE_DRIFT_THRESHOLD`, `STOCKFLOW_ROLLING_EVAL_WINDOW`.

## F5B — Dashboard (Streamlit + Plotly)

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000   # API
python -m streamlit run dashboard/app.py                      # Dashboard (8501)
```

- URLs locais: API `http://127.0.0.1:8000` (Swagger em `/docs`),
  dashboard `http://127.0.0.1:8501`.
- Dados operacionais vêm exclusivamente da API (o dashboard não acessa o
  SQLite). Configuração: `STOCKFLOW_API_URL` (URL interna) e
  `STOCKFLOW_API_DOCS_URL` (URL pública da documentação, para uso futuro em
  Docker). Cache curto de 30 s e botão **Atualizar dados** na sidebar.
- O dashboard nunca chama `POST /api/v1/predict` automaticamente.
- Quatro páginas: **Visão geral** (último fechamento observado, previsão,
  variação, intervalo 95%, série histórica com períodos 30D/90D/6M/1A/5A e
  previsão destacada), **Monitoramento** (MAE, RMSE, MAPE, acurácia
  direcional, baseline, ganho vs Naive, MAE móvel 20, cobertura do IC, status
  e histórico de previsões com filtros), **Experimentos** (relatórios
  acadêmicos de `reports/`, separados dos resultados operacionais) e
  **MLOps** (saúde da API/banco, estado do modelo, histórico de execuções,
  link do Swagger e referência ao experimento MLflow `stockflow-petr4`).
- Endpoints complementares: `GET /api/v1/market/history` (série local de
  fechamentos, filtros `start`/`end`) e `GET /api/v1/updates` (últimas
  execuções do `daily_update`).

## F6A — Docker e distribuição

Imagem única (`stockflow:local`) para API e dashboard, com
`requirements-runtime.txt` (sem MLflow, XGBoost e ferramentas de treino) e
artefatos versionados em `models/` e `reports/`.

```bash
# build e inicialização
docker compose up -d --build

# portas alternativas locais (opcional)
STOCKFLOW_API_PORT=18000 STOCKFLOW_DASHBOARD_PORT=18501 docker compose up -d --build

# status e logs
docker compose ps
docker compose logs -f stockflow-api
docker compose logs -f stockflow-dashboard

# atualização diária manual (usa o mesmo banco da API)
docker compose exec stockflow-api python -m src.daily_update

# parada (mantém o volume)
docker compose down
```

- Portas padrão (publicadas apenas em `127.0.0.1`): API `8000`, dashboard
  `8501`.
- Persistência: volume `stockflow-storage` montado em `/app/storage` apenas na
  API; banco em `/app/storage/stockflow.db` (via `STOCKFLOW_DB_PATH`). O banco
  nasce vazio e as tabelas são criadas de forma idempotente.
- O dashboard acessa a API por `http://stockflow-api:8000` na rede interna
  (`STOCKFLOW_API_URL`) e não monta o volume do SQLite.
- O histórico de treinamento é reconstruído sem o CSV bruto: datas pelos
  pregões do calendário B3 e fechamentos preservados no artefato de produção
  (`src/market_series.py`), validando a contagem.
- Diagnóstico:
  `docker compose exec stockflow-api python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8000/health').read())"`.
- O serviço é saudável sem dados de mercado atualizados; `data_status=stale`
  apenas bloqueia novas previsões operacionais até rodar o `daily_update`.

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

## Implantação no EasyPanel

Dois serviços usando a mesma imagem do repositório (`Dockerfile`) e o mesmo
volume persistente apenas na API.

**Serviço API**
- Comando: `python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1`
- Porta do container: `8000` (exponha o domínio/HTTPS do painel para ela).
- Variáveis: `STOCKFLOW_DB_PATH=/app/storage/stockflow.db`
- Volume persistente montado em `/app/storage`.
- Healthcheck HTTP: `GET /health` (porta 8000). O serviço é saudável mesmo
  com `data_status=stale` (dados de mercado desatualizados apenas bloqueiam
  novas previsões operacionais).

**Serviço Dashboard**
- Comando: `python -m streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true`
- Porta do container: `8501`.
- Variáveis: `STOCKFLOW_API_URL=http://<hostname-interno-da-api>:8000` e
  `STOCKFLOW_API_DOCS_URL=https://<seu-dominio-da-api>/docs`.
- Não monta volume do SQLite; fala com a API pela rede interna dos containers
  (nunca use `localhost` para a API entre serviços diferentes).
- Healthcheck HTTP: `GET /_stcore/health` (porta 8501).

**Operação**
- Atualização diária manual (agendável por cron externo, sem scheduler interno):
  `docker compose exec stockflow-api python -m src.daily_update`
  (em produção, execute no serviço API via console/exec do painel).
- Logs e diagnóstico: `docker compose logs -f stockflow-api`,
  `docker compose ps`, `GET /health`, `GET /api/v1/metrics`.
- Sem `python-dotenv`: todas as variáveis são lidas do ambiente do container
  (o arquivo `.env` local é opcional e não é versionado).

**Backup e restauração do SQLite**
Execute o backup com a API em execução (usa a API de backup do SQLite, sem
interromper o serviço): `python -m src.backup_db`. O arquivo é gravado em
`backups/stockflow_YYYYMMDD_HHMMSS.db` (diretório ignorado pelo Git/Docker).

Restauração segura (gera perda das escritas feitas após o snapshot):
1. Pare o serviço API no painel/Compose.
2. Copie o arquivo de backup para o volume de dados, preservando o banco
   atual como cópia de segurança:
   `docker compose run --rm --no-deps --user 10001:10001 -v "$PWD/backups:/backup" stockflow-api python -c "import shutil, os; os.replace('/app/storage/stockflow.db','/app/storage/stockflow.db.old') if os.path.exists('/app/storage/stockflow.db') else None; shutil.copy('/backup/stockflow_XXXXXXXX_XXXXXX.db','/app/storage/stockflow.db')"`
3. Inicie novamente a API e confirme `GET /health` e `GET /api/v1/metrics`.
4. Valide o banco restaurado: `python -c "import sqlite3; print(sqlite3.connect('/app/storage/stockflow.db').execute('PRAGMA integrity_check').fetchone())"`.

**Permissões**
O container roda com o usuário sem privilégios `app` (UID/GID `10001`). Ao
montar volumes locais ou restaurar arquivos, garanta que `/app/storage` e o
banco pertençam a `10001:10001` (e tenham escrita do dono), caso contrário a
API não conseguirá persistir previsões nem registrar execuções.
