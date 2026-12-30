# StockFlow

**Inteligência Preditiva & MLOps** — previsão do preço de fechamento de PETR4 para o próximo pregão, com pipeline de Machine Learning, API REST, dashboard de monitoramento e operação em produção.

| Recurso | Endereço |
| --- | --- |
| Dashboard | https://stockflow-dashboard.bsd5wo.easypanel.host/ |
| API | https://stockflow-api.bsd5wo.easypanel.host/ |
| Swagger | https://stockflow-api.bsd5wo.easypanel.host/docs |
| Healthcheck | https://stockflow-api.bsd5wo.easypanel.host/health |
| Repositório | https://github.com/rodrigosevero/stockflow |

> Projeto acadêmico para fins educacionais. **Não constitui recomendação de investimento.**

## Contextualização acadêmica

Trabalho de conclusão da **Fase 5 (Prova Substitutiva)** da Pós-graduação em Machine Learning Engineering da FIAP. O desafio propõe prever o fechamento de um ativo da B3 no próximo pregão e colocá-lo em produção com práticas de MLOps, cobrindo coleta, análise exploratória, engenharia de atributos, experimentação, avaliação independente, serialização, rastreamento, serviço e monitoramento operacional.

## Objetivo

Prever o preço de fechamento da **PETR4** (Petrobras PN) para o próximo pregão a partir do fechamento da sessão atual e de indicadores históricos calculados exclusivamente com informação disponível até o fim do pregão corrente, disponibilizando o modelo por API e dashboard com rastreabilidade e monitoramento.

## Aplicação em produção

- **Inferência**: modelo ARIMA(1,1,1) congelado (`models/production`), carregado pela API com validação de integridade SHA256.
- **API**: FastAPI expondo previsão, histórico, métricas e informações do modelo; persistência operacional em SQLite.
- **Dashboard**: Streamlit com quatro páginas (Visão geral, Monitoramento, Experimentos e MLOps) consumindo exclusivamente a API.
- **Operação**: atualização diária executada por agendamento **externo** (EasyPanel), que coleta fechamentos, concilia previsões, incorpora observações ao estado ARIMA sem reajustar parâmetros e gera a previsão válida quando aplicável.

## Arquitetura da solução

```mermaid
flowchart LR
    YF[Yahoo Finance] -->|coleta diária| COL[Coleta<br/>src/collect.py]
    COL --> PREP[Preparação<br/>atributos + divisão temporal]
    PREP --> TRAIN[Treinamento e comparação<br/>Naive, ARIMA, XGBoost]
    TRAIN --> EVAL[Avaliação<br/>validação 70/15/15 + teste independente]
    EVAL --> MLF[MLflow<br/>experimento stockflow-petr4]
    EVAL --> ART[Modelo serializado<br/>models/evaluation e production]
    ART --> API[FastAPI<br/>api/main.py]
    API --> SQL[(SQLite operacional<br/>previsões, mercado, execuções)]
    SQL --> API
    API --> DASH[Streamlit<br/>dashboard/]
    SCHED[Atualização agendada<br/>src/daily_update.py] -->|agendamento externo| SQL
    SCHED -->|consulta incremental| YF
    SCHED --> API
    DOCKER[Docker Compose<br/>imagem única] -.empacota.-> API
    DOCKER -.empacota.-> DASH
    EP[EasyPanel] -->|hospeda containers e agenda| DOCKER
```

## Tecnologias utilizadas

Python 3.14 · pandas · NumPy · yfinance · statsmodels (ARIMA) · XGBoost · scikit-learn · joblib · MLflow · FastAPI · Uvicorn · Pydantic · SQLite (sqlite3 nativo) · Streamlit · Plotly · matplotlib · pandas-market-calendars (calendário B3) · Docker Compose · EasyPanel.

- `requirements.txt` — ambiente completo de desenvolvimento e reprodução científica.
- `requirements-runtime.txt` — apenas execução (API, dashboard, inferência e atualização diária), sem MLflow, XGBoost, matplotlib e ferramentas de treino.

## Fonte e preparação dos dados

- Fonte: Yahoo Finance (`yfinance`), ticker `PETR4.SA`, período padrão de 5 anos, intervalo diário, `auto_adjust=False`.
- Colunas preservadas: `Date, Open, High, Low, Close, Adj Close, Volume`; **Close** é o preço nominal de fechamento.
- 1247 pregões coletados (2021-12-23 a 2026-12-22), sem valores ausentes, duplicidades ou preços inválidos. O pregão corrente é descartado se ainda estiver em aberto (fuso `America/Sao_Paulo`).
- Validações: ordenação cronológica, ausência de duplicidade, ausência de valores nulos, preços estritamente positivos; **sem preenchimento artificial** de lacunas.
- O CSV bruto (`data/raw/PETR4.SA.csv`) **não é versionado**; as datas originais de treinamento são preservadas em `models/production/training_dates.csv`.

## Análise exploratória

Restrita ao período de treinamento (para não contaminar a avaliação):

- Close: média R$ 33,10 · mediana R$ 33,57 · mínimo R$ 21,47 · máximo R$ 42,90 · desvio R$ 4,86.
- Retornos diários: média 0,025% · desvio 2,24% · mínimo −12,88% · máximo +7,99% · assimetria −1,08 · 51,5% positivos.
- `Adj Close` difere de `Close` em todo o período (observação do dado de origem; não foi atribuída causa e `Adj Close` não é usado como atributo).
- Anomalias apenas sinalizadas (retornos acima de 10% em módulo, volume acima de 5× a mediana, |z| > 3), **sem remoção automática**.

![Histórico de fechamento com médias móveis](reports/figures/close_history.png)
![Distribuição dos retornos diários](reports/figures/returns_distribution.png)
![Volume negociado](reports/figures/volume.png)

## Engenharia de atributos

13 atributos calculados apenas com informação passada (`rolling` sem centralização, sem normalização e sem arredondamento):

`Close`, `Volume`, `lag_1`, `lag_2`, `lag_3`, `lag_5`, `sma_5`, `sma_10`, `sma_20`, `return_1d`, `volatility_5`, `volatility_20`, `daily_range` (`High − Low`).

- Alvo: `target = Close.shift(-1)` e `target_date` = data do pregão seguinte.
- Nenhum atributo usa `Adj Close`.
- Linhas sem histórico suficiente (20 iniciais) ou sem alvo (1 final) são removidas: 1247 → **1226 amostras supervisionadas**.
- A última linha válida (data 2026-12-22) é preservada separadamente para inferência, mesmo sem alvo.

## Estratégia de separação temporal

Divisão cronológica sem embaralhamento (~70% / 15% / 15%) com descarte de fronteira para impedir vazamento temporal: a `target_date` de cada conjunto é sempre estritamente anterior à primeira `Date` do conjunto seguinte.

| Conjunto | Linhas | Período (`Date`) | Última `target_date` |
| --- | --- | --- | --- |
| Treinamento | 857 | 2022-01-24 a 2025-07-01 | 2025-07-02 |
| Validação | 182 | 2025-07-03 a 2026-03-24 | 2026-03-25 |
| Teste | 185 | 2026-03-26 a 2026-12-21 | 2026-12-22 |

## Modelos avaliados

- **Naive (baseline)**: previsão = último fechamento conhecido; serve de piso de comparação e evidencia o ganho real dos modelos.
- **ARIMA (statsmodels)**: ordens (1,1,0), (0,1,1) e (1,1,1), ajustadas na série cronológica de `Close`, com previsão **walk-forward de um passo** (sem reajuste de parâmetros a cada dia).
- **XGBoost Regressor**: prevê a diferença `target − Close` e o preço é reconstruído (`Close + delta`); configuração inicial `n_estimators=200`, `max_depth=3`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `objective=reg:squarederror`, `random_state=42`, `n_jobs=2`. Sem busca de hiperparâmetros.

**Walk-forward de um passo**: para cada data `t` a previsão de `t+1` usa apenas fechamentos conhecidos até `t`, incluindo o fechamento real da fronteira; o estado é atualizado com observações reais, sem previsão recursiva de 182 passos.

## Critérios de seleção

- Métricas calculadas sobre **preços reconstruídos** em reais: MAE, RMSE e MAPE.
- **Acurácia direcional**: compara o sinal de `previsão − fechamento atual` com o sinal de `alvo − fechamento atual`; exclui apenas movimentos reais iguais a zero e conta previsão de movimento zero como erro. O Naive é **N/A** (não prevê movimento).
- Seleção pelo **menor MAE**, com desempate por RMSE, sem favorecer nenhum modelo.
- **MAPE não é acurácia**: indica o erro percentual médio absoluto, não o percentual de acertos.

## Resultados da validação

182 observações de validação (`reports/validation_metrics.csv`):

| Modelo | MAE (R$) | RMSE (R$) | MAPE (%) | Direcional (%) | Ganho vs Naive (%) | Empates |
| --- | --- | --- | --- | --- | --- | --- |
| **ARIMA(1,1,1)** | **0,3530** | **0,5035** | 1,0287 | 55,00 | **+0,68** | 0 |
| ARIMA(0,1,1) | 0,3546 | 0,5040 | 1,0332 | 57,78 | +0,21 | 0 |
| ARIMA(1,1,0) | 0,3547 | 0,5040 | 1,0334 | 57,78 | +0,19 | 2 |
| Naive | 0,3554 | 0,5049 | 1,0350 | N/A | 0,00 | 180 |
| XGBoost | 0,3580 | 0,5091 | 1,0431 | 57,78 | −0,74 | 0 |

**Por que ARIMA(1,1,1)?** Foi o menor MAE na validação (0,3530), escolhido objetivamente antes de qualquer contato com o conjunto de teste. A ordem também tem o menor RMSE (0,5035). O XGBoost ficou ligeiramente atrás do baseline nesta janela temporal, o que reforça a dificuldade de superar o Naive em séries de preço.

![Validação — preço real vs previsto](reports/figures/validation_predictions.png)
![Comparação de MAE e RMSE](reports/figures/model_comparison.png)

## Resultados do teste independente

Após congelar o ARIMA(1,1,1), os parâmetros foram reajustados apenas com o histórico anterior ao início do teste (1061 fechamentos até 2026-03-25) e avaliados nas 185 observações seguintes, sem reajuste durante o teste (`reports/test_metrics.csv`):

| Modelo | MAE (R$) | RMSE (R$) | MAPE (%) | Direcional (%) | Ganho vs Naive (%) |
| --- | --- | --- | --- | --- | --- |
| ARIMA(1,1,1) | 0,7634 | 1,0270 | 1,6636 | 51,09 | +0,11 |
| Naive | 0,7643 | 1,0308 | 1,6669 | N/A | 0,00 |

![Teste independente — preço real vs previsto](reports/figures/test_predictions.png)
![Teste — erros de previsão](reports/figures/test_errors.png)

**Diferença entre validação e teste**: a validação compara cinco candidatos e escolhe o modelo; o teste é usado uma única vez, para medir o modelo já congelado em um período posterior nunca observado. **Modelo de avaliação** (ajustado antes do teste) e **modelo de produção** (reajustado com todo o histórico operacional até 2026-12-22) são artefatos distintos — as métricas do teste pertencem apenas ao modelo de avaliação e não são reapresentadas como desempenho do modelo posteriormente reajustado.

## Interpretação e limitações

- O erro absoluto aumentou no teste (MAE 0,3530 → 0,7634), indicando que o período posterior foi mais difícil de prever, como esperado em séries financeiras voláteis.
- A vantagem sobre o Naive é **marginal** (≈0,68% de MAE na validação e ≈0,11% no teste). Não há alegação de superioridade estatística comprovada.
- A acurácia direcional próxima de 50% no teste é consistente com a baixa previsibilidade de preços.
- O projeto **não** evidencia rentabilidade financeira: não considera custos, impostos, liquidez nem execução de ordens.
- O escopo é educacional, com modelo univariado linear e um único ativo.

## Estratégia de MLOps

- **Pacote completo de experimentação** (coleta, atributos, treino, avaliação) separado do **runtime** mínimo de produção.
- Modelo congelado e versionado por hash SHA256, com metadados de treinamento (período, amostras, commit, hash do dataset).
- Persistência operacional isolada do MLflow, com idempotência por `ticker + model_sha256 + reference_date + horizon`.
- Avaliação operacional **apenas sobre previsões legítimas e conciliadas**; previsões retroativas são classificadas e excluídas das métricas.
- Atualização do estado ARIMA em memória, sem reajuste de parâmetros e sem alterar o artefato original.

## Versionamento com MLflow

Experimento local `stockflow-petr4` (SQLite `mlflow.db` + artefatos em `mlartifacts/`, ambos fora do Git e não expostos publicamente). Três runs registradas:

1. `validation_selection` — métricas de validação dos cinco candidatos, modelo selecionado e artefatos da validação.
2. `final_test_evaluation` — métricas do teste independente, gráficos e artefato de avaliação (modelo ajustado antes do teste).
3. `production_training` — modelo de produção (1.0.0), metadados e parâmetros de treinamento.

O dashboard e a API **não dependem** de um servidor MLflow ativo. Para inspeção local:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

## Serialização dos modelos

```
models/
  production/   model.joblib, metadata.json, training_dates.csv  (versão 1.0.0)
  evaluation/   model.joblib, metadata.json                      (versão 1.0.0-eval)
```

- **Produção**: ARIMA(1,1,1) ajustado com 1247 fechamentos (2021-12-23 a 2026-12-22), último fechamento R$ 40,80. `model_sha256`: `5d86e1d30cbd0bffdc2559d6d73673ecbc4f3df3f81301791fb9eea5a3bbec2c`.
- **Avaliação**: ARIMA(1,1,1) ajustado com 1061 fechamentos anteriores ao teste (até 2026-03-25). `model_sha256`: `26e81da8aea4226a1052c09bca8dd03300af21c445c07b659fd8e99e1fdba3df`.
- `metadata.json` contém nome, versão, ticker, ordem, período e amostras de treinamento, último fechamento, horizonte, data de treino (UTC), versões de bibliotecas, commit Git, hash do dataset, hash do modelo e `mlflow_run_id`.
- A integridade é validada no carregamento (`src/predict.py` e `api/services.py`): hash divergente impede a inicialização do serviço.

## API e exemplos de requisição

Inicialização local: `python -m uvicorn api.main:app --host 127.0.0.1 --port 8000` (Swagger em `/docs`, ReDoc em `/redoc`).

| Método | Rota | Descrição |
| --- | --- | --- |
| GET | `/` | Identificação, versão e links da documentação |
| GET | `/health` | Disponibilidade do modelo e do banco (503 se indisponível) |
| GET | `/api/v1/model` | Informações públicas do modelo em produção |
| POST | `/api/v1/predict` | Gera e persiste a previsão do próximo pregão (idempotente) |
| GET | `/api/v1/predictions` | Histórico em ordem decrescente (`limit` 1–100, `offset`, `status`) |
| GET | `/api/v1/predictions/latest` | Última previsão registrada (404 se vazia) |
| GET | `/api/v1/metrics` | Métricas e monitoramento operacionais |
| GET | `/api/v1/market/history` | Série de fechamentos consolidados (`start`, `end`) |
| GET | `/api/v1/updates` | Últimas execuções da atualização diária |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"ticker": "PETR4.SA", "horizon": 1}'
```

- Entrada validada por Pydantic: apenas `PETR4.SA`, horizonte `1` e campos conhecidos (extras → 422).
- Resposta inclui `id`, `reference_date` (última observação usada), `reference_close`, `predicted_close`, `predicted_change_pct`, `prediction_interval` (95%), `horizon`, `currency`, `status` e `created_at`.
- `target_date` permanece `null` até existir fechamento real correspondente — nunca é estimado somando dias corridos (o pregão alvo segue o calendário B3).
- Requisições repetidas para a mesma referência retornam o registro existente (não duplicam nem alteram). Se o histórico operacional estiver desatualizado, o POST retorna 503 e orienta executar a atualização diária.
- Persistência: SQLite operacional (`STOCKFLOW_DB_PATH`, padrão `data/stockflow.db`), compatível com banco vazio (tabelas criadas de forma idempotente).

## Monitoramento operacional

`GET /api/v1/metrics` calcula indicadores **exclusivamente sobre previsões operacionais legítimas e avaliadas** (nunca mistura resultados acadêmicos com produção):

- Contadores: `total_predictions`, `pending_predictions`, `evaluated_predictions`, `excluded_predictions`.
- Desempenho: `mae`, `rmse`, `mape`, `directional_accuracy`, `baseline_mae` (Naive = `reference_close`), `improvement_vs_naive_pct`, `rolling_mae_20`, `interval_coverage_pct`.
- Estado: `latest_market_date`, `last_successful_update`, `data_status` (`ok`, `stale`, `empty`) e `monitoring_status`.
- **Conciliação**: cada previsão pendente recebe a data do próximo pregão (calendário B3), o `actual_close` observado, `absolute_error`, `percentage_error`, `evaluated_at` e `status=evaluated`.
- **Previsões retroativas** (registradas após o fechamento do pregão alvo) recebem `status=excluded` e `exclusion_reason=retroactive`, permanecem auditáveis e ficam fora das métricas e gráficos operacionais.
- **Janela móvel**: `rolling_mae_20` exige 20 avaliações válidas; antes disso permanece `null` e o dashboard mostra o progresso (“N de 20 avaliações”).
- **`monitoring_status`**: `insufficient_data` (< 20 avaliações), `normal` (MAE móvel até 30% acima do MAE de referência do teste, R$ 0,7634) ou `attention` (acima). Trata-se de **heurística operacional inicial**, não de prova estatística de drift; o limiar é configurável por ambiente.
- **Não existe retreinamento automático**, CI/CD ou pipeline de deploy implementado no repositório.

## Atualização incremental do ARIMA

- O artefato serializado **nunca é alterado**. Ao carregar, o serviço combina os fechamentos embutidos no modelo com os fechamentos operacionais posteriores ao `training_end` (tabela `market_history`, chave única `ticker + date`), em ordem cronológica, exatamente uma vez, e aplica o modelo ajustado (`apply`) sem reajustar parâmetros.
- Como o histórico é derivado da própria tabela deduplicada, reexecuções não duplicam observações.
- A API e o comando diário usam a mesma lógica; após reinício do processo o estado é reconstruído a partir do banco.
- Nova previsão é gerada somente para o próximo pregão após a última observação válida. Pregão ainda em aberto não é incorporado; se o histórico estiver desatualizado, novas previsões operacionais são bloqueadas e sinalizadas.
- **Agendamento externo**: o comando `python -m src.daily_update` é executado por agendador externo (EasyPanel/cron). Não há scheduler interno.

## Execução local

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.collect          # coleta histórica (opcional; dados brutos não são versionados)
python -m src.features         # atributos + divisão temporal
python -m src.eda              # estatísticas e gráficos exploratórios
python -m src.train            # treino/comparação na validação
python -m src.finalize         # teste independente, serialização e MLflow
python -m src.daily_update     # atualização operacional (histórico, conciliação, previsão)

python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
python -m streamlit run dashboard/app.py      # http://127.0.0.1:8501
python -m src.predict                         # inferência direta pelo modelo de produção
python -m src.backup_db                       # snapshot do banco operacional em backups/
```

Variáveis opcionais em `.env` (ou ambiente): `STOCKFLOW_TICKER`, `STOCKFLOW_PERIOD`, `STOCKFLOW_INTERVAL`, `STOCKFLOW_TIMEZONE`, `STOCKFLOW_DB_PATH`, `STOCKFLOW_TEST_MAE_REFERENCE`, `STOCKFLOW_MAE_DRIFT_THRESHOLD`, `STOCKFLOW_ROLLING_EVAL_WINDOW`, `STOCKFLOW_API_URL`, `STOCKFLOW_API_DOCS_URL`, `STOCKFLOW_API_PORT`, `STOCKFLOW_DASHBOARD_PORT`.

## Execução com Docker

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f stockflow-api
docker compose exec stockflow-api python -m src.daily_update
docker compose down
```

- Imagem única (`python:3.14-slim`) para API e dashboard, usuário sem privilégios `app` (UID/GID `10001`), `requirements-runtime.txt`.
- Portas padrão publicadas em `127.0.0.1`: API `8000`, dashboard `8501` (sobrescreva com `STOCKFLOW_API_PORT` e `STOCKFLOW_DASHBOARD_PORT`).
- Volume `stockflow-storage` montado em `/app/storage` apenas na API (`STOCKFLOW_DB_PATH=/app/storage/stockflow.db`); o dashboard não acessa o banco.
- Healthchecks: API `GET /health`; dashboard `GET /_stcore/health`. O dashboard aguarda a API saudável.
- O serviço é tecnicamente saudável mesmo sem dados de mercado atualizados (`data_status=stale` apenas bloqueia novas previsões).

## Implantação no EasyPanel

Dois serviços a partir da mesma imagem/repositório:

**Serviço API**
- Comando: `python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1`
- Porta do container: `8000`; healthcheck HTTP `GET /health`.
- Variável: `STOCKFLOW_DB_PATH=/app/storage/stockflow.db`.
- Volume persistente em `/app/storage` (permissões do usuário `10001:10001`).

**Serviço Dashboard**
- Comando: `python -m streamlit run dashboard/app.py --server.address 0.0.0.0 --server.port 8501 --server.headless true`
- Porta do container: `8501`; healthcheck HTTP `GET /_stcore/health`.
- Variáveis: `STOCKFLOW_API_URL=http://<hostname-interno-da-api>:8000` (nunca `localhost` entre serviços) e `STOCKFLOW_API_DOCS_URL=https://<seu-dominio-da-api>/docs`.

**Operação**
- Atualização diária manual/agendada no serviço API: `python -m src.daily_update`.
- Backup consistente: `python -m src.backup_db` (API de backup do SQLite, sem parar o serviço; arquivo em `backups/stockflow_YYYYMMDD_HHMMSS.db`, com `integrity_check`, SHA256 e contagem de registros).
- Restauração segura: (1) pare a API; (2) copie o backup para o volume como `stockflow.db` preservando o anterior; (3) garanta dono `10001:10001`; (4) inicie a API e confirme `GET /health`, `GET /api/v1/metrics` e `PRAGMA integrity_check`.
- Diagnóstico: `docker compose ps`, `docker compose logs`, `GET /health`, `GET /api/v1/metrics`, `GET /api/v1/updates`.

## Estrutura do repositório

```
stockflow/
  api/                 FastAPI: main, schemas, services, database (SQLite)
  dashboard/           Streamlit: app, client HTTP, componentes, gráficos, views
  src/                 coleta, features, split, eda, train, evaluate, finalize,
                       predict, calendar_b3, market_history, reconcile, market_series,
                       daily_update, backup_db, config
  models/              production/ e evaluation/ (model.joblib, metadata.json, training_dates.csv)
  reports/             CSVs acadêmicos (validação e teste) e figures/ (7 PNGs)
  data/                raw/ e processed/ (gerados localmente, fora do Git)
  backups/             snapshots do banco operacional (fora do Git)
  .streamlit/          tema do dashboard
  Dockerfile, docker-compose.yml, .dockerignore
  requirements.txt, requirements-runtime.txt, .env.example, .gitignore
```

## Reprodutibilidade

**Execução com modelos já treinados** (rápido, sem internet): basta `pip install -r requirements-runtime.txt` (ou Docker) — os artefatos em `models/` e os resultados em `reports/` estão versionados. A série histórica de treinamento é reconstruída sem o CSV bruto a partir de `models/production/training_dates.csv` (1247 datas originais) associada aos fechamentos embutidos no `model.joblib`, com validação de contagem, ordem, unicidade, limites e correspondência com pregões do calendário B3. A atualização operacional (`daily_update`) usa a internet apenas para novos fechamentos desde o `training_end`.

**Reprodução do pipeline científico** (com internet e dados atualizados): execute na ordem `collect → features → eda → train → finalize`. O CSV bruto `data/raw/PETR4.SA.csv` **não está no Git** (dados derivados de terceiros e volumosos). A coleta de “5 anos” é dinâmica: em nova execução, a janela desliza e pode retornar conjunto diferente (inclusive um novo pregão em andamento é descartado, e feriados/eventos corporativos podem mudar `Adj Close`). Por isso, os resultados publicados aqui correspondem exclusivamente aos artefatos congelados em `reports/` e `models/`; não se espera reprodutibilidade bit a bit de uma nova coleta, mas sim do pipeline sobre os mesmos dados.

## Trabalhos futuros

- Modelos multivariados e atributos exógenos (macroeconomia, commodities, sentimento).
- Avaliação estatística da diferença contra o baseline (testes de significância, intervalos de confiança de erro).
- Estratégias de backtest financeiro com custos e liquidez.
- Recalibração periódica do ARIMA e monitoramento estatístico de drift (além da heurística atual).
- Ampliação de ativos e uso de calendário de feriados corporativos.
- Automação de deploy/CI e agendamento nativo.

## Autor

**Rodrigo Severo Ribeiro**
FIAP — Pós-graduação em Machine Learning Engineering
Projeto: Prova Substitutiva — Fase 5

Projeto acadêmico para fins educacionais. Não constitui recomendação de investimento.
