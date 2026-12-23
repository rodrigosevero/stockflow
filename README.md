# StockFlow

Projeto acadêmico de Machine Learning Engineering (FIAP — Pós-graduação, Fase 5).

**Objetivo:** prever o preço de fechamento da PETR4 no próximo pregão e
disponibilizar o modelo em produção utilizando práticas de MLOps.

## Escopo atual (Fase F1)

- Estrutura de projeto e ambiente virtual.
- Configuração central (`src/config.py`).
- Coleta do histórico diário de preços via `yfinance` (`src/collect.py`),
  gerando `data/raw/PETR4.SA.csv`.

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
