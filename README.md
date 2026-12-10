# Generic Entry Radar

[![CI](https://github.com/yashbo/generic-entry-radar/actions/workflows/ci.yml/badge.svg)](https://github.com/yashbo/generic-entry-radar/actions/workflows/ci.yml)

**Live demo: [generic-entry-radar.streamlit.app](https://generic-entry-radar.streamlit.app)**

[![Dashboard screenshot](docs/img/dashboard.png)](https://generic-entry-radar.streamlit.app)

**A dev + GenAI project:** a typed Python package with a FastAPI service, a Streamlit dashboard, Docker and CI, plus a fact-checked LLM explainer. It estimates when generic competition can enter for every NDA drug in the FDA Orange Book. Code computes every number, a swappable LLM provider (local Ollama by default, no API key) only writes the prose, and a guardrail rejects any answer that contains a date, patent number or code that is not in the source data. The guardrail is covered by a regression suite that runs in CI.

## Architecture

```mermaid
flowchart LR
    FDA[FDA Orange Book<br/>PIV list, CMS Part D] --> D[data layer<br/>orange_book, piv, partd]
    D --> E[entry.py<br/>entry-date estimates]
    D --> F[features.py<br/>point-in-time features]
    F --> M[attractiveness.py<br/>generic-likelihood model]
    E --> R[radar.py<br/>scored table + drug facts]
    M --> R
    R --> API[FastAPI service<br/>entry_radar.api]
    R --> UI[Streamlit dashboard<br/>app.py]
    R --> B[explain.build_brief<br/>facts to labelled sentences]
    B --> L[LLM provider<br/>Ollama / none / optional hosted]
    L --> G[grounding.py<br/>fact check + retry]
    G --> API
    G --> UI
```

| Layer | Where | Notes |
|---|---|---|
| Domain logic | `src/entry_radar/entry.py`, `orange_book.py`, `piv.py`, `partd.py` | Pure pandas, tested on a synthetic fixture |
| Scoring (small scikit-learn model) | `attractiveness.py`, `features.py`, `backtest.py` | Logistic regression on point-in-time features. See [docs/ml.md](docs/ml.md) |
| GenAI | `explain.py`, `grounding.py`, `explanations.py`, `llm/` | Brief builder, pluggable LLM providers, fact-check guardrail, pre-verified stored answers |
| API | `src/entry_radar/api/` | FastAPI, Pydantic schemas, OpenAPI docs at `/docs` |
| UI | `app.py`, `pages/` | Streamlit, reads the same `radar` module as the API |

## Quick start

```bash
pip install -r requirements-dev.txt && pip install -e . --no-deps
make api          # http://127.0.0.1:8000/docs
make ui           # Streamlit dashboard
make test         # lint-free, typed, pytest
```

The repo already contains the data the hosted app uses (Orange Book snapshot, Paragraph IV list, Part D spend, trained model and stored AI answers), so everything runs straight away. To refresh the Orange Book, see [Data setup](#data-setup).

### Docker

```bash
docker build -t entry-radar .
docker run -p 8000:8000 entry-radar api   # REST API
docker run -p 8501:8501 entry-radar       # Streamlit UI (default)
```

## REST API

| Method and path | Purpose |
|---|---|
| `GET /health` | Data size, whether the model and an LLM are available |
| `GET /drugs` | Paginated list. Filters: `status`, `q` (name search), `challenged`. Sort: `sort`, `limit`, `offset` |
| `GET /drugs/{appl_no}` | Full fact sheet and the deterministic brief for one NDA |
| `POST /drugs/{appl_no}/explain` | Fact-checked explanation. `?generate=true` calls the LLM if no verified stored answer exists |

```bash
curl 'localhost:8000/drugs?status=Protected&sort=p_generic&limit=3'
curl -X POST localhost:8000/drugs/201923/explain
```

Every explanation response says where the text came from (`stored`, `llm` or `brief`) and whether it `verified` against the data.

## What it computes (per NDA)
| Field | Meaning |
|---|---|
| `entry_all_listed` | Latest expiry of every listed patent and exclusivity. The conservative date. |
| `entry_with_carveout` | Same, but ignores method-of-use patents and indication-specific exclusivities, which a generic can often carve out of its label. |
| `main_barrier` | Which kind of protection expires last: compound, formulation, method-of-use or exclusivity. |
| `status` | Protected, Carve-out possible now, Open (no listed barrier, no generic), or Generic approved. |
| `p_generic` | Model estimate that a generic is approved within 2 years after protection ends (backtested AUC 0.80 on later drugs). |

**Limits.** The estimates ignore Paragraph IV litigation outcomes, settlements, 30-month stays, 180-day exclusivity and unlisted patents. Biologics are in the Purple Book, not here. A screening signal, not legal advice.

## Why the GenAI part is built this way

Small local models misread raw JSON, so the design is **code analyses, model writes**: `build_brief` computes the dates and groups the patents, the model rewrites the brief, and `grounding.py` rejects any answer with an unsupported date, number, patent or code, a wrong bottom-line date, or a patent under the wrong type. A failed check gets one retry, then the verified brief is shown instead. Answers pre-written for about 300 drugs are re-checked against current data every time they are served. Measured results and the failure analysis are in [docs/ml.md](docs/ml.md).

### How the explainer is tested

The fact-checker is the part most likely to break silently, so it has its own regression suite (`tests/regression/`, run with `pytest -m regression`). It needs no LLM, network or API key, so it runs on every PR in CI:

- **Replay:** every stored model answer (289) is re-checked against the current data and must still verify.
- **Mutation tests:** fake patent numbers, fake exclusivity codes, wrong dates and invented percentages are injected into each answer, and the checker must catch every one (500+ cases).
- **No loosening:** recorded evaluation runs are re-scored, and any answer the checker once rejected must still be rejected.

If someone weakens `grounding.py` or changes how briefs are built, CI fails. Unit tests for the checker and the providers (`test_grounding.py`, `test_llm.py`) run alongside it.

## LLM providers (no key needed)

The text generator is a small interface (`src/entry_radar/llm/`), chosen with `LLM_PROVIDER`. The brief builder, fact check, retry and fallback sit outside it, so every backend gets the same guardrails.

| `LLM_PROVIDER` | What it does | Needs |
|---|---|---|
| `ollama` (default) | Local model through [Ollama](https://ollama.com) | nothing but Ollama |
| `none` | No generation. Serves stored answers (re-verified on every request) or the deterministic brief | nothing |
| `anthropic`, `openai` | Optional hosted backends, off unless selected, never used in tests or CI | `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` |

Adding another backend is one class with `available()` and `stream()`.

## Deploy

```bash
docker compose up                    # API :8000 and dashboard :8501, no LLM, no keys
docker compose --profile llm up      # also starts a local Ollama
```

`render.yaml` is a free-tier [Render](https://render.com) Blueprint for the API (`LLM_PROVIDER=none`, no secrets). The dashboard is hosted on Streamlit Community Cloud.

## Data setup
1. Download **Orange Book Data Files (compressed)** in a browser from the [FDA site](https://www.fda.gov/drugs/drug-approvals-and-databases/orange-book-data-files) (scripted downloads are blocked) and save the zip into `data/`.
2. `python -m entry_radar.fetch_data` extracts it to `data/orange_book/`.
3. Optional LLM: install [Ollama](https://ollama.com) and `ollama pull llama3.2:3b`. `OLLAMA_MODEL` selects another model.
4. Optional extras: `python -m entry_radar.fetch_history` (backtest editions), `python -m entry_radar.fetch_partd` (Medicare spend), `python -m entry_radar.attractiveness` (retrain the model). Details in [docs/ml.md](docs/ml.md).

Configuration is by environment variable: `LLM_PROVIDER`, `RADAR_DATA_DIR`, `RADAR_ROOT`, `OLLAMA_HOST`, `OLLAMA_MODEL`, `OLLAMA_NUM_CTX`, `LOG_LEVEL`, `HOST`, `PORT`.

## Development

```bash
make lint   # ruff
make type   # mypy
make test   # pytest with coverage
```

CI (`.github/workflows/ci.yml`) runs all three on every PR, then a **regression suite for the GenAI guardrail** (`pytest -m regression`), then builds the Docker image and smoke-tests the API container. The regression suite needs no LLM or key. It replays the 289 stored model answers through the current fact checker, injects hallucinations (fake patent numbers, codes, dates, percentages) into each of them and requires every one to be caught, and checks the checker never starts accepting an answer it once rejected.

## Repository layout
```
src/entry_radar/   package: domain logic, model, GenAI, api/
app.py, pages/     Streamlit dashboard
tests/             pytest suite on a synthetic Orange Book fixture
data/              Orange Book snapshot, trained model, stored AI answers
docs/ml.md         backtest, model evaluation, explainer evaluation
```
