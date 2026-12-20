# ProspectIQ – Predictive Modeling & Explainable AI

Predictive lead-scoring and campaign-planning platform for historical bank marketing data. ProspectIQ combines a trained LightGBM classifier, an identical training/serving preprocessor, SHAP explanations, a FastAPI service and a Streamlit dashboard.

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![LightGBM](https://img.shields.io/badge/ML-LightGBM-green)](https://lightgbm.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)](https://streamlit.io/)

> Educational decision-support prototype, not a production bank system. Scores estimate subscription propensity on historical data; they do not authorize contact, determine credit eligibility or imply causal effects.

## Highlights

- Predict whether a prospect may subscribe to a term deposit using 19 pre-contact features.
- **Explainable AI:** top SHAP drivers, when the explainer is initialized.
- **What-if scenario analysis (new):** compare a baseline prospect against hypothetical contact channels, weekdays, months and contact counts. Report absolute score changes in percentage points; never treat them as causal effects.
- **Capacity-aware campaign ranking (new):** rank up to 500 prospects by unrounded score, choose the top K for human review, preserve input-row identity and provide downloadable ranked CSV.
- API schema validation, optional API-key protection for campaign planning/research, and in-process rate limits.
- Optional MongoDB usage logging, aggregate analytics and numeric drift monitoring.
- Optional RAG strategy research module, four-model MLflow experiment suite, and dbt/Airflow examples.

## Architecture

```mermaid
flowchart TD
    A[UCI historical data] --> B[Stratified split]
    B --> C[Fit preprocessing on training only]
    C --> D[Train LightGBM]
    D --> E[Tune threshold on validation]
    E --> F[Evaluate on held-out test]
    F --> G[Versioned model and preprocessor]
    G --> H[FastAPI inference]
    H --> I[Streamlit dashboard]
    H --> J[SHAP drivers]
    H --> K[What-if and capacity ranking]
    H --> L[Optional MongoDB monitoring]
```

## Packaged model and measured results

The ZIP contains freshly generated model and preprocessing artifacts; it does not depend on the upstream Git LFS pointers. `src/bootstrap.py` trains the packaged LightGBM model using the UCI Bank Marketing **bank-additional-full.csv** dataset. This is a single-model retraining, not a claim of reproducing all upstream experiments.

| Property | Value |
|---|---:|
| Dataset rows | 41,188 |
| Training / validation / test rows | 28,831 / 4,119 / 8,238 |
| Validation average precision (PR-AUC) | 0.5047 |
| Test average precision (PR-AUC) | 0.4939 |
| Test ROC-AUC | 0.8158 |
| Test F1 | 0.5252 |
| Test precision / recall | 0.4779 / 0.5830 |
| F1 decision threshold (validation only) | 0.23 |

The bootstrap drops post-call `duration` to avoid leakage, recodes `pdays=999`, fits preprocessing on training data only, and uses an unweighted LightGBM classifier. Validation is used for early stopping and threshold selection; test data is used for the reported evaluation. See [model metadata](models/best_model_metadata.json) for the actual run and dataset hash. These are random-split historical results, not temporal or real-world performance guarantees.

## Quick start

**Python 3.11 or 3.12**, terminal at the project root. No database, API key, raw data download or training step is required for basic inference with the included artifacts.

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In another terminal (activate the same environment), start the dashboard:

```bash
python -m streamlit run app.py
```

| Service | Local address |
|---|---|
| Dashboard | http://localhost:8501 |
| API documentation / Swagger | http://localhost:8000/docs |
| Component readiness | http://localhost:8000/ready |
| Model metadata | http://localhost:8000/model-info |

The UI uses `BACKEND_URL` from the environment or Streamlit secrets; the default is localhost. No upstream hosted service is contacted.

### Docker

Copy `.env.example` to `.env`, then run:

```bash
docker compose up --build
```

The API and dashboard are the default services. The optional MLflow container is enabled with `docker compose --profile experiments up --build`. Docker images use the core requirements; optional RAG dependencies need a separate installation/build.

## API endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | / | Liveness and model details |
| GET | /ready | Model, explainer, RAG and DB readiness |
| GET | /model-info | Model metadata |
| POST | /predict | Single prediction with optional SHAP drivers |
| POST | /batch-predict | Batch predictions (up to 500) |
| POST | /what-if | Compare baseline and hypothetical scenario |
| POST | /prioritize | Capacity-constrained lead ranking |
| POST | /research | Optional RAG strategy assistant |
| GET | /analytics | Aggregate usage analytics |
| GET | /drift | Numeric feature mean-shift monitoring |

Try the new features in Swagger or the dashboard. The complete input schema is included in OpenAPI; examples are provided in [examples](examples/).

```bash
curl -X POST http://localhost:8000/what-if \
  -H "Content-Type: application/json" \
  --data-binary @examples/what_if.json

curl -X POST http://localhost:8000/prioritize \
  -H "Content-Type: application/json" \
  --data-binary @examples/prioritize.json
```

When `API_KEY` is configured, add an `X-API-Key` header for the planning and research endpoints.

## Retraining and experiments

Reproduce the bundled single-model artifact:

```bash
python -m src.bootstrap
```

The command fetches the UCI data if absent, preprocesses it, trains LightGBM, tunes a threshold on validation and writes new local artifacts. Raw data is intentionally excluded from the repository.

The inherited multi-model experiment pipeline remains available separately:

```bash
python -m pip install -r requirements-training.txt
python -m src.bootstrap
python -m src.data_processing
python -m src.train
python -m src.evaluate
```

This pipeline uses its own original SMOTE/class-weight configuration and MLflow tracking; retraining changes the shipped artifacts/results. The notebooks are provided as exploratory templates with old outputs cleared. Run them yourself before interpreting results.

## Optional strategy assistant and monitoring

```bash
python -m pip install -r requirements-rag.txt
```

Set your own `OPENAI_API_KEY` securely in `.env` and run `python -m src.rag.indexer` to build the index from the local example knowledge-base documents; then restart the API. The third-party prebuilt index was removed to prevent stale branding and external paths. RAG is disabled without an API key, and its answers require independent review. Optional MongoDB logging is disabled unless you configure `MONGO_URL`. Do not submit real personal or confidential data to this demo.

## Project layout

```text
ProspectIQ/
├── api/                       # FastAPI routes, schema validation and security
├── app.py                     # API-backed Streamlit dashboard
├── app/                       # Shared labels and legacy standalone demo
├── src/                       # Preprocessing, bootstrap, train/evaluate, RAG
├── models/                    # Trained model, preprocessor and metadata
├── examples/                  # Example request bodies
├── config/                    # Training and service configuration
├── docs/                      # Architecture and example knowledge-base
├── notebooks/                 # Exploratory analysis templates
├── tests/                     # Unit and API integration tests
├── prospectiq_dbt/            # Optional dbt/BigQuery examples
├── airflow/                   # Optional orchestration example
├── Dockerfile
└── docker-compose.yml
```

## Tests

```bash
python -m pytest tests -q
```

API tests use the bundled real model, with no cloud services required. Raw-data tests skip on a clean checkout; run `src.bootstrap` to make the raw dataset available. The processed-test-data experiment needs the full processing pipeline. GitHub Actions runs core tests and focused lint checks; audit is informational.

## Limitations

- Training data represents a Portuguese bank's 2008–2010 campaigns. No current-period validation, calibrated probabilities, fairness audit, external validation or production performance testing is claimed.
- SHAP values describe contributions to model outputs; scenario deltas are associations from the trained model, not causal effects. Scores and ranks are intended only for human-reviewed demonstration.
- Public API deployment requires additional authentication, secure logging, privacy review and dependency review. The in-memory limiter is single-process.
- Optional RAG/BigQuery/MLflow/cloud services were not verified with external credentials.

## Attribution and redistribution

ProspectIQ adapts [FinSight AI by Nika Ergemlidze](https://github.com/nikaergemlidze1/finsight-ai). See [UPSTREAM.md](UPSTREAM.md) for the exact source snapshot and modifications. The supplied source archive has no license file; verify the upstream rights or obtain permission before redistributing it publicly. Do not represent upstream work as original.

**Dataset:** Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5K306](https://doi.org/10.24432/C5K306). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original paper: [10.1016/j.dss.2014.03.001](https://doi.org/10.1016/j.dss.2014.03.001). The packaged model uses a transformed subset of the supplied dataset columns.
