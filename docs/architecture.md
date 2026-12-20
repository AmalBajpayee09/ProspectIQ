# ProspectIQ architecture

## Offline

The shipped baseline is the `src.bootstrap` LightGBM recipe. It downloads the historical UCI data if necessary, removes post-call duration, recodes the days-since-contact sentinel, performs a stratified 70/10/20 split, fits a ColumnTransformer on training data only, and trains unweighted LightGBM. Early stopping and F1 threshold tuning use validation. Held-out metrics, the dataset checksum and model configuration are written to metadata. Optional `src.data_processing` and `src.train` provide the inherited multi-model MLflow experiment path, with a different imbalance-handling recipe.

## Serving

`api.main` loads the local model, preprocessor and metadata on startup. SHAP and optional RAG initialize in a background thread; `/ready` reports their state. The `CustomerInput` Pydantic schema restricts categories and numerical ranges. Both the training and inference paths apply the sentinel conversion and identical fitted preprocessing.

The main `app.py` Streamlit dashboard calls the configured FastAPI backend (localhost by default). The API computes scores and returns binary threshold decisions, tiers and optionally SHAP drivers. All decision recommendations are for human review only.

## Added planning features

- `POST /what-if`: accept a validated baseline and limited changes to campaign-related features, score both profiles in a single batch, return baseline/scenario scores and delta in percentage points.
- `POST /prioritize`: accept up to 500 validated profiles and a capacity no greater than batch size; score once, sort by unrounded probability with stable tie handling, mark the top K and include original zero-based input indices. The dashboard displays and exports the ranked CSV.

Both features reuse the existing model; there is no causal model, budget optimization guarantee or new training at inference time.

## Optional integrations

MongoDB logging and analytics are disabled when the connection string is unset. Drift compares numeric request distributions against training scaler statistics; it is not a measured change in model accuracy. RAG requires separate dependencies, an API key and a rebuilt local index. Airflow and dbt are examples requiring externally configured BigQuery data and credentials. None of these optional services is required for local prediction.
