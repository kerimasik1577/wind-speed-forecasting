# Wind Power Forecasting

**Forecast the next four-second wind-power reading in megawatts (MW).** A notebook experiment is now a reproducible time-series pipeline with XGBoost, a persistence comparator, experiment tracking, an inference API, and a Streamlit demo.

[Quickstart](#quickstart) · [Demo screenshots](#demo-screenshots) · [Benchmark](#benchmark) · [Architecture](#architecture) · [Training](#training-and-model-registry) · [API](#api-and-monitoring)

> **Target correction:** The repository URL retains its historical name, `wind-speed-forecasting`. The [official data](https://doi.org/10.5281/zenodo.4656032) measure electrical power, not wind speed. The original notebook and plots are preserved as historical artifacts.

## Quickstart

With Docker and its Compose plugin installed, run from the repository root:

```bash
make docker-up
```

| Service | Local address |
|---|---|
| Streamlit forecast demo | [localhost:8501](http://localhost:8501) |
| FastAPI documentation | [localhost:8000/docs](http://localhost:8000/docs) |
| MLflow experiments and model registry | [localhost:5000](http://localhost:5000) |

Submit the synthetic history in Streamlit to see the forecast, latest-reading comparator and feature contributions. The service can use persistence immediately, without the archive or an XGBoost artifact. Run `make docker-down` to stop the stack. Binding is local-only; the API and UI run as non-root users, and neither image includes the data.

## Demo screenshots

Captured from the running Streamlit app with synthetic inputs and the optional trained XGBoost model. The default service uses persistence unless a different model is selected.

**Single forecast and feature contributions**

![Streamlit showing a four-second forecast in MW, the persistence comparator, a time-series chart, and signed feature contributions](images/streamlit-single-forecast.webp)

<details>
<summary>Batch CSV forecast and export</summary>

![Streamlit showing three successful CSV forecasts, the persistence comparator, and the Download forecasts button](images/streamlit-batch-forecast.webp)

</details>

## Benchmark

**Persistence won on validation and stayed ahead on the untouched test period.** It remains the default. Both models were evaluated on the same 1,479,425 held-out four-second targets.

| Model | Validation RMSE (MW) | Validation MAE (MW) | Test RMSE (MW) | Test MAE (MW) |
|---|---:|---:|---:|---:|
| Persistence (last reading) | 0.5053 | 0.1382 | 0.4400 | 0.1226 |
| XGBoost | 0.5175 | 0.2457 | 0.4626 | 0.2230 |

The full run used 5,177,986 training, 739,712 validation and 1,479,425 test targets, with 500 XGBoost boosting rounds selected. [Full metrics and split details](reports/benchmark-four-second.json).

### Historical notebook results

The archived notebook shows four-second persistence at **0.44 MW RMSE / 0.12 MW MAE** and XGBoost at **0.46 / 0.22 MW**. Those saved outputs used the last 20% for both early stopping and final scoring. The current pipeline sets aside a separate chronological validation block; the last 20% is evaluated only once fitting and selection are complete.

Prophet was an experiment on **hourly average power**, not the next four-second reading. The optional hourly script compares it only with one-hour persistence on the same hourly timestamps. On 1,644 complete held-out hours, Prophet scored **34.10 MW RMSE**, versus **10.19 MW** for one-hour persistence. [Hourly metrics](reports/benchmark-hourly.json). These results are not comparable with the four-second table.

## Architecture

```mermaid
flowchart LR
  Z["Monash / AEMO archive"] --> C["Checksum + TSF validation"]
  C --> F["Causal features and chronological splits"]
  F --> T["Train XGBoost; choose on validation"]
  T --> E["Held-out comparison vs persistence"]
  T --> M["MLflow metrics / model registry"]
  T --> R["Training-only drift reference"]
  M -. "Opt-in registry model" .-> A["FastAPI"]
  P["Persistence fallback"] --> A
  S["Streamlit"] <-->|"HTTP + signed contributions"| A
  A --> D["Completed input histograms"]
  R --> D
  D --> Q["PSI /monitor"]
```

### Project tree

```text
config/config.yaml      Data paths, model settings and tracking
data/raw/               Downloaded source archive (ignored)
models/                 Tracked drift reference and generated model bundles
src/
  data_ingestion.py     Checksum and archive validation
  preprocessing.py      Features shared by training and serving
  train.py              Chronological model fit and artifact export
  evaluate.py           Four-second metrics and plots
  evaluate_hourly.py    Optional hourly Prophet comparison
  predict.py           Single-window inference
  tracking.py          Experiment tracking and model registry
  validation.py        Forecast input contract
  monitoring.py        Aggregate input drift
api/main.py             FastAPI prediction service
app/streamlit_app.py     Streamlit form, CSV and explanation charts
tests/                  Pipeline, API and registry regression tests
reports/                Reproducible benchmark summaries
Dockerfile.api          API image
Dockerfile.ui           UI image
docker-compose.yml      Local API, UI and MLflow stack
.github/workflows/ci.yml  CI tests and Docker smoke checks
```

| Path | Purpose |
|---|---|
| [config/config.yaml](config/config.yaml) | Archive, forecast contract, chronology, XGBoost, tracking, and drift settings |
| [src/data_ingestion.py](src/data_ingestion.py), [src/validation.py](src/validation.py) | Data validation and archive loader |
| [src/preprocessing.py](src/preprocessing.py), [src/train.py](src/train.py), [src/evaluate.py](src/evaluate.py) | Shared causal features, model fit, and matched evaluation |
| [src/predict.py](src/predict.py), [src/tracking.py](src/tracking.py), [src/monitoring.py](src/monitoring.py) | Inference, registry, and aggregate drift monitoring |
| [api/main.py](api/main.py), [app/streamlit_app.py](app/streamlit_app.py) | FastAPI and Streamlit |
| [models/reference_stats.json](models/reference_stats.json), [tests/](tests/), [CI](.github/workflows/ci.yml) | Tracked training reference, regression tests, and Compose smoke checks |

## Dataset and time semantics

The checksum-pinned [Monash archive](https://zenodo.org/records/4656032) contains **7,397,147 four-second observations** sourced from the Australian Energy Market Operator (AEMO). The checked archive spans **−1.5 to 129.3 MW**, with no missing observations; negative readings are retained. The source stores a timezone-naive start stamp, `2019-08-01 00-00-03`. The application treats the source clock as UTC for reproducibility; that convention does not establish the plant's local timezone.

The model uses hour sine/cosine, month, lags at 1/2/6/24 samples, and the notebook's five trailing statistics. For target time *t*, every numerical observation used is strictly before *t*. Persistence forecasts the last known reading. Both models receive the same real history at each origin, so scores describe rolling one-step forecasts, not multi-step or day-ahead performance.

XGBoost keeps the notebook's depth 5, learning rate 0.03, row and column sampling 0.8, up to 500 boosting rounds and 30-round early stopping. Training uses a 70/10/20 chronological train/validation/test split after the feature warm-up. On the validation set, XGBoost must beat persistence on **both** RMSE and MAE to become the default candidate. Test results do not select the service model.

## Training and model registry

From the repository root with Python 3.12:

```bash
make setup
make data
.venv/bin/python -m src.train
.venv/bin/python -m src.evaluate
.venv/bin/python -m pytest
make lint
```

The download stores the archive in `data/raw/`; neither raw data nor local generated models are committed. Full training takes longer than CI's synthetic tests. To test the pipeline locally without a full fit, run `.venv/bin/python -m src.train --max-rows 20000 --no-tracking`; its separate artifact is never automatically selected or registered.

The full run writes a unified XGBoost bundle under `models/generated/` and matched error metrics, forecast/error plots, feature importance and reference statistics under `reports/generated/training/`. MLflow logs training and evaluation commands to SQLite under `mlruns/` by default and registers a portable fitted model; it does not log full input histories.

```bash
# Optional: track a full fit in the running Compose registry instead.
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 make train
# Opt in to serving the newest compatible registered XGBoost model.
MODEL_SOURCE=mlflow make docker-up

# Run an independent hourly comparison, after make data:
.venv/bin/python -m pip install -r requirements-notebook.txt
.venv/bin/python -m src.evaluate_hourly
```

Without Docker, start the service with `.venv/bin/python -m uvicorn api.main:app` and the UI in another terminal with `.venv/bin/python -m streamlit run app/streamlit_app.py`. Defaults favor the validation-selected model if its trusted bundle is present, otherwise persistence. `MODEL_SOURCE=persistence` disables model loading; `MODEL_SOURCE=xgboost` forces a local trained bundle; `MODEL_SOURCE=mlflow` opts into the latest compatible registered XGBoost model with fallback to local selection. `MODEL_BUNDLE` selects an explicit trusted artifact for direct API launches. Restart to change models. Never deserialize an untrusted joblib or MLflow model.

## API and monitoring

| Endpoint | Use |
|---|---|
| `GET /health` | Report readiness and active model |
| `POST /predict` | Forecast one window with optional explanation |
| `POST /predict-batch` | Forecast up to 256 independent windows in input order |
| `GET /monitor` | Read aggregate input drift after the sample floor |

Each request supplies the **last** observation timestamp in ISO-8601 UTC, plus exactly 30 finite MW readings from oldest to newest, sampled four seconds apart. The API cannot verify spacing inside an untimestamped history; provide a continuous window. The forecast timestamp is four seconds after the supplied timestamp. Batch requests use `{"forecasts": [...]}`. The service rejects invalid input without treating historical archive extrema as physical bounds. Its technical numeric guard is ±100,000 MW.

```bash
python -c 'import json; print(json.dumps({"timestamp": "2020-01-01T00:00:03Z", "history_mw": [30.5] * 30}))' \
  | curl -fsS http://localhost:8000/predict -H 'Content-Type: application/json' --data-binary @-
```

Native XGBoost TreeSHAP shows the strongest signed contributions in **MW**, relative to its expected prediction; the displayed subset need not sum to the full forecast. The persistence explanation simply attributes the forecast to the latest reading.

The monitor computes Population Stability Index (PSI) for the latest MW observation and its change since the previous observation. Reference bins are fixed from training only. It stores only histograms from completed five-minute windows with at least 20 accepted forecast windows, reports per-feature PSI after 50 windows across eligible windows, and considers at most 100 recent windows. It does not store histories, timestamps supplied by callers or individual forecasts. It measures input drift, not actual forecast error. Use a single serving worker with this file-based monitor; deployments with multiple replicas need shared aggregation.

## Limits and attribution

This is a forecasting portfolio project, not a grid-control or dispatch system. Metrics describe one historical series; they do not establish transferability, decision value, or expected accuracy on live telemetry. Add authentication, TLS, input-rate limits, durable storage and operational alerting before a non-local deployment.

**Data:** Godahewa, R., Bergmeir, C., Webb, G., Abolghasemi, M., Hyndman, R., & Montero-Manso, P. *Wind Power Dataset (4 Seconds Observations)*. [Zenodo 4656032](https://doi.org/10.5281/zenodo.4656032), sourced from AEMO.
