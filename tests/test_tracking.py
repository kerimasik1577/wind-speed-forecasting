"""Exercise isolated MLflow logging, latest-version lookup, and integrity checks."""

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import pytest
from mlflow import MlflowClient

from src.tracking import _PyfuncPipeline, load_latest_bundle, log_experiment


@pytest.fixture
def isolated_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[str, dict[str, Any]]:
    """Use config-scoped SQLite while proving no global fallback DB is touched."""
    uri = f"sqlite:///{tmp_path / 'isolated' / 'mlflow.db'}"
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_REGISTRY_URI", raising=False)
    monkeypatch.chdir(tmp_path)
    return uri, {
        "mlflow": {"tracking_uri": uri},
        "training": {"seed": 42, "lags": [1, 2], "model": {"n_estimators": 2}},
    }


def test_logs_scalar_metrics_and_only_approved_reports(
    tmp_path: Path, isolated_registry: tuple[str, dict[str, Any]]
) -> None:
    """Keep model comparisons and ops stats but never upload source CSV rows."""
    uri, config = isolated_registry
    for name in ("metrics.json", "feature_importance.png", "raw.csv"):
        (tmp_path / name).write_text("fixture", encoding="utf-8")
    run_id = log_experiment(
        config,
        {"xgb": {"rmse": 0.47}, "persistence": {"rmse": 0.45}, "bad": float("nan")},
        tmp_path,
        run_name="evaluation",
    )
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.metrics == {"xgb.rmse": 0.47, "persistence.rmse": 0.45}
    assert run.data.params == {"lags": "[1, 2]", "model.n_estimators": "2", "seed": "42"}
    assert {entry.path for entry in client.list_artifacts(run_id, "evaluation")} == {
        "evaluation/feature_importance.png",
        "evaluation/metrics.json",
    }
    with pytest.raises(LookupError, match="No compatible READY"):
        load_latest_bundle(config)
    assert not (tmp_path / "mlflow.db").exists()


def test_registry_latest_version_and_integrity(
    tmp_path: Path, isolated_registry: tuple[str, dict[str, Any]]
) -> None:
    """Publish native artifacts; verify newest compatible bundle and checksum enforcement."""
    uri, config = isolated_registry
    bundle = tmp_path / "pipeline.joblib"
    for marker in ("first", "second"):
        joblib.dump({"version": 1, "marker": marker}, bundle)
        latest_run = log_experiment(
            config, {"mae": 0.1}, tmp_path, run_name="training", bundle_path=bundle
        )
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    registered = sorted(client.search_model_versions(), key=lambda item: int(item.version))
    assert len(registered) == 2
    latest = registered[1]
    assert latest.status == "READY"
    assert latest.run_id == latest_run
    assert load_latest_bundle(config) == {"version": 1, "marker": "second"}
    client.set_model_version_tag(
        latest.name, latest.version, "wind_pipeline_bundle_sha256", "0" * 64
    )
    with pytest.raises(ValueError, match="integrity metadata"):
        load_latest_bundle(config)
    assert not (tmp_path / "mlflow.db").exists()


def test_pyfunc_adapter_routes_each_history_with_no_explanation() -> None:
    """The MLflow adapter follows the public Predictor contract and preserves order."""

    class FixturePredictor:
        def predict(self, timestamp: str, history_mw: list[float], *, explain: bool) -> dict:
            assert explain is False
            return {
                "forecast_timestamp": timestamp,
                "forecast_mw": history_mw[-1] + 0.1,
                "persistence_mw": history_mw[-1],
                "model": "fixture",
            }

    frame = pd.DataFrame(
        {
            "timestamp": ["2021-01-01T00:00:00Z", "2021-01-01T00:00:04Z"],
            "history_mw": [[1.0, 2.0], [2.0, 3.0]],
        },
        index=[9, 1],
    )
    output = _PyfuncPipeline(FixturePredictor()).predict(frame)
    assert output.index.tolist() == [9, 1]
    assert output["forecast_mw"].tolist() == [2.1, 3.1]
    assert output["persistence_mw"].tolist() == [2.0, 3.0]


def test_native_registered_predictor_matches_bundle(
    tmp_path: Path,
    isolated_registry: tuple[str, dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Register a tiny fitted Booster and verify the native MLflow scoring path."""
    import mlflow.pyfunc
    import numpy as np
    import xgboost as xgb

    from src.predict import Predictor
    from src.preprocessing import FEATURES

    uri, config = isolated_registry
    training = xgb.DMatrix(
        np.arange(16 * len(FEATURES), dtype=np.float32).reshape(16, -1),
        label=np.arange(16, dtype=np.float32),
        feature_names=list(FEATURES),
        nthread=1,
    )
    model = xgb.train({"objective": "reg:squarederror", "nthread": 1}, training, num_boost_round=2)
    path = tmp_path / "forecast.joblib"
    joblib.dump(
        {"version": 1, "model": model, "features": FEATURES, "best_round": 2},
        path,
    )
    log_experiment(config, {"rmse": 0.1}, tmp_path, run_name="training", bundle_path=path)

    frame = pd.DataFrame(
        {
            "timestamp": ["2019-08-01T00:02:00Z"],
            "history_mw": [[float(i) for i in range(30)]],
        }
    )
    expected = Predictor.load(path).predict(frame.at[0, "timestamp"], frame.at[0, "history_mw"])
    with monkeypatch.context() as environment:
        environment.setenv("MLFLOW_TRACKING_URI", uri)
        environment.setenv("MLFLOW_REGISTRY_URI", uri)
        registered = mlflow.pyfunc.load_model("models:/wind-power-xgboost/1")
    assert registered.predict(frame).to_dict(orient="records") == [expected]
    assert not (tmp_path / "mlflow.db").exists()
