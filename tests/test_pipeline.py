"""Test train/serve parity, source ingestion, chronological splits, and monitoring."""

import hashlib
from datetime import UTC, datetime, timedelta
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from src.data_ingestion import read_tsf
from src.evaluate import splits
from src.monitoring import DriftMonitor, write_reference
from src.predict import Predictor
from src.preprocessing import FEATURES, make_features, rows_from_history
from src.settings import load_config
from src.train import train
from src.validation import validate_forecast

START = datetime(2019, 8, 1, 23, 58, 3, tzinfo=UTC)


def test_features_match_notebook():
    rng = np.random.default_rng(42)
    values = rng.normal(size=150)
    dates = pd.date_range(START, periods=150, freq="4s")
    src = pd.Series(values)
    lagged = src.shift(1)
    expected = np.stack(
        [
            np.sin(2 * np.pi * dates.hour / 24),
            np.cos(2 * np.pi * dates.hour / 24),
            dates.month,
            src.shift(1),
            src.shift(2),
            src.shift(6),
            src.shift(24),
            lagged.rolling(3).mean(),
            lagged.rolling(12).mean(),
            lagged.rolling(6).std(),
            lagged.rolling(12).max(),
            lagged.rolling(12).min(),
        ],
        axis=1,
    ).astype(np.float32)[24:]
    np.testing.assert_array_equal(make_features(START, values, 24, 150), expected)
    for idx in (30, 64, 144):
        last = START + timedelta(seconds=4 * (idx - 1))
        np.testing.assert_array_equal(
            rows_from_history(last, values[idx - 30 : idx])[0], expected[idx - 24]
        )
    changed = values.copy()
    changed[30:] = 999
    np.testing.assert_array_equal(make_features(START, changed, 30, 31), expected[6:7])


def test_official_tsf_date_syntax_and_validation(tmp_path):
    cfg = load_config()
    path = tmp_path / "fixture.zip"
    header = "@frequency 4_seconds\n@missing false\n@data\n"
    row = "T1:2019-08-01 00-00-03:1.0,-1.5,3.0\n"
    with ZipFile(path, "w") as archive:
        archive.writestr(cfg["data"]["member"], header + row)
    cfg["data"].update(md5=hashlib.md5(path.read_bytes()).hexdigest(), expected_rows=3)
    stamp, fields = read_tsf(path, cfg)
    assert stamp.isoformat() == "2019-08-01T00:00:03+00:00"
    np.testing.assert_array_equal(fields, [1.0, -1.5, 3.0])
    cfg["data"]["expected_rows"] = 4
    with pytest.raises(ValueError, match="sample count"):
        read_tsf(path, cfg)


def test_strict_validation_and_persistence():
    row = [1.0] * 29 + [-0.5]
    output = Predictor().predict("2020-01-31T23:59:59Z", row, explain=True)
    assert output["forecast_timestamp"] == "2020-02-01T00:00:03Z"
    assert output["forecast_mw"] == output["persistence_mw"] == -0.5
    for stamp, history in [
        ("2020-01-31T23:59:59", row),
        ("2020-01-31T23:59:59+02:00", row),
        ("2020-01-31T23:59:59Z", row[:29] + [True]),
        ("2020-01-31T23:59:59Z", row[:29] + [np.inf]),
    ]:
        with pytest.raises(ValueError):
            validate_forecast(stamp, history)


def test_synthetic_train_reload_explanation_and_artifacts(tmp_path):
    config = load_config()
    config["training"].update(rounds=12, early_stopping_rounds=4, batch_rows=128)
    values = 18 + 4 * np.sin(np.arange(500) / 40)
    dest, reports, ref = tmp_path / "model.joblib", tmp_path / "reports", tmp_path / "ref.json"
    metrics = train(START, values, config, dest, reports, ref, track=False)
    a, b, c = splits(len(values), config["training"])
    assert metrics["train_rows"] == a - 24 and metrics["test_rows"] == c - b
    assert set(metrics["test"]) == {"persistence", "xgboost"}
    result = Predictor.load(dest).predict(START.isoformat(), values[:30].tolist(), explain=True)
    assert result["model"] == "xgboost" and np.isfinite(result["forecast_mw"])
    assert result["persistence_mw"] == values[29]
    assert result["explanation"]["contributions"]
    assert set(row["feature"] for row in result["explanation"]["contributions"]) <= set(FEATURES)
    for name in (
        "feature_importance.png",
        "residual_analysis.png",
        "forecast_comparison.png",
        "reference_stats.json",
        "metrics.json",
    ):
        assert (reports / name).stat().st_size > 0


def test_drift_reports_only_aggregate_sealed_windows(tmp_path):
    model = np.linspace(0, 10, 120)
    ref = write_reference(model, 24, 100, tmp_path / "baseline.json")
    assert ref["sample_count"] == 76
    log = tmp_path / "logs.jsonl"
    now = [600]
    mon = DriftMonitor(ref, log, clock=lambda: now[0])
    mon.record([[1000.0] * 30 for _ in range(60)])
    assert mon.report()["status"] == "insufficient_data"
    assert not log.exists()
    now[0] += 300
    report = mon.report()
    assert report["status"] == "ready"
    assert any(row["status"] == "high" for row in report["features"])
    payload = log.read_text()
    assert "histograms" in payload and "1000.0" not in payload and "history_mw" not in payload
    assert log.stat().st_mode & 0o777 == 0o600
    now[0] += 300 * 101
    assert mon.report()["status"] == "insufficient_data"


def test_month_rollover_in_actual_api_and_timestamp_overflow(monkeypatch):
    from fastapi.testclient import TestClient

    from api.main import app

    monkeypatch.setenv("MODEL_SOURCE", "persistence")
    monkeypatch.delenv("MODEL_BUNDLE", raising=False)
    stamp = "2020-01-31T23:59:56Z"
    history = [float(i) for i in range(30)]
    features = dict(
        zip(
            FEATURES,
            rows_from_history(datetime.fromisoformat(stamp), np.array(history))[0],
            strict=True,
        )
    )
    assert (features["month"], features["hour_sin"], features["hour_cos"]) == (2, 0, 1)
    assert (features["lag_1"], features["lag_24"]) == (29, 6)
    valid = {"timestamp": stamp, "history_mw": history}
    with TestClient(app) as client:
        a = client.post("/predict", json=valid)
        b = client.post("/predict-batch", json={"forecasts": [valid]})
        assert a.status_code == b.status_code == 200
        for forecast in (a.json(), b.json()["forecasts"][0]):
            assert forecast["forecast_timestamp"] == "2020-02-01T00:00:00Z"
            assert forecast["forecast_mw"] == forecast["persistence_mw"] == 29
        for boundary in ("0001-01-01T00:00:00Z", "9999-12-31T23:59:59Z"):
            invalid = {**valid, "timestamp": boundary}
            assert client.post("/predict", json=invalid).status_code == 400
            assert client.post("/predict-batch", json={"forecasts": [invalid]}).status_code == 400
