"""FastAPI interface and Streamlit CSV contract tests."""

import json
from collections.abc import Iterator
from datetime import datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient

from api.main import MAX_FORECASTS, MAX_REQUEST_BYTES, create_app
from app.streamlit_app import HISTORY_SIZE, _csv_template, parse_batch, parse_history

UTC_LAST = "2020-01-01T00:00:00Z"
HISTORY = [float(number) for number in range(-2, HISTORY_SIZE - 2)]
WINDOW = {"timestamp": UTC_LAST, "history_mw": HISTORY}


class FakePredictor:
    """Minimal prediction fake that records calls and exposes its active model."""

    model_name = "xgboost"

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[float], bool]] = []

    def predict(
        self, timestamp: str, history_mw: list[float], *, explain: bool = False
    ) -> dict[str, Any]:
        self.calls.append((timestamp, history_mw, explain))
        next_timestamp = datetime.fromisoformat(timestamp) + timedelta(seconds=4)
        result: dict[str, Any] = {
            "forecast_timestamp": next_timestamp.isoformat(),
            "forecast_mw": history_mw[-1] + 0.25,
            "persistence_mw": history_mw[-1],
            "model": self.model_name,
        }
        if explain:
            result["explanation"] = {
                "baseline_mw": history_mw[-1],
                "contributions": [{"feature": "lag_0", "contribution_mw": 0.25}],
            }
        return result


class FakeMonitor:
    """In-memory test adapter; production monitoring stores aggregates only."""

    def __init__(self) -> None:
        self.observations: list[list[float]] = []

    def record(self, histories: list[list[float]]) -> None:
        self.observations.extend(histories)

    def report(self) -> dict[str, Any]:
        return {"status": "test", "samples": len(self.observations)}


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(FakePredictor, FakeMonitor)) as value:
        yield value


def test_health_single_batch_and_monitor_lifecycle() -> None:
    machine = FakePredictor()
    monitor = FakeMonitor()
    started: list[bool] = []

    def boot() -> FakePredictor:
        started.append(True)
        return machine

    with TestClient(create_app(boot, lambda: monitor)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "model_ready": True, "model": "xgboost"}
        single = client.post("/predict", json=WINDOW)
        assert single.status_code == 200
        first = single.json()
        assert first["forecast_timestamp"] == "2020-01-01T00:00:04Z"
        assert first["forecast_mw"] == 27.25
        assert first["persistence_mw"] == 27
        assert first.pop("explanation")["baseline_mw"] == 27

        other = {
            **WINDOW,
            "timestamp": "2020-01-01T00:00:04+00:00",
            "history_mw": [3.0] * HISTORY_SIZE,
        }
        batch = client.post("/predict-batch", json={"forecasts": [WINDOW, other]})
        assert batch.status_code == 200
        forecasts = batch.json()["forecasts"]
        assert forecasts[0] == first
        assert forecasts[1]["forecast_mw"] == 3.25
        assert "explanation" not in forecasts[1]
        assert client.get("/monitor").json() == {"status": "test", "samples": 3}

    assert started == [True]
    assert [item[-1] for item in machine.calls] == [True, False, False]
    assert machine.calls[-1][0] == "2020-01-01T00:00:04Z"
    assert monitor.observations == [HISTORY, HISTORY, other["history_mw"]]


def test_single_explanation_can_be_disabled(client: TestClient) -> None:
    response = client.post("/predict", json={**WINDOW, "explain": False})
    assert response.status_code == 200
    assert "explanation" not in response.json()


@pytest.mark.parametrize(
    "invalid",
    [
        {"timestamp": "2020-01-01T00:00:00"},
        {"timestamp": "2020-01-01T03:00:00+03:00"},
        {"timestamp": "2020-02-31T00:00:00Z"},
        {"timestamp": "2020-01-01T00:00:00.100Z"},
        {"timestamp": 1_800_000_000},
        {"history_mw": HISTORY[:-1]},
        {"history_mw": [*HISTORY, 30.0]},
        {"history_mw": [*HISTORY[1:], "4.0"]},
        {"history_mw": [*HISTORY[1:], 100_001.0]},
        {"history_mw": [*HISTORY[1:], False]},
        {"history_mw": [*HISTORY[1:], None]},
        {"private_key": "must stay out of errors"},
        {"explain": "true"},
    ],
)
def test_invalid_inputs_are_rejected_and_never_monitored(client: TestClient, invalid: dict) -> None:
    response = client.post("/predict", json={**WINDOW, **invalid})
    assert response.status_code == 400
    assert "private_key" not in response.text
    assert "must stay out of errors" not in response.text
    assert client.get("/monitor").json()["samples"] == 0


def test_nonfinite_values_and_json_are_rejected(client: TestClient) -> None:
    payload = json.dumps({**WINDOW, "history_mw": [*HISTORY[:-1], 1e200]}).replace(
        "1e+200", "1e999"
    )
    response = client.post(
        "/predict", content=payload, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 400
    assert client.post("/predict", content=b'{"timestamp":').status_code == 400


def test_batches_are_bounded_and_do_not_accept_explanations(client: TestClient) -> None:
    for records in ([], [WINDOW] * (MAX_FORECASTS + 1), [{**WINDOW, "explain": True}]):
        assert client.post("/predict-batch", json={"forecasts": records}).status_code == 400
    assert client.get("/monitor").json()["samples"] == 0


def test_body_limit_is_enforced(client: TestClient) -> None:
    declared = client.post("/predict", headers={"Content-Length": str(MAX_REQUEST_BYTES + 1)})
    actual = client.post(
        "/predict-batch", headers={"Content-Length": "1"}, content=b" " * (MAX_REQUEST_BYTES + 1)
    )
    assert declared.status_code == actual.status_code == 413


def test_disabled_monitor_does_not_stop_prediction() -> None:
    def unavailable() -> FakeMonitor:
        raise OSError("private path")

    with TestClient(create_app(FakePredictor, unavailable)) as client:
        assert client.get("/health").status_code == 200
        response = client.get("/monitor")
        assert response.status_code == 503
        assert "private path" not in response.text
        assert client.post("/predict", json=WINDOW).status_code == 200


def test_model_error_response_is_sanitized(caplog: pytest.LogCaptureFixture) -> None:
    class BrokenPredictor(FakePredictor):
        def predict(
            self, timestamp: str, history_mw: list[float], *, explain: bool = False
        ) -> dict:
            raise RuntimeError("private model metadata")

    with TestClient(create_app(BrokenPredictor, FakeMonitor)) as client:
        response = client.post("/predict", json=WINDOW)
    assert response.status_code == 500
    assert "private model metadata" not in response.text + caplog.text


def test_ui_parsers_and_download_template() -> None:
    values = " ;\n".join(str(number) for number in HISTORY)
    assert parse_history(values) == HISTORY
    example = _csv_template().encode()
    records = parse_batch(example)
    assert len(records) == 1 and len(records[0]["history_mw"]) == HISTORY_SIZE
    with pytest.raises(ValueError, match="header"):
        parse_batch(b"timestamp,not_enough\n")
    with pytest.raises(ValueError, match="finite"):
        parse_history(" ".join(["NaN"] * HISTORY_SIZE))
