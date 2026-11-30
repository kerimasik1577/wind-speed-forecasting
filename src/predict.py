"""Run a trusted XGBoost forecast or the always-available persistence baseline."""

import logging
import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import joblib

from .preprocessing import FEATURES, rows_from_history
from .settings import ROOT, load_config
from .validation import CADENCE, validate_forecast

LOGGER = logging.getLogger(__name__)


class Predictor:
    """Score a single observed history without needing training data."""

    def __init__(self, bundle: dict | None = None) -> None:
        self.model = None
        self.best_round = None
        if bundle is not None:
            if bundle["version"] != 1 or tuple(bundle["features"]) != FEATURES:
                raise ValueError("Forecast artifact does not match the serving schema.")
            self.model = bundle["model"]
            self.best_round = int(bundle["best_round"])
            if (
                tuple(self.model.feature_names or ()) != FEATURES
                or not 1 <= self.best_round <= self.model.num_boosted_rounds()
            ):
                raise ValueError("Forecast artifact feature names or boosting rounds are invalid.")
        self.model_name = "persistence" if self.model is None else "xgboost"

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Predictor":
        """Choose an explicit trusted bundle, opt-in registry, or the local fallback."""
        explicit = path or os.getenv("MODEL_BUNDLE")
        if explicit:
            return cls(joblib.load(explicit))
        config = load_config()
        source = os.getenv("MODEL_SOURCE", "local")
        if source == "mlflow":
            try:
                from .tracking import load_latest_bundle

                return cls(load_latest_bundle(config))
            except Exception as error:
                LOGGER.warning(
                    "Registry source unavailable (%s); checking trusted local files.",
                    type(error).__name__,
                )
        elif source not in {"local", "persistence", "xgboost"}:
            raise ValueError("MODEL_SOURCE must be local, persistence, xgboost, or mlflow.")
        if source != "persistence":
            candidate = ROOT / config["paths"]["bundle"]
            if candidate.is_file():
                bundle = joblib.load(candidate)
                if source == "xgboost" or bundle.get("recommended") == "xgboost":
                    return cls(bundle)
            elif source == "xgboost":
                raise FileNotFoundError("Train or mount an XGBoost bundle first.")
        return cls()

    def predict(
        self, timestamp: str, history_mw: list[float], *, explain: bool = False
    ) -> dict[str, Any]:
        """Forecast the next reading using only observations at or before the origin."""
        last, history = validate_forecast(timestamp, history_mw)
        persistence = float(history[-1])
        result = {
            "forecast_timestamp": (last + timedelta(seconds=CADENCE))
            .isoformat()
            .replace("+00:00", "Z"),
            "forecast_mw": persistence,
            "persistence_mw": persistence,
            "model": self.model_name,
        }
        if self.model is None:
            if explain:
                result["explanation"] = {
                    "baseline_mw": 0.0,
                    "contributions": [{"feature": "lag_1", "contribution_mw": persistence}],
                }
            return result

        from xgboost import DMatrix

        row = DMatrix(rows_from_history(last, history), feature_names=list(FEATURES), nthread=1)
        limit = (0, self.best_round)
        result["forecast_mw"] = float(self.model.predict(row, iteration_range=limit)[0])
        if explain:
            values = self.model.predict(row, pred_contribs=True, iteration_range=limit)[0]
            strongest = sorted(range(len(FEATURES)), key=lambda index: -abs(float(values[index])))[
                :8
            ]
            result["explanation"] = {
                "baseline_mw": float(values[-1]),
                "contributions": [
                    {"feature": FEATURES[index], "contribution_mw": float(values[index])}
                    for index in strongest
                ],
            }
        return result
