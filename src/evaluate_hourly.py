"""Run the optional Prophet experiment on a separate hourly target grid."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .data_ingestion import read_tsf
from .settings import ROOT, load_config

LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Compare Prophet with one-hour persistence on identical, complete hourly bins."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    from prophet import Prophet

    config = load_config()
    start, values = read_tsf(ROOT / config["data"]["path"], config)
    hourly = pd.Series(values, index=pd.date_range(start, periods=len(values), freq="4s"))
    groups = hourly.resample("1h")
    complete = groups.mean().loc[groups.size().eq(900)]
    frame = complete.rename("y").rename_axis("ds").reset_index()
    frame["ds"] = frame["ds"].dt.tz_localize(None)
    spec = config["hourly"]
    split = int(len(frame) * spec["train_fraction"])
    fit, test = frame.iloc[:split], frame.iloc[split:]
    model = Prophet(
        daily_seasonality=spec["daily_seasonality"], weekly_seasonality=spec["weekly_seasonality"]
    )
    model.fit(fit)
    prediction = model.predict(test[["ds"]])["yhat"].to_numpy()
    actual = test["y"].to_numpy()
    output = {"resolution_seconds": 3600, "test_rows": len(test)}
    for name, estimate in (
        ("prophet", prediction),
        ("one_hour_persistence", frame["y"].shift(1).iloc[split:].to_numpy()),
    ):
        errors = estimate - actual
        output[name] = {
            "rmse_mw": float(np.sqrt(np.mean(errors**2))),
            "mae_mw": float(np.mean(np.abs(errors))),
        }
    output_path = args.out or ROOT / config["paths"]["reports"] / "hourly/metrics.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    LOGGER.info("Hourly benchmark saved to %s: %s", output_path, output)


if __name__ == "__main__":
    main()
