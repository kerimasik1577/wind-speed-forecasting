"""Load shared, portable project configuration."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/config.yaml"


def load_config(path: str | Path = CONFIG) -> dict:
    """Read the checked-in or explicitly supplied settings."""
    with Path(path).open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    from .preprocessing import FEATURES, LAGS, ROLLS
    from .validation import CADENCE, HISTORY, TECHNICAL_LIMIT_MW

    data, features = config["data"], config["features"]
    if (
        (data["cadence_seconds"], data["history_size"], data["technical_limit_mw"])
        != (CADENCE, HISTORY, TECHNICAL_LIMIT_MW)
        or features["target"] != "power_mw"
        or tuple(features["lags"]) != LAGS
        or tuple(map(tuple, features["rolling"])) != ROLLS
        or tuple(features["ordered_columns"]) != FEATURES
    ):
        raise ValueError("Feature and input contracts require a compatible pipeline version.")
    return config
