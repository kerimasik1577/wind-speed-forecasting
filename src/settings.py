"""Load shared, portable project configuration."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/config.yaml"


def load_config(path: str | Path = CONFIG) -> dict:
    """Read the checked-in or explicitly supplied settings."""
    with Path(path).open(encoding="utf-8") as source:
        return yaml.safe_load(source)
