"""Strict time-series input contracts shared by training and serving."""

from datetime import datetime, timedelta

import numpy as np

CADENCE = 4
HISTORY = 30
TECHNICAL_LIMIT_MW = 100_000


def validate_values(values: np.ndarray) -> None:
    """Reject invalid values without excluding potentially valid negative telemetry."""
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Power observations must be a one-dimensional finite series.")
    if (np.abs(values) > TECHNICAL_LIMIT_MW).any():
        raise ValueError("Power observations are outside the technical limits.")


def parse_origin(timestamp: str) -> datetime:
    """Parse a UTC origin whose complete forecast window is representable."""
    try:
        last = datetime.fromisoformat(timestamp)
    except (TypeError, ValueError):
        raise ValueError("Expected an ISO-8601 UTC timestamp.") from None
    if last.utcoffset() != timedelta(0) or last.microsecond:
        raise ValueError("Timestamp must be UTC with whole-second precision.")
    try:
        last - timedelta(seconds=(HISTORY - 1) * CADENCE)
        last + timedelta(seconds=CADENCE)
    except OverflowError:
        raise ValueError("The history and forecast timestamps must be representable.") from None
    return last


def validate_forecast(timestamp: str, history: list[float]) -> tuple[datetime, np.ndarray]:
    """Validate last-observation UTC timestamp and 30 already ordered observations."""
    last = parse_origin(timestamp)
    if len(history) != HISTORY or any(
        isinstance(v, (bool, str)) or not isinstance(v, (int, float, np.number)) for v in history
    ):
        raise ValueError(f"Expected exactly {HISTORY} numeric MW observations.")
    values = np.asarray(history, dtype=np.float64)
    validate_values(values)
    return last, values
