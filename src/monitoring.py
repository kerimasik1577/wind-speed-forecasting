"""Bounded, aggregate-only PSI monitoring for forecast-origin telemetry."""

import json
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from threading import Lock

import numpy as np

from .settings import ROOT, load_config

FIELDS = ("latest_mw", "latest_change_mw")


def write_reference(observations: np.ndarray, lo: int, hi: int, path: Path) -> dict:
    """Write fixed bins learned only from training forecast origins."""
    latest = observations[lo - 1 : hi - 1]
    previous = observations[lo - 2 : hi - 2]
    features = {}
    for field, values in zip(FIELDS, (latest, latest - previous), strict=True):
        candidates = np.unique(np.quantile(values, np.arange(1, 10) / 10))
        if field == "latest_change_mw":
            candidates = np.unique(np.r_[candidates, -0.05, 0.05])
        counts = np.bincount(
            np.searchsorted(candidates, values, side="right"), minlength=len(candidates) + 1
        )
        features[field] = {"edges": candidates.tolist(), "counts": counts.tolist()}
    summary = {"version": 1, "sample_count": int(hi - lo), "features": features}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


class DriftMonitor:
    """Summarize completed cohorts with no persisted request histories."""

    def __init__(
        self,
        reference: dict,
        log: Path,
        *,
        window_seconds: int = 300,
        max_windows: int = 100,
        min_window_samples: int = 20,
        min_samples: int = 50,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if reference.get("version") != 1 or set(reference["features"]) != set(FIELDS):
            raise ValueError("Invalid drift reference artifact.")
        if min(window_seconds, max_windows, min_window_samples, min_samples) < 1:
            raise ValueError("Monitoring window settings must be positive.")
        self.reference, self.path = reference, log
        self.window_seconds, self.max_windows = window_seconds, max_windows
        self.min_window_samples, self.min_samples, self.clock = (
            min_window_samples,
            min_samples,
            clock,
        )
        import hashlib

        self.digest = hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest()
        self.lock = Lock()
        self.window = None
        self.count = 0
        self.histograms = self._empty()

    def _empty(self) -> dict:
        return {
            name: np.zeros(len(self.reference["features"][name]["counts"]), dtype=np.int64)
            for name in FIELDS
        }

    def _windows(self, bucket: int) -> list[dict]:
        earliest = bucket - self.max_windows * self.window_seconds
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as f:
            eligible = [
                row
                for line in f
                if earliest <= (row := json.loads(line))["window"] < bucket
                and row["reference"] == self.digest
            ]
        return eligible[-self.max_windows :]

    def _advance(self, bucket: int) -> None:
        if self.window is not None and bucket <= self.window:
            return
        if self.window is not None and self.count >= self.min_window_samples:
            windows = self._windows(bucket)
            if self.window >= bucket - self.max_windows * self.window_seconds:
                windows.append(
                    {
                        "window": self.window,
                        "reference": self.digest,
                        "samples": self.count,
                        "histograms": {k: v.tolist() for k, v in self.histograms.items()},
                    }
                )
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=self.path.parent) as tmp:
                    dest = Path(tmp) / "histograms"
                    dest.write_text(
                        "".join(json.dumps(w) + "\n" for w in windows[-self.max_windows :]),
                        encoding="utf-8",
                    )
                    dest.chmod(0o600)
                    dest.replace(self.path)
        self.window, self.count, self.histograms = bucket, 0, self._empty()

    def record(self, histories: list[list[float]]) -> None:
        """Fold accepted histories into the current cohort in memory."""
        vals = np.asarray(histories)
        observed = (vals[:, -1], vals[:, -1] - vals[:, -2])
        now = int(self.clock())
        with self.lock:
            self._advance(now - now % self.window_seconds)
            for name, values in zip(FIELDS, observed, strict=True):
                edges = self.reference["features"][name]["edges"]
                self.histograms[name] += np.bincount(
                    np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1
                )
            self.count += len(histories)

    def report(self) -> dict:
        """Return per-feature PSI only once the selected cohort size is reached."""
        now = int(self.clock())
        bucket = now - now % self.window_seconds
        with self.lock:
            self._advance(bucket)
            windows = self._windows(bucket)
        count = sum(w["samples"] for w in windows)
        result = {
            "status": "ready" if count >= self.min_samples else "insufficient_data",
            "samples": count,
            "method": "Population Stability Index (PSI)",
            "minimum_samples": self.min_samples,
            "reference_samples": self.reference["sample_count"],
            "caveat": "Input drift only; does not measure forecast accuracy.",
        }
        if count >= self.min_samples:
            features = []
            for name in FIELDS:
                reference = np.asarray(self.reference["features"][name]["counts"]) + 0.5
                recent = np.sum([w["histograms"][name] for w in windows], axis=0) + 0.5
                p, q = reference / reference.sum(), recent / recent.sum()
                psi = float(((q - p) * np.log(q / p)).sum())
                features.append(
                    {
                        "feature": name,
                        "psi": round(psi, 6),
                        "status": "high" if psi >= 0.25 else "watch" if psi >= 0.1 else "stable",
                    }
                )
            result["features"] = features
        return result


def load_monitor() -> DriftMonitor:
    """Load the checked-in baseline or an explicitly deployed alternate baseline."""
    config = load_config()
    path = ROOT / os.getenv("MONITORING_REFERENCE", config["paths"]["reference"])
    options = dict(config["monitoring"])
    log = ROOT / options.pop("log")
    return DriftMonitor(json.loads(path.read_text(encoding="utf-8")), log, **options)
