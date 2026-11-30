"""Train native XGBoost with a chronological early-stopping set."""

import argparse
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import xgboost as xgb

from .data_ingestion import read_tsf
from .evaluate import report, splits
from .monitoring import write_reference
from .preprocessing import FEATURES, LOOKBACK, make_features
from .settings import CONFIG, ROOT, load_config

LOGGER = logging.getLogger(__name__)


class ForecastBatches(xgb.DataIter):
    """Stream engineered feature batches into XGBoost's quantile matrix."""

    def __init__(self, start: datetime, values: np.ndarray, lo: int, hi: int, size: int) -> None:
        self.start, self.values = start, values
        self.lo, self.hi, self.size = lo, hi, size
        self.offset = lo
        super().__init__(release_data=True)

    def reset(self) -> None:
        """Rewind for the next quantile construction pass."""
        self.offset = self.lo

    def next(self, input_data: Callable[..., None]) -> bool:
        """Supply one batch without materializing the full dense feature matrix."""
        if self.offset == self.hi:
            return False
        stop = min(self.offset + self.size, self.hi)
        input_data(
            data=make_features(self.start, self.values, self.offset, stop),
            label=self.values[self.offset : stop],
            feature_names=list(FEATURES),
        )
        self.offset = stop
        return True


def train(
    start: datetime,
    values: np.ndarray,
    config: dict,
    destination: Path,
    reports: Path,
    reference: Path,
    *,
    track: bool = True,
    limited: bool = False,
) -> dict:
    """Fit the original feature/model recipe without accessing test labels during training."""
    t = config["training"]
    train_end, test_start, _ = splits(len(values), t)
    batch = t["batch_rows"]
    threads = t["parameters"]["nthread"]
    train_matrix = xgb.QuantileDMatrix(
        ForecastBatches(start, values, LOOKBACK, train_end, batch), nthread=threads
    )
    val_matrix = xgb.QuantileDMatrix(
        ForecastBatches(start, values, train_end, test_start, batch),
        ref=train_matrix,
        nthread=threads,
    )
    LOGGER.info(
        "Fitting %d training targets, with %d validation targets",
        train_end - LOOKBACK,
        test_start - train_end,
    )
    model = xgb.train(
        t["parameters"],
        train_matrix,
        num_boost_round=t["rounds"],
        evals=[(val_matrix, "validation")],
        early_stopping_rounds=t["early_stopping_rounds"],
        verbose_eval=50,
    )
    best = model.best_iteration + 1
    del train_matrix, val_matrix
    metrics = report(start, values, config, reports, model, best, limited=limited)
    baseline = write_reference(values, LOOKBACK, train_end, reference)
    if reference.absolute() != (reports / "reference_stats.json").absolute():
        (reports / "reference_stats.json").write_bytes(reference.read_bytes())
    bundle = {
        "version": 1,
        "model": model,
        "best_round": best,
        "features": FEATURES,
        "recommended": "persistence" if limited else metrics["recommended"],
        "training": t,
        "reference": baseline,
        "limited_sample": limited,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        pending = Path(temp) / "forecast.joblib"
        joblib.dump(bundle, pending, compress=3)
        pending.replace(destination)
    if track:
        from .tracking import log_experiment

        log_experiment(
            config,
            metrics,
            reports,
            run_name="train-smoke" if limited else "train",
            bundle_path=None if limited else destination,
        )
    LOGGER.info("Saved %s. Validation choice: %s", destination, bundle["recommended"])
    return metrics


def main() -> None:
    """Train on the full archive, or run a non-promotable, bounded smoke experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reports", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--no-tracking", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    start, values = read_tsf(ROOT / config["data"]["path"], config)
    limited = args.max_rows is not None and args.max_rows < len(values)
    if limited:
        if args.max_rows < 150:
            parser.error("--max-rows must be at least 150.")
        values = values[: args.max_rows].copy()
    bundle_path = ROOT / config["paths"]["bundle"]
    output = args.output or (bundle_path.with_name("smoke.joblib") if limited else bundle_path)
    reports = args.reports or ROOT / config["paths"]["reports"] / (
        "smoke" if limited else "training"
    )
    reference = args.reference or (
        reports / "reference_stats.json" if limited else ROOT / config["paths"]["reference"]
    )
    train(
        start,
        values,
        config,
        output,
        reports,
        reference,
        track=not args.no_tracking,
        limited=limited,
    )


if __name__ == "__main__":
    main()
