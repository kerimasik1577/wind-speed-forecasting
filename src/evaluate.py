"""Evaluate persistence and XGBoost on identical four-second target timestamps."""

import argparse
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from xgboost import Booster, DMatrix

from .data_ingestion import read_tsf
from .preprocessing import FEATURES, LOOKBACK, make_features
from .settings import CONFIG, ROOT, load_config
from .validation import CADENCE

LOGGER = logging.getLogger(__name__)


def splits(length: int, training: dict) -> tuple[int, int, int]:
    """Partition usable targets into chronological training, validation, and test."""
    train, validation = training["train_fraction"], training["validation_fraction"]
    if not 0 < train < 1 or not 0 < validation < 1 - train:
        raise ValueError("Training and validation fractions must leave a nonempty test fraction.")
    usable = length - LOOKBACK
    first = LOOKBACK + int(train * usable)
    second = LOOKBACK + int((train + validation + 1e-12) * usable)
    if not LOOKBACK < first < second < length:
        raise ValueError("Not enough observations for chronological splits.")
    return first, second, length


def evaluate_range(
    start: datetime,
    values: np.ndarray,
    lo: int,
    hi: int,
    model: Booster | None,
    best_round: int,
    batch_rows: int,
) -> tuple[dict, list[np.ndarray]]:
    """Compute streaming regression metrics and a bounded aligned plot sample."""
    y = values[lo:hi]
    baseline = values[lo - 1 : hi - 1]
    n = len(y)
    tss = float(np.square(y - y.mean()).sum())
    results = {}
    size = min(900, n)
    sample = [y[:size], baseline[:size]]
    for name in ("persistence", "xgboost") if model else ("persistence",):
        se = ae = bias = 0.0
        for i in range(lo, hi, batch_rows):
            j = min(i + batch_rows, hi)
            if name == "xgboost":
                frame = DMatrix(
                    make_features(start, values, i, j), feature_names=list(FEATURES), nthread=2
                )
                prediction = model.predict(frame, iteration_range=(0, best_round))
            else:
                prediction = values[i - 1 : j - 1]
            err = prediction - values[i:j]
            se += float(np.square(err).sum())
            ae += float(np.abs(err).sum())
            bias += float(err.sum())
            if i == lo and name == "xgboost":
                sample.append(np.array(prediction[:size]))
        results[name] = {
            "rmse_mw": float(np.sqrt(se / n)),
            "mae_mw": ae / n,
            "mean_error_mw": bias / n,
            "r2": None if tss == 0 else 1 - se / tss,
        }
    return results, sample


def report(
    start: datetime,
    values: np.ndarray,
    config: dict,
    directory: Path,
    model: Booster | None,
    best_round: int,
    *,
    limited: bool = False,
) -> dict:
    """Write matched test metrics, plots and split provenance."""
    train_end, test_start, end = splits(len(values), config["training"])
    batch = config["training"]["batch_rows"]
    validation, _ = evaluate_range(start, values, train_end, test_start, model, best_round, batch)
    choice = "persistence"
    if model and all(
        validation["xgboost"][k] < validation["persistence"][k] for k in ("rmse_mw", "mae_mw")
    ):
        choice = "xgboost"
    test, sample = evaluate_range(start, values, test_start, end, model, best_round, batch)
    fields = {
        "resolution_seconds": CADENCE,
        "unit": "MW",
        "observations": len(values),
        "train_rows": train_end - LOOKBACK,
        "validation_rows": test_start - train_end,
        "test_rows": end - test_start,
        "test_start": (start + timedelta(seconds=test_start * CADENCE)).isoformat(),
        "limited_sample": limited,
        "recommended": choice,
        "selected_boosting_rounds": best_round,
        "validation": validation,
        "test": test,
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(
        json.dumps(fields, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    axis = np.arange(len(sample[0])) * CADENCE / 60
    fig, ax = plt.subplots(figsize=(9, 4))
    names = ("Observed", "Persistence", "XGBoost")
    for name, estimate in zip(names, sample, strict=False):
        ax.plot(axis[: len(estimate)], estimate, label=name, linewidth=1)
    ax.set(xlabel="Minutes from the start of the held-out window", ylabel="Wind power (MW)")
    ax.legend()
    fig.savefig(directory / "forecast_comparison.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    if model:
        fig, ax = plt.subplots(figsize=(9, 5))
        gain = model[:best_round].get_score(importance_type="gain")
        names_sorted = sorted(FEATURES, key=lambda name: gain.get(name, 0))
        ax.barh(names_sorted, [gain.get(name, 0) for name in names_sorted])
        ax.set(xlabel="Mean split gain", title="XGBoost feature importance")
        fig.savefig(directory / "feature_importance.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(9, 4))
        estimate = sample[-1]
        ax.plot(axis[: len(estimate)], estimate - sample[0][: len(estimate)])
        ax.axhline(0, color="grey", linewidth=1)
        ax.set(
            xlabel="Minutes from the start of the held-out window",
            ylabel="Prediction minus observed (MW)",
        )
        fig.savefig(directory / "residual_analysis.png", dpi=140, bbox_inches="tight")
        plt.close(fig)
    LOGGER.info("Test metrics: %s", test)
    return fields


def main() -> None:
    """Evaluate the trained bundle or persistence without fitting anything."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-tracking", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    config = load_config(args.config)
    start, values = read_tsf(ROOT / config["data"]["path"], config)
    candidate = args.artifact or ROOT / config["paths"]["bundle"]
    if args.artifact and not candidate.is_file():
        parser.error("The requested model artifact does not exist.")
    bundle = joblib.load(candidate) if candidate.is_file() else {}
    if bundle.get("limited_sample") or (bundle and bundle.get("training") != config["training"]):
        parser.error(
            "Artifact was trained on a limited sample or with a different split configuration."
        )
    out = args.output or ROOT / config["paths"]["reports"] / "evaluation"
    metrics = report(start, values, config, out, bundle.get("model"), bundle.get("best_round", 0))
    if not args.no_tracking:
        from .tracking import log_experiment

        log_experiment(config, metrics, out, run_name="evaluate")


if __name__ == "__main__":
    main()
