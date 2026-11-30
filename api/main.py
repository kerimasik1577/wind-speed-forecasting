"""FastAPI service for one-step, four-second electricity production forecasts."""

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Annotated, Any, Literal, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
)
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.validation import HISTORY as HISTORY_SIZE
from src.validation import TECHNICAL_LIMIT_MW as MAX_ABSOLUTE_MW

LOGGER = logging.getLogger(__name__)
MAX_FORECASTS = 256
MAX_REQUEST_BYTES = 1_048_576
UTC_PATTERN = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:Z|\+00:00)$"
ModelName = Literal["xgboost", "persistence"]
FiniteNumber = Annotated[float, Field(strict=True, allow_inf_nan=False)]
PowerMW = Annotated[
    float, Field(strict=True, allow_inf_nan=False, ge=-MAX_ABSOLUTE_MW, le=MAX_ABSOLUTE_MW)
]


def _normalize_utc(value: str) -> str:
    """Accept only complete offset-zero ISO timestamps, then canonicalize them."""
    try:
        stamp = datetime.fromisoformat(
            value.removesuffix("Z") + "+00:00" if value.endswith("Z") else value
        )
    except ValueError as error:
        raise ValueError("Expected an ISO-8601 UTC timestamp.") from error
    return stamp.isoformat().replace("+00:00", "Z")


UtcTimestamp = Annotated[
    str,
    Field(strict=True, min_length=20, max_length=25, pattern=UTC_PATTERN),
    AfterValidator(_normalize_utc),
]


class ForecastInput(BaseModel):
    """Window ending at timestamp, oldest observation first, every four seconds."""

    model_config = ConfigDict(extra="forbid")
    timestamp: Annotated[
        UtcTimestamp, Field(description="UTC time of the latest history observation.")
    ]
    history_mw: Annotated[
        list[PowerMW],
        Field(
            strict=True,
            min_length=HISTORY_SIZE,
            max_length=HISTORY_SIZE,
            description="Exactly 30 consecutive MW observations, oldest to newest.",
        ),
    ]


class SingleForecastInput(ForecastInput):
    """Request optional additive attribution for the served forecast."""

    explain: StrictBool = True


class ForecastBatchInput(BaseModel):
    """Bounded list of windows; local attributions are single-request only."""

    model_config = ConfigDict(extra="forbid")
    forecasts: Annotated[
        list[ForecastInput], Field(strict=True, min_length=1, max_length=MAX_FORECASTS)
    ]


class Contribution(BaseModel):
    """One feature's additive contribution on the MW forecast scale."""

    model_config = ConfigDict(extra="forbid")
    feature: str
    contribution_mw: FiniteNumber


class Explanation(BaseModel):
    """Baseline and contributions for one forecast (not a causal explanation)."""

    model_config = ConfigDict(extra="forbid")
    baseline_mw: FiniteNumber
    contributions: list[Contribution]


class Forecast(BaseModel):
    """A one-step prediction with its matched persistence comparator."""

    model_config = ConfigDict(extra="forbid")
    forecast_timestamp: UtcTimestamp
    forecast_mw: FiniteNumber
    persistence_mw: FiniteNumber
    model: ModelName


class SingleForecast(Forecast):
    """Forecast result with optional local model attribution."""

    explanation: Explanation | None = None


class ForecastBatch(BaseModel):
    """Predictions in the same order as the input windows."""

    forecasts: list[Forecast]


class Health(BaseModel):
    """Readiness and the active model implementation."""

    status: Literal["ok"] = "ok"
    model_ready: Literal[True] = True
    model: Literal["xgboost", "persistence", "unknown"]


class PredictorLike(Protocol):
    """Interface of the forecast predictor."""

    def predict(
        self, timestamp: str, history_mw: list[float], *, explain: bool = False
    ) -> dict[str, Any]:
        """Forecast the sample four seconds after the latest observation."""
        ...


class MonitorLike(Protocol):
    """Interface of the aggregate-only monitoring adapter."""

    def record(self, histories: list[list[float]]) -> None:
        """Count successful windows in an aggregate observation bin."""
        ...

    def report(self) -> dict[str, Any]:
        """Return non-record-level drift monitoring statistics."""
        ...


class BodyLimit:
    """Bound request bytes before buffering or parsing prediction JSON."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"].rstrip("/").rsplit("/", 1)[-1] not in {"predict", "predict-batch"}
        ):
            await self.app(scope, receive, send)
            return

        async def reject() -> None:
            response = JSONResponse(
                status_code=413, content={"detail": "Prediction request too large."}
            )
            await response(scope, receive, send)

        for key, value in scope["headers"]:
            if (
                key == b"content-length"
                and value.isdigit()
                and len(value) <= 20
                and int(value) > MAX_REQUEST_BYTES
            ):
                await reject()
                return
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunk = event.get("body", b"")
            if len(body) + len(chunk) > MAX_REQUEST_BYTES:
                await reject()
                return
            body.extend(chunk)
            if not event.get("more_body", False):
                break
        payload = bytes(body)
        del body
        consumed = False

        async def replay() -> Message:
            nonlocal consumed
            if not consumed:
                consumed = True
                return {"type": "http.request", "body": payload, "more_body": False}
            return await receive()

        await self.app(scope, replay, send)


def _load_predictor() -> PredictorLike:
    from src.predict import Predictor

    return Predictor.load()


def _load_monitor() -> MonitorLike:
    from src.monitoring import load_monitor

    return load_monitor()


def create_app(
    model_loader: Callable[[], PredictorLike] | None = None,
    monitor_loader: Callable[[], MonitorLike] | None = None,
) -> FastAPI:
    """Create the app, optionally supplying loaders for isolated tests."""

    @asynccontextmanager
    async def lifespan(server: FastAPI):
        try:
            server.state.predictor = (model_loader or _load_predictor)()
        except Exception as error:
            LOGGER.error("Forecast predictor startup failed (%s).", type(error).__name__)
            raise RuntimeError("Forecast predictor could not start.") from None
        server.state.monitor = None
        try:
            server.state.monitor = (monitor_loader or _load_monitor)()
        except (ImportError, OSError, ValueError, TypeError, KeyError) as error:
            LOGGER.warning("Monitoring is unavailable (%s).", type(error).__name__)
        try:
            yield
        finally:
            del server.state.predictor
            del server.state.monitor

    server = FastAPI(
        title="Wind Power Forecast API",
        description="One-step four-second forecasting in MW, with a persistence comparator.",
        version="1.0.0",
        lifespan=lifespan,
    )
    server.add_middleware(BodyLimit)

    @server.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={
                "detail": (
                    "Invalid forecast input. Use a UTC timestamp and 30 finite MW readings "
                    "in chronological order. See /docs for the request format."
                ),
                "validation_issues": len(error.errors()),
            },
        )

    def get_predictor(request: Request) -> PredictorLike:
        predictor = getattr(request.app.state, "predictor", None)
        if predictor is None:
            raise HTTPException(status_code=503, detail="Forecast predictor is not ready.")
        return predictor

    def run(
        predictor: PredictorLike, item: ForecastInput, *, explain: bool = False
    ) -> Forecast | SingleForecast:
        try:
            raw_result = predictor.predict(item.timestamp, item.history_mw, explain=explain)
        except ValueError:
            raise HTTPException(
                status_code=400, detail="Forecast window is not supported."
            ) from None
        except Exception as error:
            LOGGER.error("Forecast request failed (%s).", type(error).__name__)
            raise HTTPException(status_code=500, detail="Forecast request failed.") from None
        try:
            if isinstance(item, SingleForecastInput):
                return SingleForecast.model_validate(raw_result)
            return Forecast.model_validate(raw_result)
        except ValidationError:
            LOGGER.error("Forecast predictor returned an invalid response.")
            raise HTTPException(status_code=500, detail="Forecast request failed.") from None

    def record(request: Request, items: list[ForecastInput]) -> None:
        monitor = getattr(request.app.state, "monitor", None)
        if monitor is not None:
            try:
                monitor.record([item.history_mw for item in items])
            except (OSError, ValueError, TypeError, KeyError) as error:
                LOGGER.warning("Monitoring event skipped (%s).", type(error).__name__)

    @server.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        """Return readiness and the active trained or persistence model."""
        model = getattr(get_predictor(request), "model_name", "unknown")
        return Health(model=model if model in {"xgboost", "persistence"} else "unknown")

    @server.get("/monitor", responses={503: {"description": "Monitoring unavailable"}})
    def monitor(request: Request) -> dict[str, Any]:
        """Return input-distribution shifts only; does not report forecast accuracy."""
        checker = getattr(request.app.state, "monitor", None)
        if checker is None:
            raise HTTPException(status_code=503, detail="Monitoring is unavailable.")
        try:
            return checker.report()
        except (OSError, ValueError, TypeError, KeyError) as error:
            LOGGER.warning("Monitoring report unavailable (%s).", type(error).__name__)
            raise HTTPException(status_code=503, detail="Monitoring is unavailable.") from None

    errors = {
        400: {"description": "Invalid forecast input"},
        413: {"description": "Prediction request exceeds 1 MiB"},
        500: {"description": "Invalid forecast or predictor failure"},
        503: {"description": "Predictor unavailable"},
    }

    @server.post(
        "/predict",
        response_model=SingleForecast,
        response_model_exclude_none=True,
        responses=errors,
    )
    def predict(item: SingleForecastInput, request: Request) -> SingleForecast:
        """Forecast one four-second step, with optional feature attribution."""
        result = run(get_predictor(request), item, explain=item.explain)
        record(request, [item])
        return result

    @server.post("/predict-batch", response_model=ForecastBatch, responses=errors)
    def predict_batch(batch: ForecastBatchInput, request: Request) -> ForecastBatch:
        """Forecast several independent windows, in order, without attribution."""
        predictor = get_predictor(request)
        results = [run(predictor, item) for item in batch.forecasts]
        record(request, batch.forecasts)
        return ForecastBatch(forecasts=results)

    # FastAPI's stock docs include 422 even when the API intentionally returns 400.
    original_openapi = server.openapi

    def openapi() -> dict[str, Any]:
        schema = original_openapi()
        for path in ("/predict", "/predict-batch"):
            schema["paths"][path]["post"]["responses"].pop("422", None)
        return schema

    server.openapi = openapi
    return server


app = create_app()
