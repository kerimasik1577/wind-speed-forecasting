"""Visualize wind-power history and call the FastAPI forecasting service."""

import csv
import io
import json
import math
import os
import re
from datetime import datetime, timedelta
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HISTORY_SIZE = 30
MAX_FORECASTS = 256
MAX_FILE_BYTES = 1_048_576
MAX_ABSOLUTE_MW = 100_000
CSV_COLUMNS = ["timestamp", *(f"mw_{number:02d}" for number in range(1, HISTORY_SIZE + 1))]
SAMPLE_TIMESTAMP = "2020-01-01T00:00:00Z"
SAMPLE_HISTORY = [275 + ((index * 3) % 8 - 4) / 10 for index in range(HISTORY_SIZE)]


def _numbers(values: list[str]) -> list[float]:
    if len(values) != HISTORY_SIZE:
        raise ValueError(f"Expected exactly {HISTORY_SIZE} readings.")
    try:
        history = [float(value) for value in values]
    except ValueError:
        raise ValueError("Enter numeric MW readings using a decimal point.") from None
    if any(not math.isfinite(value) or abs(value) > MAX_ABSOLUTE_MW for value in history):
        raise ValueError(f"Readings must be finite and within ±{MAX_ABSOLUTE_MW:,} MW.")
    return history


def parse_history(text: str) -> list[float]:
    """Parse pasted readings separated by commas, semicolons, or whitespace."""
    if len(text) > 16_384:
        raise ValueError("The history text is too large.")
    return _numbers([value for value in re.split(r"[\s,;]+", text.strip()) if value])


def parse_batch(payload: bytes) -> list[dict[str, Any]]:
    """Read a bounded CSV with exact ordered timestamp and history column names."""
    if not payload or len(payload) > MAX_FILE_BYTES:
        raise ValueError("Upload a nonempty UTF-8 CSV no larger than 1 MiB.")
    try:
        reader = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
        if next(reader, []) != CSV_COLUMNS:
            raise ValueError("CSV header does not match the forecast template.")
        records: list[dict[str, Any]] = []
        for values in reader:
            if not values:
                continue
            if len(records) >= MAX_FORECASTS:
                raise ValueError(f"Submit at most {MAX_FORECASTS} windows per batch.")
            if not values[0] or len(values) != len(CSV_COLUMNS):
                raise ValueError(f"CSV line {reader.line_num} has missing or extra values.")
            try:
                history = _numbers(values[1:])
            except ValueError as error:
                raise ValueError(f"CSV line {reader.line_num}: {error}") from None
            records.append({"timestamp": values[0], "history_mw": history})
    except (UnicodeError, csv.Error):
        raise ValueError("Invalid UTF-8 CSV file.") from None
    if not records:
        raise ValueError("Include at least one forecast window.")
    return records


def _csv_template() -> str:
    file = io.StringIO(newline="")
    writer = csv.writer(file)
    writer.writerow(CSV_COLUMNS)
    writer.writerow([SAMPLE_TIMESTAMP, *SAMPLE_HISTORY])
    return file.getvalue()


def _api_request(url: str, route: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Send a request to the configured first-party forecast API only."""
    request = Request(
        url.rstrip("/") + route,
        data=json.dumps(payload, allow_nan=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=45) as response:
            result = json.load(response)
    except HTTPError as error:
        if error.code in {400, 413, 422}:
            raise ValueError(
                "The API rejected this input. Check the UTC times, readings and file size."
            ) from None
        raise ValueError(
            f"The forecast API could not finish the request (HTTP {error.code})."
        ) from None
    except (URLError, TimeoutError, OSError) as error:
        raise ValueError(
            "The forecast API is unavailable. Make sure the server is running."
        ) from error
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("The forecast API returned an unreadable response.") from error
    if not isinstance(result, dict):
        raise ValueError("The forecast API returned an unexpected response.")
    return result


def main() -> None:
    """Render the demo; the UI makes no forecast without an explicit submission."""
    import pandas as pd
    import streamlit as st

    st.set_page_config(page_title="Wind Power Forecast", page_icon="⚡", layout="wide")
    st.title("Wind power forecast")
    st.write(
        "Forecast electricity production one step ahead. Supply the 30 most recent readings "
        "at four-second intervals, oldest to newest, and the UTC timestamp of the last reading."
    )
    st.caption("Power is measured in megawatts (MW), not wind speed. This is a research demo.")
    st.caption(
        "This app sends submitted readings only to the configured forecast API. "
        "The starting values below are synthetic."
    )
    api_url = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")
    single_tab, batch_tab = st.tabs(["Single forecast", "Batch CSV"])

    with single_tab:
        with st.form("single_forecast"):
            timestamp = st.text_input("Last observation (ISO-8601 UTC)", value=SAMPLE_TIMESTAMP)
            textbox = st.text_area(
                "30 consecutive power readings (MW)",
                value=", ".join(f"{value:.1f}" for value in SAMPLE_HISTORY),
                help="Separate values with spaces, newlines, commas or semicolons. Use decimal points.",
            )
            explain = st.checkbox("Show the model’s local explanation", value=True)
            submitted = st.form_submit_button("Forecast", type="primary")
        if submitted:
            try:
                history = parse_history(textbox)
                with st.spinner("Forecasting…"):
                    result = _api_request(
                        api_url,
                        "/predict",
                        {"timestamp": timestamp, "history_mw": history, "explain": explain},
                    )
            except ValueError as error:
                st.error(str(error))
            else:
                forecast = result["forecast_mw"]
                persistence = result["persistence_mw"]
                forecast_time = datetime.fromisoformat(
                    result["forecast_timestamp"].replace("Z", "+00:00")
                )
                metrics = st.columns(3)
                metrics[0].metric("Forecast", f"{forecast:,.3f} MW")
                metrics[1].metric("Persistence (last reading)", f"{persistence:,.3f} MW")
                metrics[2].metric("Served model", result["model"])
                st.caption(f"Forecast time: {result['forecast_timestamp']}")
                timeline = [
                    forecast_time - timedelta(seconds=4 * offset)
                    for offset in range(HISTORY_SIZE, -1, -1)
                ]
                values = pd.DataFrame(
                    {
                        "Time (UTC)": timeline,
                        "Observed MW": [*history, None],
                        "Forecast MW": [None] * (HISTORY_SIZE - 1) + [history[-1], forecast],
                        "Persistence MW": [None] * (HISTORY_SIZE - 1) + [history[-1], persistence],
                    }
                )
                st.line_chart(
                    values, x="Time (UTC)", y=["Observed MW", "Forecast MW", "Persistence MW"]
                )
                explanation = result.get("explanation")
                if explanation:
                    st.subheader("What shaped this forecast?")
                    st.caption(
                        f"Explanation baseline: {explanation['baseline_mw']:,.3f} MW. "
                        "Attributions describe the model, not causal effects. Only the strongest features may be shown."
                    )
                    changes = pd.DataFrame.from_records(explanation["contributions"])
                    if not changes.empty:
                        st.bar_chart(changes, x="feature", y="contribution_mw", horizontal=True)
                elif explain:
                    st.caption("No local explanation was returned for this model.")

    with batch_tab:
        st.write(
            f"Upload at most {MAX_FORECASTS} windows. Each row starts with the UTC timestamp "
            "of its latest observation, followed by the 30 chronological readings."
        )
        st.download_button(
            "Download example CSV",
            data=_csv_template(),
            file_name="wind_forecast_windows.csv",
            mime="text/csv",
        )
        upload = st.file_uploader("Upload a forecast CSV", type=["csv"])
        if (
            st.button("Run batch forecasts", disabled=upload is None, type="primary")
            and upload is not None
        ):
            try:
                records = parse_batch(upload.getvalue())
                with st.spinner("Forecasting each window…"):
                    output = _api_request(api_url, "/predict-batch", {"forecasts": records})
            except ValueError as error:
                st.error(str(error))
            else:
                predictions = pd.DataFrame.from_records(output["forecasts"])
                st.success(f"Forecast {len(predictions):,} windows in upload order.")
                st.dataframe(predictions, hide_index=True)
                st.download_button(
                    "Download forecasts",
                    predictions.to_csv(index=False),
                    "wind_forecasts.csv",
                    mime="text/csv",
                )


if __name__ == "__main__":
    main()
