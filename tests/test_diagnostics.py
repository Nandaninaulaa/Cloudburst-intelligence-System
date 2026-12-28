"""Tests for local structured diagnostics (issue #66).

Timings use an injected monotonic clock. No network calls, SMTP, or external
telemetry are involved.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
import requests

from src.prediction.diagnostics import (
    DEFAULT_MAX_EVENTS,
    REDACTED,
    REDACTED_EMAIL,
    REDACTED_LOCATION,
    REDACTED_PHONE,
    configure,
    correlation_scope,
    env_diagnostics_enabled,
    export_json,
    get_collector,
    is_enabled,
    observe_call,
    query_kind,
    redact_text,
    redact_value,
    reset_diagnostics,
    span,
)
from src.prediction.feature_contract import (
    FeatureContractError,
    rainfall_sequence,
    tabular_features,
)
from src.weather import OpenMeteoProvider, WeatherAPIProvider, WeatherService
from src.weather.open_meteo import ELEVATION_URL, FORECAST_URL, GEOCODING_URL
from src.weather.weatherapi import CURRENT_URL as WA_CURRENT_URL


API_KEY = "test-secret-key-123"
COORD_QUERY = "30.7346,79.0669"
EMAIL = "alerts@example.com"
PHONE = "+14155552671"


class FakeClock:
    """Monotonic clock that only moves when a test advances it."""

    def __init__(self, start=100.0):
        self.now = float(start)

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += float(seconds)


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.status_code = status_code
        self._payload = payload

    def json(self):
        return self._payload


class RouteHttp:
    def __init__(self, routes):
        self.routes = routes

    def get(self, url, params=None, timeout=None):
        answer = self.routes[url]
        if isinstance(answer, Exception):
            raise answer
        return FakeResponse(answer)


OPEN_METEO_CURRENT = {
    "latitude": 30.73,
    "longitude": 79.07,
    "current": {
        "time": "2026-11-29T12:00",
        "temperature_2m": 9.0,
        "relative_humidity_2m": 90,
        "precipitation": 12.0,
        "surface_pressure": 995.0,
        "wind_speed_10m": 7.0,
        "weather_code": 65,
        "cloud_cover": 90,
        "visibility": 2000,
    },
    "hourly": {
        "time": ["2026-11-29T09:00", "2026-11-29T12:00"],
        "surface_pressure": [997.0, 995.0],
        "relative_humidity_2m": [80, 90],
    },
}

GEOCODE = {
    "results": [{
        "latitude": 30.32,
        "longitude": 78.03,
        "name": "Dehradun",
        "country": "India",
    }]
}


@pytest.fixture(autouse=True)
def _reset_diagnostics():
    reset_diagnostics()
    yield
    reset_diagnostics()


@pytest.fixture
def clock():
    fake = FakeClock()
    configure(enabled=True, clock=fake, max_events=32, max_metric_keys=16)
    return fake


def _enabled_events():
    return get_collector().events()


def _dump(payload) -> str:
    return json.dumps(payload, sort_keys=True)


def _assert_no_secrets(payload) -> None:
    text = payload if isinstance(payload, str) else _dump(payload)
    for secret in (API_KEY, EMAIL, PHONE, COORD_QUERY, "30.7346", "79.0669"):
        assert secret not in text


# ─────────────────────────────────────────────────────────────────────────────
# Default-off behaviour
# ─────────────────────────────────────────────────────────────────────────────

def test_diagnostics_are_disabled_by_default(monkeypatch):
    monkeypatch.delenv("CLOUDBURST_DIAGNOSTICS", raising=False)
    reset_diagnostics()
    assert env_diagnostics_enabled() is False
    assert is_enabled() is False
    with span("weather.current", query=COORD_QUERY, api_key=API_KEY):
        pass
    assert get_collector().events() == []
    assert get_collector().metrics() == {}


def test_env_flag_enables_diagnostics(monkeypatch):
    monkeypatch.setenv("CLOUDBURST_DIAGNOSTICS", "1")
    reset_diagnostics()
    assert is_enabled() is True
    with span("model.rf"):
        pass
    assert get_collector().counter("model.rf", "ok") == 1


def test_disabled_observe_call_returns_original_result():
    assert observe_call("model.rf", lambda value: value + 1, 3) == 4
    assert get_collector().events() == []


# ─────────────────────────────────────────────────────────────────────────────
# Fake-clock timings and counters
# ─────────────────────────────────────────────────────────────────────────────

def test_fake_clock_records_monotonic_duration_and_counters(clock):
    with correlation_scope("corr-1"):
        with span("weather.current", provider="Open-Meteo"):
            clock.advance(0.025)
        with span("model.rf"):
            clock.advance(0.010)
        with span("model.rf"):
            clock.advance(0.015)

    events = _enabled_events()
    assert [event["name"] for event in events] == [
        "weather.current", "model.rf", "model.rf",
    ]
    assert events[0]["duration_ms"] == pytest.approx(25.0)
    assert events[1]["duration_ms"] == pytest.approx(10.0)
    assert events[2]["duration_ms"] == pytest.approx(15.0)
    assert {event["correlation_id"] for event in events} == {"corr-1"}

    metrics = get_collector().metrics()
    assert metrics["weather.current"]["ok"]["count"] == 1
    assert metrics["weather.current"]["ok"]["total_ms"] == pytest.approx(25.0)
    assert metrics["model.rf"]["ok"]["count"] == 2
    assert metrics["model.rf"]["ok"]["min_ms"] == pytest.approx(10.0)
    assert metrics["model.rf"]["ok"]["max_ms"] == pytest.approx(15.0)
    assert get_collector().counter("model.rf", "ok") == 2


def test_failed_span_records_outcome_without_swallowing_errors(clock):
    with pytest.raises(RuntimeError, match="boom"):
        with span("model.rf"):
            clock.advance(0.004)
            raise RuntimeError("boom")

    event = _enabled_events()[0]
    assert event["outcome"] == "error"
    assert event["duration_ms"] == pytest.approx(4.0)
    assert event["attributes"]["error_type"] == "RuntimeError"
    assert get_collector().counter("model.rf", "error") == 1


def test_explicit_fail_outcome_is_counted(clock):
    with span("weather.forecast") as timed:
        clock.advance(0.002)
        timed.fail("not_found")
    assert _enabled_events()[0]["outcome"] == "not_found"
    assert get_collector().counter("weather.forecast", "not_found") == 1


# ─────────────────────────────────────────────────────────────────────────────
# Redaction
# ─────────────────────────────────────────────────────────────────────────────

def test_redact_text_strips_secrets_recipients_and_coordinates():
    raw = (
        f"api_key={API_KEY} contact {EMAIL} phone {PHONE} "
        f"at {COORD_QUERY}"
    )
    cleaned = redact_text(raw)
    assert API_KEY not in cleaned
    assert EMAIL not in cleaned
    assert PHONE not in cleaned
    assert COORD_QUERY not in cleaned
    assert REDACTED in cleaned
    assert REDACTED_EMAIL in cleaned
    assert REDACTED_PHONE in cleaned
    assert REDACTED_LOCATION in cleaned


def test_redact_value_drops_sensitive_keys():
    cleaned = redact_value({
        "api_key": API_KEY,
        "email": EMAIL,
        "phone": PHONE,
        "lat": 30.7346,
        "lon": 79.0669,
        "query": COORD_QUERY,
        "provider": "Open-Meteo",
        "nested": {"recipient": EMAIL, "note": f"mail {EMAIL}"},
    })
    _assert_no_secrets(cleaned)
    assert cleaned["provider"] == "Open-Meteo"
    assert cleaned["lat"] == REDACTED
    assert cleaned["nested"]["recipient"] == REDACTED


def test_events_and_export_do_not_leak_sensitive_attributes(clock, tmp_path):
    with span(
        "weather.current",
        api_key=API_KEY,
        email=EMAIL,
        phone=PHONE,
        query=COORD_QUERY,
        latitude=30.7346,
        longitude=79.0669,
        note=f"lookup {COORD_QUERY} for {EMAIL}",
    ):
        clock.advance(0.001)

    events = _enabled_events()
    _assert_no_secrets(events)
    exported = export_json(tmp_path / "diag.json")
    _assert_no_secrets(exported)
    written = Path(tmp_path / "diag.json").read_text(encoding="utf-8")
    _assert_no_secrets(written)
    assert json.loads(exported)["events"][0]["name"] == "weather.current"


def test_query_kind_classifies_without_keeping_the_query():
    assert query_kind(COORD_QUERY) == "coordinates"
    assert query_kind("Dehradun") == "name"
    assert query_kind(None) == "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Bounded storage and concurrency
# ─────────────────────────────────────────────────────────────────────────────

def test_event_buffer_evicts_oldest_when_full(clock):
    configure(enabled=True, clock=clock, max_events=3, max_metric_keys=16)
    for index in range(5):
        with span("weather.current", step=index):
            clock.advance(0.001)

    collector = get_collector()
    events = collector.events()
    assert len(events) == 3
    assert [event["attributes"]["step"] for event in events] == [2, 3, 4]
    assert collector.events_evicted == 2
    assert collector.counter("weather.current", "ok") == 5


def test_metric_key_cap_drops_new_outcomes(clock):
    configure(enabled=True, clock=clock, max_events=32, max_metric_keys=2)
    with span("stage.a") as timed:
        timed.fail("one")
    with span("stage.b") as timed:
        timed.fail("two")
    with span("stage.c") as timed:
        timed.fail("three")

    collector = get_collector()
    assert collector.metrics_dropped == 1
    assert collector.counter("stage.a", "one") == 1
    assert collector.counter("stage.b", "two") == 1
    assert collector.counter("stage.c", "three") == 0
    assert len(collector.events()) == 3


def test_concurrent_updates_keep_counts_consistent():
    configure(enabled=True, max_events=1000, max_metric_keys=16)
    workers = 8
    per_worker = 50

    def worker():
        for _ in range(per_worker):
            with span("concurrent.work"):
                pass

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    collector = get_collector()
    expected = workers * per_worker
    assert collector.counter("concurrent.work", "ok") == expected
    assert len(collector.events()) == expected
    assert collector.events_evicted == 0


def test_concurrent_updates_respect_event_cap():
    configure(enabled=True, max_events=40, max_metric_keys=8)
    workers = 6
    per_worker = 30

    def worker():
        for _ in range(per_worker):
            with span("concurrent.cap"):
                pass

    threads = [threading.Thread(target=worker) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    collector = get_collector()
    total = workers * per_worker
    assert len(collector.events()) == 40
    assert collector.events_evicted == total - 40
    assert collector.counter("concurrent.cap", "ok") == total


# ─────────────────────────────────────────────────────────────────────────────
# Instrumented weather, features and models
# ─────────────────────────────────────────────────────────────────────────────

def _open_meteo_service(routes, log=None):
    return WeatherService(
        OpenMeteoProvider(http=RouteHttp(routes)),
        log=log or (lambda *_: None),
    )


def test_weather_success_emits_provider_events_without_coordinates(clock):
    service = _open_meteo_service({
        FORECAST_URL: OPEN_METEO_CURRENT,
        ELEVATION_URL: {"elevation": [3583]},
    })
    result = service.current_weather(COORD_QUERY)
    assert result is not None
    assert result["lat"] == pytest.approx(30.7346)

    events = _enabled_events()
    names = [event["name"] for event in events]
    assert "weather.provider" in names
    assert "weather.elevation" in names
    assert "weather.current" in names
    current = [event for event in events if event["name"] == "weather.current"][0]
    assert current["outcome"] == "ok"
    assert current["attributes"]["query_kind"] == "coordinates"
    _assert_no_secrets(events)
    _assert_no_secrets(export_json())


def test_weather_failure_emits_useful_event_without_secrets(clock):
    logs = []
    service = WeatherService(
        OpenMeteoProvider(http=RouteHttp({
            GEOCODING_URL: GEOCODE,
            FORECAST_URL: requests.Timeout(
                f"slow {COORD_QUERY} key={API_KEY} {EMAIL}"
            ),
            ELEVATION_URL: {"elevation": [640]},
        })),
        WeatherAPIProvider(API_KEY, http=RouteHttp({
            WA_CURRENT_URL: requests.Timeout(
                f"WeatherAPI timeout {COORD_QUERY} {API_KEY} {PHONE}"
            ),
        })),
        log=logs.append,
    )
    assert service.current_weather(COORD_QUERY) is None

    events = _enabled_events()
    outcomes = {(event["name"], event["outcome"]) for event in events}
    assert ("weather.provider", "timeout") in outcomes
    assert ("weather.current", "unavailable") in outcomes
    _assert_no_secrets(events)
    _assert_no_secrets(logs)
    _assert_no_secrets(export_json())
    assert any("retrying with Open-Meteo fallback" in message for message in logs)


def test_feature_construction_and_contract_failure_are_instrumented(clock):
    from datetime import datetime

    frame = tabular_features(
        latitude=30.73,
        longitude=79.07,
        precip_mm=12.0,
        when=datetime(2026, 8, 14, 15, 30),
        rain_lags_mm=(3.0, 1.5, 0.0),
        humidity_pct=90.0,
        pressure_hpa=995.0,
        wind_ms=2.0,
        temp_c=9.0,
        pressure_delta_hpa=-1.0,
        humidity_delta_pct=2.0,
    )
    assert list(frame.columns)
    rainfall_sequence(12.0, 3.0, 1.5, 0.0)

    with pytest.raises(FeatureContractError):
        tabular_features(
            latitude=30.73,
            longitude=79.07,
            precip_mm=12.0,
            when=datetime(2026, 8, 14, 15, 30),
            rain_lags_mm=(3.0, 1.5),
            humidity_pct=90.0,
            pressure_hpa=995.0,
            wind_ms=2.0,
            temp_c=9.0,
            pressure_delta_hpa=-1.0,
            humidity_delta_pct=2.0,
        )

    events = _enabled_events()
    assert get_collector().counter("features.tabular", "ok") == 1
    assert get_collector().counter("features.rainfall_sequence", "ok") == 1
    assert get_collector().counter("features.tabular", "contract_error") == 1
    _assert_no_secrets(events)
    for event in events:
        assert "30.73" not in _dump(event)
        assert "79.07" not in _dump(event)


def test_model_observe_call_records_duration(clock):
    def fake_predict(frame):
        clock.advance(0.008)
        return [[0.2, 0.8]]

    result = observe_call("model.rf", fake_predict, "frame")
    assert result == [[0.2, 0.8]]
    event = _enabled_events()[0]
    assert event["name"] == "model.rf"
    assert event["outcome"] == "ok"
    assert event["duration_ms"] == pytest.approx(8.0)


def test_default_caps_are_positive():
    assert DEFAULT_MAX_EVENTS >= 1
