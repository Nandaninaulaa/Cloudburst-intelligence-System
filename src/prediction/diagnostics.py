"""Local structured diagnostics for weather, features, inference and rendering.

CloudBurst can fail or slow down independently in weather retrieval, feature
construction, model execution and dashboard rendering. This module records
structured events with correlation IDs, monotonic durations and outcome codes
so those stages can be distinguished during local troubleshooting.

Design constraints
------------------
* 100% local: Python standard library only. No external telemetry.
* Disabled by default. Set ``CLOUDBURST_DIAGNOSTICS=1`` (or call
  :func:`configure`) to record events. When disabled, :func:`span` is a
  shared no-op and callers keep their existing return values.
* Bounded in-memory storage with a hard event cap and a metric-key cap.
* Thread-safe updates guarded by a lock.
* Credentials, recipient details and precise locations are redacted from
  events, exported JSON and helper log text.

The monotonic clock is injectable so tests can freeze durations.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, Iterator, Mapping, Optional, Union

Clock = Callable[[], float]
PathLike = Union[str, Path]

ENV_FLAG = "CLOUDBURST_DIAGNOSTICS"
DEFAULT_MAX_EVENTS = 256
DEFAULT_MAX_METRIC_KEYS = 128
REDACTED = "[redacted]"
REDACTED_EMAIL = "[redacted-email]"
REDACTED_PHONE = "[redacted-phone]"
REDACTED_LOCATION = "[redacted-location]"

_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})

_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{7,15}|\d{3}[-.\s]\d{3}[-.\s]\d{4})(?!\w)"
)
_COORD_PAIR_RE = re.compile(
    r"(?<![\d.])(-?\d{1,3}\.\d+)\s*,\s*(-?\d{1,3}\.\d+)(?![\d.])"
)
_SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b(api[_-]?key|token|password|passwd|secret|authorization|"
    r"auth|credential|sender_pass|twilio_auth)\s*[=:]\s*\S+"
)

_SECRET_KEY_RE = re.compile(
    r"(api[_-]?key|token|password|passwd|secret|authorization|auth|"
    r"credential|sender_pass|twilio)",
    re.IGNORECASE,
)
_LOCATION_KEYS = frozenset({
    "lat", "lon", "latitude", "longitude", "coordinates", "coord",
    "query", "city", "location", "location_name", "place",
})
_RECIPIENT_KEYS = frozenset({
    "email", "emails", "recipient", "recipients", "phone", "sms",
    "sms_to", "to", "to_number", "sender", "sender_email",
})

_correlation_id: ContextVar[Optional[str]] = ContextVar(
    "cloudburst_correlation_id", default=None
)


def env_diagnostics_enabled(value: Optional[str] = None) -> bool:
    """True when the opt-in environment flag is set to a truthy value."""
    raw = os.getenv(ENV_FLAG, "") if value is None else value
    return raw.strip().lower() in _TRUE_VALUES


def query_kind(query: object) -> str:
    """Classify a weather query without retaining the original text.

    Returns ``"coordinates"`` for ``"lat,lon"`` strings and ``"name"``
    otherwise. The query itself is never stored.
    """
    if not isinstance(query, str):
        return "unknown"
    parts = query.split(",", maxsplit=1)
    if len(parts) != 2:
        return "name"
    try:
        float(parts[0].strip())
        float(parts[1].strip())
    except ValueError:
        return "name"
    return "coordinates"


def redact_text(value: str) -> str:
    """Remove secrets, recipient details and precise locations from text."""
    redacted = _SECRET_ASSIGN_RE.sub(
        lambda match: f"{match.group(1)}={REDACTED}", value
    )
    redacted = _EMAIL_RE.sub(REDACTED_EMAIL, redacted)
    redacted = _PHONE_RE.sub(REDACTED_PHONE, redacted)
    redacted = _COORD_PAIR_RE.sub(REDACTED_LOCATION, redacted)
    return redacted


def _is_sensitive_key(key: str) -> bool:
    lowered = key.strip().lower()
    if lowered in _LOCATION_KEYS or lowered in _RECIPIENT_KEYS:
        return True
    return _SECRET_KEY_RE.search(lowered) is not None


def redact_value(value: Any, key: Optional[str] = None) -> Any:
    """Return a JSON-safe copy of ``value`` with sensitive data removed."""
    if key is not None and _is_sensitive_key(key):
        return REDACTED
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, Mapping):
        return {
            str(item_key): redact_value(item_value, str(item_key))
            for item_key, item_value in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_value(item) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_text(str(value))


def new_correlation_id() -> str:
    """Return a random correlation ID for one troubleshooting session."""
    return uuid.uuid4().hex


def current_correlation_id() -> str:
    """Return the active correlation ID, creating one if none is set."""
    existing = _correlation_id.get()
    if existing:
        return existing
    created = new_correlation_id()
    _correlation_id.set(created)
    return created


@contextmanager
def correlation_scope(correlation_id: Optional[str] = None) -> Iterator[str]:
    """Bind a correlation ID for nested diagnostic spans.

    Nested scopes reuse the active ID unless an explicit ID is supplied, so
    a weather lookup started inside a watchlist prediction stays correlated
    with the surrounding feature and model events.
    """
    existing = _correlation_id.get()
    if correlation_id is None and existing:
        yield existing
        return
    assigned = correlation_id or new_correlation_id()
    token = _correlation_id.set(assigned)
    try:
        yield assigned
    finally:
        _correlation_id.reset(token)


@dataclass(frozen=True)
class DiagnosticEvent:
    """One structured diagnostic event after redaction."""

    correlation_id: str
    name: str
    outcome: str
    duration_ms: float
    started_at: float
    attributes: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "correlation_id": self.correlation_id,
            "name": self.name,
            "outcome": self.outcome,
            "duration_ms": self.duration_ms,
            "started_at": self.started_at,
            "attributes": dict(self.attributes),
        }


@dataclass
class _MetricBucket:
    count: int = 0
    total_ms: float = 0.0
    min_ms: float = 0.0
    max_ms: float = 0.0

    def add(self, duration_ms: float) -> None:
        if self.count == 0:
            self.min_ms = duration_ms
            self.max_ms = duration_ms
        else:
            if duration_ms < self.min_ms:
                self.min_ms = duration_ms
            if duration_ms > self.max_ms:
                self.max_ms = duration_ms
        self.count += 1
        self.total_ms += duration_ms

    def as_dict(self) -> Dict[str, float]:
        return {
            "count": self.count,
            "total_ms": self.total_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
        }


class _NoOpSpan:
    """Shared span used when diagnostics are disabled."""

    def ok(self, **_attrs: Any) -> None:
        return None

    def fail(self, _outcome: str, **_attrs: Any) -> None:
        return None

    def __enter__(self) -> "_NoOpSpan":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> bool:
        return False


_NOOP_SPAN = _NoOpSpan()


class Span:
    """Timed diagnostic span that records one event on exit."""

    def __init__(
        self,
        collector: "DiagnosticsCollector",
        name: str,
        attributes: Mapping[str, Any],
    ):
        self._collector = collector
        self._name = name
        self._attributes = dict(attributes)
        self._outcome: Optional[str] = None
        self._started_at = 0.0
        self._closed = False

    def ok(self, **attrs: Any) -> None:
        self._outcome = "ok"
        self._attributes.update(attrs)

    def fail(self, outcome: str, **attrs: Any) -> None:
        self._outcome = outcome
        self._attributes.update(attrs)

    def __enter__(self) -> "Span":
        self._started_at = self._collector.clock()
        return self

    def __exit__(self, exc_type, exc, _tb) -> bool:
        if self._closed:
            return False
        self._closed = True
        duration_ms = max(0.0, (self._collector.clock() - self._started_at) * 1000.0)
        if exc_type is not None:
            outcome = self._outcome or outcome_for_exception(exc)
            self._attributes.setdefault("error_type", exc_type.__name__)
        else:
            outcome = self._outcome or "ok"
        self._collector.record(
            name=self._name,
            outcome=outcome,
            duration_ms=duration_ms,
            started_at=self._started_at,
            attributes=self._attributes,
        )
        return False


def outcome_for_exception(exc: BaseException) -> str:
    """Map a raised exception to a stable outcome code."""
    name = type(exc).__name__
    if name == "LocationNotFoundError":
        return "not_found"
    if name == "ProviderTimeoutError":
        return "timeout"
    if name == "FeatureContractError":
        return "contract_error"
    if name.endswith("WeatherProviderError") or name.startswith("Provider"):
        return "provider_error"
    return "error"


class DiagnosticsCollector:
    """Thread-safe, bounded in-memory store for local diagnostic events."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        clock: Clock = time.perf_counter,
        max_events: int = DEFAULT_MAX_EVENTS,
        max_metric_keys: int = DEFAULT_MAX_METRIC_KEYS,
    ):
        if max_events < 1:
            raise ValueError("max_events must be at least 1")
        if max_metric_keys < 1:
            raise ValueError("max_metric_keys must be at least 1")
        self.enabled = bool(enabled)
        self.clock = clock
        self.max_events = int(max_events)
        self.max_metric_keys = int(max_metric_keys)
        self._lock = threading.Lock()
        self._events: Deque[DiagnosticEvent] = deque(maxlen=self.max_events)
        self._metrics: Dict[str, Dict[str, _MetricBucket]] = {}
        self._metric_keys = 0
        self.events_evicted = 0
        self.metrics_dropped = 0

    def span(self, name: str, **attributes: Any) -> Union[Span, _NoOpSpan]:
        if not self.enabled:
            return _NOOP_SPAN
        return Span(self, name, attributes)

    def record(
        self,
        *,
        name: str,
        outcome: str,
        duration_ms: float,
        started_at: float,
        attributes: Optional[Mapping[str, Any]] = None,
    ) -> Optional[DiagnosticEvent]:
        if not self.enabled:
            return None
        event = DiagnosticEvent(
            correlation_id=current_correlation_id(),
            name=redact_text(str(name)),
            outcome=redact_text(str(outcome)),
            duration_ms=float(duration_ms),
            started_at=float(started_at),
            attributes=redact_value(dict(attributes or {})),
        )
        metric_key = (event.name, event.outcome)
        with self._lock:
            if len(self._events) == self.max_events:
                self.events_evicted += 1
            self._events.append(event)
            by_outcome = self._metrics.setdefault(event.name, {})
            bucket = by_outcome.get(event.outcome)
            if bucket is None:
                if self._metric_keys >= self.max_metric_keys:
                    self.metrics_dropped += 1
                else:
                    bucket = _MetricBucket()
                    by_outcome[event.outcome] = bucket
                    self._metric_keys += 1
            if bucket is not None:
                bucket.add(event.duration_ms)
        return event

    def events(self) -> list:
        with self._lock:
            return [event.as_dict() for event in self._events]

    def metrics(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        with self._lock:
            snapshot: Dict[str, Dict[str, Dict[str, float]]] = {}
            for name, outcomes in self._metrics.items():
                snapshot[name] = {
                    outcome: bucket.as_dict()
                    for outcome, bucket in outcomes.items()
                }
            return snapshot

    def snapshot(self) -> Dict[str, Any]:
        """Return a redacted copy of events, metrics and cap counters."""
        with self._lock:
            payload = {
                "enabled": self.enabled,
                "events": [event.as_dict() for event in self._events],
                "metrics": {
                    name: {
                        outcome: bucket.as_dict()
                        for outcome, bucket in outcomes.items()
                    }
                    for name, outcomes in self._metrics.items()
                },
                "events_evicted": self.events_evicted,
                "metrics_dropped": self.metrics_dropped,
                "max_events": self.max_events,
                "max_metric_keys": self.max_metric_keys,
            }
        return redact_value(payload)

    def export_json(self, path: Optional[PathLike] = None) -> str:
        """Serialize the current snapshot as JSON, optionally writing a file."""
        text = json.dumps(self.snapshot(), indent=2, sort_keys=True)
        if path is not None:
            Path(path).write_text(text + "\n", encoding="utf-8")
        return text

    def counter(self, name: str, outcome: str) -> int:
        with self._lock:
            bucket = self._metrics.get(name, {}).get(outcome)
            return 0 if bucket is None else bucket.count


_collector = DiagnosticsCollector(enabled=env_diagnostics_enabled())


def get_collector() -> DiagnosticsCollector:
    """Return the process-wide diagnostics collector."""
    return _collector


def is_enabled() -> bool:
    return _collector.enabled


def configure(
    *,
    enabled: Optional[bool] = None,
    clock: Optional[Clock] = None,
    max_events: Optional[int] = None,
    max_metric_keys: Optional[int] = None,
) -> DiagnosticsCollector:
    """Replace the process-wide collector. Intended for tests and local opt-in."""
    global _collector
    current = _collector
    _collector = DiagnosticsCollector(
        enabled=current.enabled if enabled is None else enabled,
        clock=current.clock if clock is None else clock,
        max_events=current.max_events if max_events is None else max_events,
        max_metric_keys=(
            current.max_metric_keys if max_metric_keys is None else max_metric_keys
        ),
    )
    return _collector


def reset_diagnostics() -> DiagnosticsCollector:
    """Restore default-off (or env-enabled) diagnostics and clear stored events."""
    global _collector
    _collector = DiagnosticsCollector(enabled=env_diagnostics_enabled())
    _correlation_id.set(None)
    return _collector


def span(name: str, **attributes: Any) -> Union[Span, _NoOpSpan]:
    """Start a diagnostic span, or a no-op when diagnostics are disabled."""
    return _collector.span(name, **attributes)


def observe_call(name: str, func: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Run ``func`` and record a span named ``name`` around the call."""
    with span(name) as current:
        result = func(*args, **kwargs)
        current.ok()
        return result


def export_json(path: Optional[PathLike] = None) -> str:
    """Export the process-wide snapshot as JSON."""
    return _collector.export_json(path)
