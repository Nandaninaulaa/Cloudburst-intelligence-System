"""Weather cache management for the Streamlit dashboard (issue #18).

This module provides helpers that:

* Invalidate only weather and forecast cache entries when the user
  requests a manual refresh, without touching model caches or
  reloading trained model artifacts.
* Record a fetch timestamp (wall-clock time, labelled as "fetch time"
  not provider time) so the UI can show a last-updated indicator.
* Expose a lightweight refresh-state container so tests can verify
  cache invalidation and timestamp behaviour without rendering Streamlit.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field
from typing import Optional


# ─────────────────────────────────────────────────────────────────────────────
# Refresh state
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RefreshState:
    """Tracks the timestamp and outcome of the most recent weather fetch.

    ``fetch_time`` is the wall-clock time at which the fetch was initiated,
    not the observation time reported by the provider (which is not always
    available).  The dashboard should label it as "fetch time" to avoid
    implying it reflects the age of the meteorological observation.

    ``failed`` is True when the last refresh attempt did not return usable
    data.  Stale data is never silently presented as newly updated when
    ``failed`` is True.
    """

    fetch_time: Optional[datetime.datetime] = None
    failed: bool = False
    _city: str = field(default="", repr=False)

    def record_success(self, city: str) -> None:
        """Mark a successful fetch for *city* at the current wall-clock time."""
        self.fetch_time = datetime.datetime.now()
        self.failed = False
        self._city = city

    def record_failure(self, city: str) -> None:
        """Mark a failed refresh; the fetch time is updated but ``failed`` is True."""
        self.fetch_time = datetime.datetime.now()
        self.failed = True
        self._city = city

    def matches_city(self, city: str) -> bool:
        return self._city == city

    def last_updated_label(self) -> str:
        """Human-readable last-updated string for display in the dashboard."""
        if self.fetch_time is None:
            return "not yet fetched"
        ts = self.fetch_time.strftime("%H:%M:%S")
        if self.failed:
            return f"fetch failed at {ts} (fetch time, not provider time)"
        return f"{ts} (fetch time, not provider time)"


# ─────────────────────────────────────────────────────────────────────────────
# Cache invalidation helpers
# ─────────────────────────────────────────────────────────────────────────────

def clear_weather_cache(get_weather_fn, get_forecast_fn) -> None:
    """Invalidate cached weather and forecast data for the given cached functions.

    Only the two Streamlit ``@st.cache_data`` weather functions are cleared.
    Model caches (``@st.cache_resource``) are intentionally NOT touched so
    that a weather-only refresh does not reload trained model artifacts.

    ``get_weather_fn`` and ``get_forecast_fn`` must expose a ``clear()``
    method (the standard interface for ``@st.cache_data`` decorated functions).
    """
    get_weather_fn.clear()
    get_forecast_fn.clear()
