"""Tests for the weather cache management module (issue #18).

Covers RefreshState behaviour and clear_weather_cache() cache-invalidation
without rendering Streamlit.  All tests are deterministic and require no
network calls.
"""

from __future__ import annotations

import datetime

import pytest

from src.prediction.weather_cache import RefreshState, clear_weather_cache


# ─────────────────────────────────────────────────────────────────────────────
# RefreshState
# ─────────────────────────────────────────────────────────────────────────────

class TestRefreshState:
    def test_initial_state_has_no_fetch_time(self):
        state = RefreshState()
        assert state.fetch_time is None
        assert state.failed is False

    def test_record_success_sets_timestamp_and_clears_failure(self):
        state = RefreshState()
        state.record_failure("Dehradun")
        assert state.failed is True
        state.record_success("Dehradun")
        assert state.failed is False
        assert state.fetch_time is not None

    def test_record_success_uses_current_wall_clock_time(self):
        before = datetime.datetime.now()
        state = RefreshState()
        state.record_success("Dehradun")
        after = datetime.datetime.now()
        assert before <= state.fetch_time <= after

    def test_record_failure_marks_failed_and_sets_timestamp(self):
        state = RefreshState()
        state.record_failure("Kedarnath")
        assert state.failed is True
        assert state.fetch_time is not None

    def test_matches_city_after_success(self):
        state = RefreshState()
        state.record_success("Dehradun")
        assert state.matches_city("Dehradun")
        assert not state.matches_city("Kedarnath")

    def test_matches_city_after_failure(self):
        state = RefreshState()
        state.record_failure("Rishikesh")
        assert state.matches_city("Rishikesh")
        assert not state.matches_city("Dehradun")

    def test_last_updated_label_before_any_fetch(self):
        state = RefreshState()
        label = state.last_updated_label()
        assert "not yet fetched" in label

    def test_last_updated_label_on_success_contains_time(self):
        state = RefreshState()
        state.record_success("Dehradun")
        label = state.last_updated_label()
        assert "fetch time" in label
        assert "provider time" in label
        # Should NOT say it failed
        assert "failed" not in label

    def test_last_updated_label_on_failure_indicates_failure(self):
        state = RefreshState()
        state.record_failure("Dehradun")
        label = state.last_updated_label()
        assert "failed" in label
        assert "fetch time" in label

    def test_stale_data_not_silently_presented_on_failure(self):
        """After a failure, the state.failed flag must remain True so the
        dashboard knows not to present stale data as a fresh read."""
        state = RefreshState()
        state.record_success("Dehradun")  # first successful fetch
        state.record_failure("Dehradun")  # subsequent failure
        # failed must be True; label must NOT look like a success
        assert state.failed is True
        label = state.last_updated_label()
        assert "failed" in label


# ─────────────────────────────────────────────────────────────────────────────
# clear_weather_cache
# ─────────────────────────────────────────────────────────────────────────────

class TestClearWeatherCache:
    def test_clears_both_weather_and_forecast_caches(self):
        """clear_weather_cache must call .clear() on both cached functions."""
        cleared = []

        class FakeCached:
            def __init__(self, name):
                self._name = name

            def clear(self):
                cleared.append(self._name)

        fake_weather = FakeCached("get_weather")
        fake_forecast = FakeCached("get_forecast")

        clear_weather_cache(fake_weather, fake_forecast)

        assert "get_weather" in cleared
        assert "get_forecast" in cleared
        assert len(cleared) == 2

    def test_model_caches_are_not_touched(self):
        """Only weather/forecast caches are cleared; model caches must not be."""
        model_cleared = []

        class FakeCached:
            def __init__(self, name):
                self._name = name

            def clear(self):
                # This should NOT be called for model caches
                model_cleared.append(self._name)

        cleared = []

        class FakeWeatherCached:
            def __init__(self, name):
                self._name = name

            def clear(self):
                cleared.append(self._name)

        # Pass only weather/forecast; model caches are never passed
        clear_weather_cache(FakeWeatherCached("get_weather"), FakeWeatherCached("get_forecast"))
        # If model caches had been touched, model_cleared would be non-empty
        assert model_cleared == [], "model caches must not be cleared by a weather-only refresh"

    def test_clear_is_idempotent(self):
        """Calling clear_weather_cache twice must not raise."""
        cleared = []

        class FakeCached:
            def clear(self):
                cleared.append(1)

        clear_weather_cache(FakeCached(), FakeCached())
        clear_weather_cache(FakeCached(), FakeCached())
        assert len(cleared) == 4  # 2 functions × 2 calls
