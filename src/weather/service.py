"""Provider selection, consensus blending and the dashboard data contract.

The Streamlit app calls :class:`WeatherService` and never talks to a provider
directly. Provider selection and the consensus rules are:

* No usable ``WEATHER_API_KEY``: Open-Meteo supplies current conditions,
  forecast and elevation.
* Key configured: WeatherAPI supplies current conditions and forecast. An
  Open-Meteo sample at the same coordinates then provides the 3-hour pressure
  and humidity trends and an 80/20 (Open-Meteo/WeatherAPI) blend for humidity,
  pressure and wind. Temperature and precipitation stay 100% WeatherAPI. If the
  sample fails, WeatherAPI values are used alone and ``consensus`` is False.
* WeatherAPI failure (issue #5): if WeatherAPI raises any WeatherProviderError,
  the service retries the request with Open-Meteo and sets ``source`` to
  ``"Open-Meteo (fallback)"`` so the dashboard can display a degraded-state
  indicator. Neither provider succeeding returns None.
"""

from typing import Callable, Dict, List, Optional

import requests

from src.prediction.diagnostics import query_kind, redact_text, span

from .errors import (
    LocationNotFoundError,
    ProviderTimeoutError,
    WeatherProviderError,
)
from .models import ConsensusSample, CurrentObservation, HourlyForecast
from .open_meteo import OpenMeteoProvider
from .weatherapi import WeatherAPIProvider, is_configured_api_key

PLACEHOLDER = "—"

Log = Callable[[str], None]


def _provider_outcome(error: WeatherProviderError) -> str:
    """Stable diagnostic outcome for a provider failure."""
    if isinstance(error, LocationNotFoundError):
        return "not_found"
    if isinstance(error, ProviderTimeoutError):
        return "timeout"
    return "provider_error"


def _or_placeholder(value):
    return PLACEHOLDER if value is None else value


def _pick(sample_value, fallback):
    return fallback if sample_value is None else sample_value


def observation_to_dashboard(
    observation: CurrentObservation,
    elevation,
    pressure_delta=0,
    humidity_delta=0,
    consensus: bool = False,
    source: Optional[str] = None,
) -> Dict:
    """The ``wx`` dict consumed by the dashboard and the prediction pipeline.

    ``source`` identifies which provider actually supplied the data:
    ``"WeatherAPI"``, ``"Open-Meteo"``, or ``"Open-Meteo (fallback)"`` when
    WeatherAPI failed and Open-Meteo was used as the fallback (issue #5).
    """
    location = observation.location
    return {
        "precip": round(observation.precipitation_mm, 2),
        "temp": round(observation.temperature_c, 1),
        "humidity": round(observation.humidity_pct, 1),
        "pressure": round(observation.pressure_hpa, 1),
        "wind": round(observation.wind_speed_ms, 2),
        "pressure_delta": pressure_delta,
        "humidity_delta": humidity_delta,
        "wind_dir": _or_placeholder(observation.wind_direction),
        "feelslike": observation.feels_like_c,
        "vis": _or_placeholder(observation.visibility_km),
        "uv": _or_placeholder(observation.uv_index),
        "cloud": _or_placeholder(observation.cloud_cover_pct),
        "condition": observation.condition,
        "lat": location.latitude,
        "lon": location.longitude,
        "elevation": elevation,
        "name": location.name,
        "country": location.country,
        "consensus": consensus,
        "source": source,
    }


def forecast_to_dashboard(hours: List[HourlyForecast]) -> List[Dict]:
    """The forecast rows used by the trend chart: ``HH:MM`` labels as before."""
    return [
        {"time": hour.local_time[-5:], "precip": hour.precipitation_mm, "humidity": hour.humidity_pct}
        for hour in hours
    ]


def apply_consensus(observation: CurrentObservation, sample: ConsensusSample) -> Dict:
    """Blends an Open-Meteo sample into a WeatherAPI observation.

    Returns the blended values and trend deltas. Deltas use the Open-Meteo
    current value minus its value ~3 hours earlier, falling back to the
    WeatherAPI value when Open-Meteo did not report a current value.
    """
    humidity = observation.humidity_pct
    pressure = observation.pressure_hpa
    wind = observation.wind_speed_ms

    pressure_delta = 0
    humidity_delta = 0
    if sample.pressure_3h_ago_hpa is not None:
        pressure_delta = round(_pick(sample.pressure_hpa, pressure) - sample.pressure_3h_ago_hpa, 2)
    if sample.humidity_3h_ago_pct is not None:
        humidity_delta = round(_pick(sample.humidity_pct, humidity) - sample.humidity_3h_ago_pct, 2)

    # Temperature and precipitation intentionally stay WeatherAPI-only: Open-Meteo's
    # coarse model grid is strongly biased in narrow Himalayan valleys.
    blended_humidity = (humidity * 0.20) + (_pick(sample.humidity_pct, humidity) * 0.80)
    blended_pressure = (pressure * 0.20) + (_pick(sample.pressure_hpa, pressure) * 0.80)
    sample_wind = _pick(sample.wind_speed_kmh, wind * 3.6) / 3.6  # km/h -> m/s
    blended_wind = (wind * 0.20) + (sample_wind * 0.80)

    return {
        "humidity_pct": blended_humidity,
        "pressure_hpa": blended_pressure,
        "wind_speed_ms": blended_wind,
        "pressure_delta": pressure_delta,
        "humidity_delta": humidity_delta,
    }


class WeatherService:
    def __init__(self, open_meteo: OpenMeteoProvider,
                 weatherapi: Optional[WeatherAPIProvider] = None, log: Log = print):
        self.open_meteo = open_meteo
        self.weatherapi = weatherapi
        self._log = log

    def log(self, message: str) -> None:
        """Write a provider log line after redacting secrets and locations."""
        self._log(redact_text(str(message)))

    @property
    def primary_provider(self) -> str:
        return "WeatherAPI" if self.weatherapi is not None else "Open-Meteo"

    def elevation(self, latitude, longitude):
        """Elevation in metres, or 0 when the lookup fails (optional enrichment)."""
        with span("weather.elevation", provider="Open-Meteo") as timed:
            try:
                value = self.open_meteo.elevation(latitude, longitude)
            except WeatherProviderError as error:
                self.log(f"Elevation lookup failed: {error}")
                timed.fail(_provider_outcome(error), error_type=type(error).__name__)
                return 0
            timed.ok()
            return value

    def current_weather(self, query: str) -> Optional[Dict]:
        """Dashboard ``wx`` dict for a city name or ``"lat,lon"``; None on failure.

        When WeatherAPI is configured but raises a WeatherProviderError,
        Open-Meteo is used as a fallback and the returned dict carries
        ``source="Open-Meteo (fallback)"`` so the dashboard can show a
        degraded-state indicator.  Neither provider succeeding returns None.
        """
        with span(
            "weather.current",
            provider=self.primary_provider,
            query_kind=query_kind(query),
        ) as timed:
            if self.weatherapi is None:
                result = self._open_meteo_current(query)
            else:
                result = self._weatherapi_current(query)
            if result is None:
                timed.fail("unavailable")
            else:
                timed.ok(
                    source=result.get("source"),
                    consensus=bool(result.get("consensus")),
                )
            return result

    def forecast(self, query: str) -> List[Dict]:
        """Dashboard forecast rows; an empty list on failure.

        When WeatherAPI is configured but raises a WeatherProviderError,
        Open-Meteo is used as the fallback source for forecast data.
        """
        with span(
            "weather.forecast",
            provider=self.primary_provider,
            query_kind=query_kind(query),
        ) as timed:
            try:
                if self.weatherapi is not None:
                    hours = self.weatherapi.hourly_forecast(query)
                else:
                    hours = self.open_meteo.hourly_forecast(
                        self.open_meteo.resolve_location(query)
                    )
            except LocationNotFoundError:
                timed.fail("not_found")
                return []
            except WeatherProviderError as error:
                if self.weatherapi is not None:
                    # Primary (WeatherAPI) failed — retry with Open-Meteo
                    self.log(
                        f"Forecast error from primary provider: {error}; "
                        "retrying with Open-Meteo"
                    )
                    try:
                        hours = self.open_meteo.hourly_forecast(
                            self.open_meteo.resolve_location(query)
                        )
                    except LocationNotFoundError:
                        timed.fail("not_found", fallback=True)
                        return []
                    except WeatherProviderError as fallback_error:
                        self.log(
                            "Open-Meteo forecast fallback also failed: "
                            f"{fallback_error}"
                        )
                        timed.fail(
                            _provider_outcome(fallback_error),
                            fallback=True,
                            error_type=type(fallback_error).__name__,
                        )
                        return []
                    timed.ok(fallback=True, source="Open-Meteo (fallback)")
                    return forecast_to_dashboard(hours)
                self.log(f"Forecast error: {error}")
                timed.fail(_provider_outcome(error), error_type=type(error).__name__)
                return []
            timed.ok()
            return forecast_to_dashboard(hours)

    def _open_meteo_current(self, query: str, source: str = "Open-Meteo") -> Optional[Dict]:
        with span(
            "weather.provider",
            provider="Open-Meteo",
            operation="current",
            query_kind=query_kind(query),
            source=source,
        ) as timed:
            try:
                observation = self.open_meteo.current_conditions(
                    self.open_meteo.resolve_location(query)
                )
            except LocationNotFoundError:
                timed.fail("not_found")
                return None
            except WeatherProviderError as error:
                self.log(f"Open-Meteo weather error: {error}")
                timed.fail(_provider_outcome(error), error_type=type(error).__name__)
                return None
            timed.ok()

        location = observation.location
        pressure_delta = humidity_delta = 0
        if observation.pressure_3h_ago_hpa is not None:
            pressure_delta = round(observation.pressure_hpa - observation.pressure_3h_ago_hpa, 2)
        if observation.humidity_3h_ago_pct is not None:
            humidity_delta = round(observation.humidity_pct - observation.humidity_3h_ago_pct, 2)
        return observation_to_dashboard(
            observation,
            elevation=self.elevation(location.latitude, location.longitude),
            pressure_delta=pressure_delta,
            humidity_delta=humidity_delta,
            consensus=False,
            source=source,
        )

    def _weatherapi_current(self, query: str) -> Optional[Dict]:
        with span(
            "weather.provider",
            provider="WeatherAPI",
            operation="current",
            query_kind=query_kind(query),
        ) as timed:
            try:
                observation = self.weatherapi.current_conditions(query)
            except WeatherProviderError as error:
                self.log(
                    f"Primary weather API error: {error}; "
                    "retrying with Open-Meteo fallback"
                )
                timed.fail(
                    _provider_outcome(error),
                    fallback=True,
                    error_type=type(error).__name__,
                )
                return self._open_meteo_current(
                    query, source="Open-Meteo (fallback)"
                )
            timed.ok()

        location = observation.location
        pressure_delta = humidity_delta = 0
        consensus = False
        try:
            with span(
                "weather.provider",
                provider="Open-Meteo",
                operation="consensus",
            ) as timed:
                sample = self.open_meteo.consensus_sample(
                    location.latitude, location.longitude
                )
                timed.ok()
        except WeatherProviderError as error:
            self.log(
                "Open-Meteo consensus failed (continuing with WeatherAPI only): "
                f"{error}"
            )
        else:
            blended = apply_consensus(observation, sample)
            observation = CurrentObservation(**{
                **observation.__dict__,
                "humidity_pct": blended["humidity_pct"],
                "pressure_hpa": blended["pressure_hpa"],
                "wind_speed_ms": blended["wind_speed_ms"],
            })
            pressure_delta = blended["pressure_delta"]
            humidity_delta = blended["humidity_delta"]
            consensus = True

        return observation_to_dashboard(
            observation,
            elevation=self.elevation(location.latitude, location.longitude),
            pressure_delta=pressure_delta,
            humidity_delta=humidity_delta,
            consensus=consensus,
            source="WeatherAPI",
        )


def build_weather_service(api_key: Optional[str], http=requests, log: Log = print) -> WeatherService:
    """Creates the service the app uses, picking providers from the key."""
    weatherapi = WeatherAPIProvider(api_key, http=http) if is_configured_api_key(api_key) else None
    return WeatherService(OpenMeteoProvider(http=http), weatherapi, log=log)
