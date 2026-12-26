"""Coordinate validation tests (issue #8).

No test makes a network call: providers get a recording fake HTTP client,
and invalid input must produce zero recorded requests.
"""

import copy
import math

import pytest

from src.weather import (
    InvalidCoordinatesError,
    Location,
    LocationNotFoundError,
    OpenMeteoProvider,
    ProviderResponseError,
    build_weather_service,
    parse_coordinate_query,
    validate_coordinates,
)

GEOCODE_URL = "geocoding-api.open-meteo.com/v1/search"


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def json(self):
        return copy.deepcopy(self._payload)


class FakeHttp:
    def __init__(self, routes=None):
        self.routes = routes or {}
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        for fragment, payload in self.routes.items():
            if fragment in url:
                return FakeResponse(payload)
        raise AssertionError(f"unexpected request to {url}")


# ── validate_coordinates: the reusable check ────────────────────────────────

@pytest.mark.parametrize("lat,lon", [
    (30.3165, 78.0322), (0, 0), (-90, -180), (90, 180), (-90.0, 180.0),
])
def test_valid_coordinates_are_returned_unchanged(lat, lon):
    assert validate_coordinates(lat, lon) == (lat, lon)


@pytest.mark.parametrize("lat,lon", [
    (90.0001, 0), (-90.0001, 0), (0, 180.0001), (0, -180.0001),
    (math.nan, 0), (0, math.nan), (math.inf, 0), (0, -math.inf),
    (None, 0), (0, None), ("30.3", 78.0), (True, 0), (0, False),
])
def test_invalid_coordinates_are_rejected(lat, lon):
    with pytest.raises(InvalidCoordinatesError):
        validate_coordinates(lat, lon)


# ── parse_coordinate_query: user input ──────────────────────────────────────

@pytest.mark.parametrize("query,expected", [
    ("30.3165,78.0322", (30.3165, 78.0322)),
    (" 30.3165 , 78.0322 ", (30.3165, 78.0322)),
    ("-90,-180", (-90.0, -180.0)),
    ("90,180", (90.0, 180.0)),
    ("0,0", (0.0, 0.0)),
])
def test_valid_coordinate_queries(query, expected):
    assert parse_coordinate_query(query) == expected


@pytest.mark.parametrize("query", ["Dehradun", "Dehradun, India", "New York, NY, USA"])
def test_place_names_are_not_coordinates(query):
    assert parse_coordinate_query(query) is None


@pytest.mark.parametrize("query", [
    "", "   ", None, ",", "30.3165", "30.3165,", ",78.0322",
    "30.3165,78.0322,extra", "30.3165,abc", "abc,78.0322", "1_0,20",
    "nan,78.0322", "30.3165,inf", "-inf,0", "91,0", "0,181", "-90.1,0",
])
def test_malformed_or_out_of_range_queries_are_rejected(query):
    with pytest.raises(InvalidCoordinatesError):
        parse_coordinate_query(query)


# ── Provider boundary: no external call for invalid input ───────────────────

@pytest.mark.parametrize("query", ["", "91,0", "nan,0", "30.3,", "30.3,abc"])
def test_resolve_location_rejects_invalid_without_http_call(query):
    http = FakeHttp()
    with pytest.raises(InvalidCoordinatesError):
        OpenMeteoProvider(http=http).resolve_location(query)
    assert http.calls == []


def test_resolve_location_accepts_valid_pair_without_http_call():
    http = FakeHttp()
    place = OpenMeteoProvider(http=http).resolve_location("30.3165,78.0322")
    assert (place.latitude, place.longitude) == (30.3165, 78.0322)
    assert http.calls == []


def test_unknown_city_raises_location_not_found():
    http = FakeHttp({GEOCODE_URL: {"results": []}})
    with pytest.raises(LocationNotFoundError):
        OpenMeteoProvider(http=http).resolve_location("Atlantis")


@pytest.mark.parametrize("payload", [
    {"results": [{"name": "Nowhere", "latitude": 91, "longitude": 0}]},
    {"results": [{"name": "Nowhere", "latitude": float("nan"), "longitude": 0}]},
    {"results": [{"name": "Nowhere", "longitude": 78.0}]},
    {"results": [{"name": "Nowhere", "latitude": "30.3", "longitude": 78.0}]},
    {"results": ["not-a-place"]},
])
def test_geocoding_response_coordinates_are_validated(payload):
    http = FakeHttp({GEOCODE_URL: payload})
    with pytest.raises(ProviderResponseError):
        OpenMeteoProvider(http=http).resolve_location("Nowhere")


def test_geocoding_response_with_valid_coordinates_is_used():
    payload = {"results": [{"name": "Dehradun", "latitude": 30.3165,
                            "longitude": 78.0322, "country": "India"}]}
    place = OpenMeteoProvider(http=FakeHttp({GEOCODE_URL: payload})).resolve_location("Dehradun")
    assert (place.latitude, place.longitude, place.name) == (30.3165, 78.0322, "Dehradun")


@pytest.mark.parametrize("lat,lon", [(91, 0), (0, 181), (math.nan, 0), (0, math.inf)])
def test_elevation_and_consensus_reject_invalid_without_http_call(lat, lon):
    http = FakeHttp()
    provider = OpenMeteoProvider(http=http)
    with pytest.raises(InvalidCoordinatesError):
        provider.elevation(lat, lon)
    with pytest.raises(InvalidCoordinatesError):
        provider.consensus_sample(lat, lon)
    with pytest.raises(InvalidCoordinatesError):
        provider.current_conditions(Location(latitude=lat, longitude=lon, name="x"))
    with pytest.raises(InvalidCoordinatesError):
        provider.hourly_forecast(Location(latitude=lat, longitude=lon, name="x"))
    assert http.calls == []


# ── Service boundary: main flow and watchlist queries alike ─────────────────

@pytest.mark.parametrize("api_key", [None, "a-real-looking-key"])
@pytest.mark.parametrize("query", ["", "91,0", "nan,0", "30.3,", "30.3,abc"])
def test_service_makes_no_request_for_invalid_query(api_key, query):
    http = FakeHttp()
    service = build_weather_service(api_key, http=http, log=lambda message: None)
    assert service.current_weather(query) is None
    assert service.forecast(query) == []
    assert http.calls == []


def test_service_elevation_makes_no_request_for_invalid_coordinates():
    http = FakeHttp()
    service = build_weather_service(None, http=http, log=lambda message: None)
    assert service.elevation(91, 0) == 0
    assert http.calls == []
