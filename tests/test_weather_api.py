import requests

from src.prediction.weather_api import request_current_weather, request_forecast


def test_current_weather_uses_https_and_request_parameters(monkeypatch):
    calls = []

    def mock_get(url, **kwargs):
        calls.append((url, kwargs))
        return object()

    monkeypatch.setattr(requests, "get", mock_get)
    api_key = "test-secret-key"
    city = "Dehradun & nearby"

    response = request_current_weather(city, api_key)

    assert response is not None
    assert calls == [(
        "https://api.weatherapi.com/v1/current.json",
        {"params": {"key": api_key, "q": city}, "timeout": 8},
    )]
    assert api_key not in calls[0][0]
    assert city not in calls[0][0]


def test_forecast_uses_https_and_request_parameters(monkeypatch):
    calls = []

    def mock_get(url, **kwargs):
        calls.append((url, kwargs))
        return object()

    monkeypatch.setattr(requests, "get", mock_get)
    api_key = "test-secret-key"
    city = "Dehradun & nearby"

    response = request_forecast(city, api_key)

    assert response is not None
    assert calls == [(
        "https://api.weatherapi.com/v1/forecast.json",
        {"params": {"key": api_key, "q": city, "days": 3}, "timeout": 8},
    )]
    assert api_key not in calls[0][0]
    assert city not in calls[0][0]


def test_request_failure_does_not_expose_exception_details(monkeypatch, capsys):
    api_key = "test-secret-key"

    def mock_get(url, **kwargs):
        raise requests.RequestException(
            f"request failed for {url}?key={api_key}"
        )

    monkeypatch.setattr(requests, "get", mock_get)

    assert request_current_weather("Dehradun", api_key) is None
    assert request_forecast("Dehradun", api_key) is None
    assert api_key not in capsys.readouterr().out
