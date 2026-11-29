"""Small, testable request helpers for WeatherAPI."""

import requests


_BASE_URL = "https://api.weatherapi.com/v1"


def request_current_weather(city, api_key, timeout=8):
    """Fetch current conditions without putting credentials in the URL."""
    try:
        return requests.get(
            f"{_BASE_URL}/current.json",
            params={"key": api_key, "q": city},
            timeout=timeout,
        )
    except requests.RequestException:
        return None


def request_forecast(city, api_key, timeout=8):
    """Fetch the three-day forecast without putting credentials in the URL."""
    try:
        return requests.get(
            f"{_BASE_URL}/forecast.json",
            params={"key": api_key, "q": city, "days": 3},
            timeout=timeout,
        )
    except requests.RequestException:
        return None
