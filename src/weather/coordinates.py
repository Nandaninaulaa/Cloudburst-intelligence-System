"""Reusable latitude/longitude validation (issue #8).

One validator for every entry point: the main prediction flow, watchlist
predictions, direct provider calls and coordinates returned by geocoding.
Nothing here makes a network request, so callers can validate before any
weather or elevation API call is made.
"""

import math
import re
from typing import Optional, Tuple

LATITUDE_RANGE = (-90.0, 90.0)
LONGITUDE_RANGE = (-180.0, 180.0)

# Decimal numbers plus the non-finite spellings float() accepts, so NaN and
# infinity are recognised as (invalid) coordinates instead of place names.
# Underscores, which float() also accepts ("1_0"), are not valid input here.
_NUMBER = re.compile(
    r"^[+-]?(?:(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|nan|inf(?:inity)?)$",
    re.IGNORECASE,
)


class InvalidCoordinatesError(ValueError):
    """The location input is not a usable latitude/longitude pair.

    The message is safe to show to the user as-is.
    """


def _check(value, label: str, bounds: Tuple[float, float]):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidCoordinatesError(
            f"{label} must be a number between {bounds[0]:g} and {bounds[1]:g}."
        )
    if not math.isfinite(value):
        raise InvalidCoordinatesError(f"{label} must be a finite number.")
    if not bounds[0] <= value <= bounds[1]:
        raise InvalidCoordinatesError(
            f"{label} must be between {bounds[0]:g} and {bounds[1]:g}."
        )
    return value


def validate_coordinates(latitude, longitude) -> Tuple:
    """Returns ``(latitude, longitude)`` unchanged, or raises
    :class:`InvalidCoordinatesError` for non-numeric, non-finite or
    out-of-range values. Boundaries (-90/90, -180/180) are valid."""
    return (
        _check(latitude, "Latitude", LATITUDE_RANGE),
        _check(longitude, "Longitude", LONGITUDE_RANGE),
    )


def _as_number(text: str) -> Optional[float]:
    return float(text) if _NUMBER.match(text) else None


def parse_coordinate_query(query) -> Optional[Tuple[float, float]]:
    """Parses a ``"latitude,longitude"`` query.

    Returns the validated pair for coordinate input, ``None`` for a place
    name (including names with commas, e.g. ``"Dehradun, India"``), and
    raises :class:`InvalidCoordinatesError` for blank input and for
    malformed, partial, non-finite or out-of-range coordinate input, so a
    mistyped pair is never sent to a geocoding or weather API.
    """
    if not isinstance(query, str) or not query.strip():
        raise InvalidCoordinatesError(
            "Enter a city name or coordinates as latitude,longitude "
            "(for example 30.31,78.03)."
        )

    text = query.strip()
    if "," not in text:
        if _as_number(text) is not None:
            raise InvalidCoordinatesError(
                "Enter both latitude and longitude as latitude,longitude "
                "(for example 30.31,78.03)."
            )
        return None

    parts = [part.strip() for part in text.split(",")]
    numbers = [_as_number(part) for part in parts]
    if all(number is None for number in numbers) and parts[0]:
        return None  # place name such as "Dehradun, India"
    if len(parts) != 2 or any(number is None for number in numbers):
        raise InvalidCoordinatesError(
            "Coordinates must be a single latitude,longitude pair "
            "(for example 30.31,78.03)."
        )
    return validate_coordinates(numbers[0], numbers[1])
