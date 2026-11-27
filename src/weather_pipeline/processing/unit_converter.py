"""Physical unit conversions for meteorological parameters."""

from __future__ import annotations

import numpy as np
from ..core.constants import (
    KELVIN_TO_CELSIUS_OFFSET,
    FAHRENHEIT_SCALE,
    FAHRENHEIT_OFFSET,
    MS_TO_KNOTS,
    MM_TO_INCHES,
    PASCAL_TO_HPA,
)


class UnitConverter:
    """Standardized meteorological unit converter."""

    @staticmethod
    def kelvin_to_fahrenheit(values: np.ndarray) -> np.ndarray:
        celsius = values - KELVIN_TO_CELSIUS_OFFSET
        return celsius * FAHRENHEIT_SCALE + FAHRENHEIT_OFFSET

    @staticmethod
    def kelvin_to_celsius(values: np.ndarray) -> np.ndarray:
        return values - KELVIN_TO_CELSIUS_OFFSET

    @staticmethod
    def ms_to_knots(values: np.ndarray) -> np.ndarray:
        return values * MS_TO_KNOTS

    @staticmethod
    def mm_to_inches(values: np.ndarray) -> np.ndarray:
        return values * MM_TO_INCHES

    @staticmethod
    def pascals_to_hpa(values: np.ndarray) -> np.ndarray:
        if np.nanmax(values) > 2000.0:
            return values * PASCAL_TO_HPA
        return values
