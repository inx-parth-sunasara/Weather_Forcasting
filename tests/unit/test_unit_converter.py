"""Unit tests for meteorological unit converters."""

import numpy as np
from weather_pipeline.processing.unit_converter import UnitConverter


def test_kelvin_to_fahrenheit():
    kelvin = np.array([273.15, 300.0])
    fahrenheit = UnitConverter.kelvin_to_fahrenheit(kelvin)
    assert np.isclose(fahrenheit[0], 32.0)
    assert np.isclose(fahrenheit[1], 80.33, atol=0.01)


def test_ms_to_knots():
    ms = np.array([10.0])
    knots = UnitConverter.ms_to_knots(ms)
    assert np.isclose(knots[0], 19.438, atol=0.01)


def test_mm_to_inches():
    mm = np.array([25.4])
    inches = UnitConverter.mm_to_inches(mm)
    assert np.isclose(inches[0], 1.0)
