#!/usr/bin/env python3
"""Run HRRR Weather Processing Pipeline."""

import argparse
import sys
from pathlib import Path

# Add src to pythonpath
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from weather_pipeline.core.config import load_config
from weather_pipeline.core.logging import get_logger
from weather_pipeline.orchestration.pipeline import WeatherPipeline

logger = get_logger("run_hrrr")


def main():
    parser = argparse.ArgumentParser(description="HRRR Weather Pipeline Runner")
    parser.add_argument("--date", type=str, help="Forecast date (YYYYMMDD)")
    parser.add_argument("--cycle", type=str, default="00", help="Model cycle (00-23)")
    parser.add_argument("--forecast-hours", type=str, default="0,1,2,3", help="Comma-separated forecast hours")
    parser.add_argument("--region", type=str, default="CONUS", help="Target region")
    args = parser.parse_args()

    settings = load_config(PROJECT_ROOT / "config")
    pipeline = WeatherPipeline(settings, "hrrr")
    info = pipeline.describe()

    logger.info("Initializing HRRR Pipeline: %s", info)
    logger.info("Pipeline ready for execution on region %s (Hours: %s)", args.region, args.forecast_hours)


if __name__ == "__main__":
    main()
