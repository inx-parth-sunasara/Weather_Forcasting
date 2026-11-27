#!/usr/bin/env python3
"""Unified Weather Pipeline CLI Entrypoint."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from weather_pipeline.core.config import load_config
from weather_pipeline.core.logging import get_logger
from weather_pipeline.orchestration.pipeline import WeatherPipeline
from weather_pipeline.models.registry import ModelRegistry

logger = get_logger("run_pipeline")


def main():
    parser = argparse.ArgumentParser(description="Weather Forecasting Pipeline Runner")
    parser.add_argument("--model", type=str, required=True, choices=ModelRegistry.list_models(), help="Weather model")
    parser.add_argument("--region", type=str, default="CONUS", help="Target region")
    parser.add_argument("--products", type=str, default="temperature,precipitation,wind", help="Comma-separated products")
    args = parser.parse_args()

    settings = load_config(PROJECT_ROOT / "config")
    pipeline = WeatherPipeline(settings, args.model)
    logger.info("Pipeline initialized: %s", pipeline.describe())


if __name__ == "__main__":
    main()
