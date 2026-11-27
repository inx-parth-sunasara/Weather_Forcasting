"""Configuration loader and schema definitions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import yaml

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


def load_yaml(file_path: Path) -> Dict[str, Any]:
    """Load and parse a YAML file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings:
    """Central configuration container."""

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = config_dir or DEFAULT_CONFIG_DIR
        self.app = load_yaml(self.config_dir / "settings.yaml")
        self.models = load_yaml(self.config_dir / "models.yaml").get("models", {})
        self.regions = load_yaml(self.config_dir / "regions.yaml").get("regions", {})
        self.layers = load_yaml(self.config_dir / "layers.yaml").get("layers", {})
        self.colortables = load_yaml(self.config_dir / "colortables.yaml").get("colortables", {})
        self.branding = load_yaml(self.config_dir / "branding.yaml").get("branding", {})


def load_config(config_dir: Path | None = None) -> Settings:
    """Factory function for settings container."""
    return Settings(config_dir)
