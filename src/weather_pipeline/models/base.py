"""Abstract base class for all weather model adapters."""

from __future__ import annotations

from abc import ABC
from typing import Dict, Any, List


class BaseModelAdapter(ABC):
    """Base model adapter driven by models.yaml configuration."""

    def __init__(self, model_id: str, config: Dict[str, Any]) -> None:
        self.model_id = model_id
        self.config = config
        self.patterns = config.get("file_patterns", {})

    @property
    def name(self) -> str:
        return self.config.get("name", self.model_id.upper())

    @property
    def resolution(self) -> str:
        return self.config.get("resolution", "")

    def get_grib_path(self, date: str, cycle: str, forecast_hour: int) -> str:
        """Format relative path to GRIB2 file using pattern from config."""
        template = self.patterns.get("grib", "")
        return template.format(date=date, cycle=cycle, hour=forecast_hour)

    def get_index_path(self, date: str, cycle: str, forecast_hour: int) -> str:
        """Format relative path to .idx sidecar file using pattern from config."""
        template = self.patterns.get("index", "")
        return template.format(date=date, cycle=cycle, hour=forecast_hour)

    def get_layer_specs(self, layer_cfg: Dict[str, Any], forecast_hour: int) -> List[Dict[str, Any]]:
        """Extract variable search specs for this model from layer config."""
        model_vars = layer_cfg.get("grib_variable", {}).get(self.model_id, {})
        specs = []
        if "var" in model_vars:
            specs.append({
                "var": model_vars["var"],
                "level": model_vars["level"],
                "tag": model_vars.get("tag", model_vars["var"]),
                "ftime": None,
            })
        else:
            for sub_key, sub_spec in model_vars.items():
                ftime = None
                if sub_spec.get("var") == "APCP" and forecast_hour >= 6:
                    ftime = f"{forecast_hour - 6}-{forecast_hour} hour acc"
                specs.append({
                    "var": sub_spec["var"],
                    "level": sub_spec["level"],
                    "tag": sub_spec.get("tag", sub_key),
                    "ftime": ftime,
                })
        return specs
