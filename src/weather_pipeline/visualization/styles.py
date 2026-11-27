"""Color maps and visual palettes loaded from colortables configuration."""

from __future__ import annotations

from typing import Dict, Any, Tuple
import matplotlib.colors as mcolors
from ..core.config import load_config


def get_temperature_cmap(stops_config: list[list] | None = None) -> mcolors.Colormap:
    """Build linear segmented colormap from configured stops."""
    if stops_config is None:
        settings = load_config()
        stops_config = settings.colortables.get("temperature", {}).get("stops", [])

    low, high = stops_config[0][0], stops_config[-1][0]
    points = [((temp - low) / (high - low), color) for temp, color in stops_config]
    cmap = mcolors.LinearSegmentedColormap.from_list("custom_temperature", points)
    cmap.set_under(stops_config[0][1])
    cmap.set_over(stops_config[-1][1])
    return cmap


def get_boundary_cmap(
    levels: list[float],
    colors: list[str],
    over_color: str | None = None,
) -> Tuple[mcolors.Colormap, mcolors.BoundaryNorm]:
    """Build indexed boundary norm and colormap for precipitation or wind."""
    cmap = mcolors.ListedColormap(colors)
    if over_color:
        cmap.set_over(over_color)
    cmap.set_bad((0, 0, 0, 0))
    norm = mcolors.BoundaryNorm(levels, cmap.N)
    return cmap, norm
