"""Models tier: base adapter and registry."""

from .base import BaseModelAdapter
from .registry import ModelRegistry
from .gfs.adapter import GFSAdapter
from .hrrr.adapter import HRRRAdapter

ModelRegistry.register("gfs", GFSAdapter)
ModelRegistry.register("hrrr", HRRRAdapter)

__all__ = ["BaseModelAdapter", "ModelRegistry", "GFSAdapter", "HRRRAdapter"]
