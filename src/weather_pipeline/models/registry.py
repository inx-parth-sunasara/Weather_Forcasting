"""Model registry for dynamic discovery and instantiation."""

from __future__ import annotations

from typing import Dict, Type
from .base import BaseModelAdapter


class ModelRegistry:
    """Registry maintaining available weather model adapters."""

    _registry: Dict[str, Type[BaseModelAdapter]] = {}

    @classmethod
    def register(cls, model_id: str, adapter_cls: Type[BaseModelAdapter]) -> None:
        cls._registry[model_id.lower()] = adapter_cls

    @classmethod
    def get(cls, model_id: str) -> Type[BaseModelAdapter]:
        key = model_id.lower()
        if key not in cls._registry:
            raise KeyError(f"Weather model '{model_id}' is not registered. Available: {list(cls._registry.keys())}")
        return cls._registry[key]

    @classmethod
    def list_models(cls) -> list[str]:
        return list(cls._registry.keys())
