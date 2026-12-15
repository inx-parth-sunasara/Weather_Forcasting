"""Resolve a layer's real palette status (never defaults to verified)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .logging import get_logger

logger = get_logger(__name__)

_PALETTE_SOURCES_CACHE: Dict[str, Dict[str, Any]] = {}


def resolve_palette_confirmation(
    project_root: Path,
    model_id: str,
    layer_id: str,
    lcfg: Dict[str, Any],
    mcfg: Optional[Dict[str, Any]] = None,
) -> str:
    """Return the manifest palette status derived from the layer's real palette record.

    Precedence: palette_sources.yaml ``model_layer_overrides`` ("<model>.<layer>") ->
    the layer's own ``status`` -> ``palettes[<colortable>].status``. Anything unresolved is
    ``"unconfirmed"``; it never defaults to ``"verified"``. A model-level
    ``palette_confirmation`` is kept as a stricter cap when the layer would otherwise read
    ``"verified"``.
    """
    key = str(project_root)
    cfg = _PALETTE_SOURCES_CACHE.get(key)
    if cfg is None:
        try:
            cfg = yaml.safe_load((Path(project_root) / "config" / "palette_sources.yaml").read_text(encoding="utf-8")) or {}
        except Exception as exc:  # missing/invalid file must not break rendering
            logger.warning("palette_sources.yaml unavailable (%s); palette status = unconfirmed", exc)
            cfg = {}
        _PALETTE_SOURCES_CACHE[key] = cfg
    override = (cfg.get("model_layer_overrides") or {}).get(f"{model_id}.{layer_id}") or {}
    palette = (cfg.get("palettes") or {}).get(str(lcfg.get("colortable") or "")) or {}
    raw = override.get("status") or lcfg.get("status") or palette.get("status")
    status = str(raw).strip().lower() if raw else "unconfirmed"
    model_cap = str((mcfg or {}).get("palette_confirmation") or "").strip().lower()
    if status == "verified" and model_cap and model_cap != "verified":
        return model_cap
    return status
