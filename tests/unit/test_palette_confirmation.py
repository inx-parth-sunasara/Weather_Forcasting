from pathlib import Path

import yaml

from weather_pipeline.pipeline.latest_runner import resolve_palette_confirmation

ROOT = Path(__file__).resolve().parents[2]


def test_temporary_copy_layer_never_verified():
    lcfg = {"colortable": "pwat_pivotal", "status": "TEMPORARY_COPY"}
    assert resolve_palette_confirmation(ROOT, "gfs", "pwat", lcfg, {}) == "temporary_copy"


def test_falls_back_to_palette_sources_status():
    pal = yaml.safe_load((ROOT / "config" / "palette_sources.yaml").read_text())["palettes"]
    name = next(k for k, v in pal.items() if v.get("status") == "VERIFIED")
    assert resolve_palette_confirmation(ROOT, "gfs", "x", {"colortable": name}, {}) == "verified"


def test_unknown_is_unconfirmed_not_verified():
    assert resolve_palette_confirmation(ROOT, "gfs", "nope", {"colortable": "does_not_exist"}, {}) == "unconfirmed"


def test_model_level_cap_applies_to_verified():
    pal = yaml.safe_load((ROOT / "config" / "palette_sources.yaml").read_text())["palettes"]
    name = next(k for k, v in pal.items() if v.get("status") == "VERIFIED")
    out = resolve_palette_confirmation(ROOT, "hafsa", "x", {"colortable": name}, {"palette_confirmation": "pending_client_confirmation"})
    assert out == "pending_client_confirmation"


def test_demo_viewer_status_matches_manifest_resolution():
    from weather_pipeline.outputs.demo_viewer import _palette_status_for_layer

    tmp = {"colortable": "pwat_pivotal", "status": "TEMPORARY_COPY"}
    assert _palette_status_for_layer(tmp, ROOT, "gfs", "pwat") == "temporary_copy"
    assert _palette_status_for_layer({}, ROOT, "gfs", "nope") == "unconfirmed"
