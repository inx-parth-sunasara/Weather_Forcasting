"""Part B guard: docker-compose.prod.yml limits fit an m5a.xlarge (4 vCPU / 16 GiB) with host headroom."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict

import yaml

ROOT = Path(__file__).resolve().parents[2]
_VAR = re.compile(r"\$\{([A-Z0-9_]+)(?::?-([^}]*))?\}")


def _resolve_defaults(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _resolve_defaults(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_defaults(v) for v in obj]
    if isinstance(obj, str):
        return _VAR.sub(lambda m: m.group(2) or "", obj)
    return obj


def _mib(val: Any) -> float:
    s = str(val).strip().lower()
    num = float(re.sub(r"[a-z]+$", "", s))
    unit = re.sub(r"^[0-9.]+", "", s)
    return num * {"m": 1, "mb": 1, "g": 1024, "gb": 1024, "k": 1 / 1024, "": 1 / 2**20}[unit]


def _services() -> Dict[str, Dict[str, Any]]:
    doc = _resolve_defaults(yaml.safe_load((ROOT / "docker-compose.prod.yml").read_text()))
    return {n: s for n, s in doc["services"].items() if "tools" not in (s.get("profiles") or [])}


def test_limits_fit_m5a_xlarge_with_host_headroom() -> None:
    svcs = _services()
    total_cpu = sum(float(s["cpus"]) for s in svcs.values())
    total_mem = sum(_mib(s["mem_limit"]) for s in svcs.values())
    assert total_cpu <= 3.5 + 1e-9, total_cpu
    assert total_mem <= 13 * 1024, total_mem  # >= 3 GiB left for the host on 16 GiB


def test_every_service_is_isolated_and_self_healing() -> None:
    for name, s in _services().items():
        assert s.get("restart") == "unless-stopped", name
        assert s.get("healthcheck"), name
        assert s.get("pids_limit"), name
        assert _mib(s["memswap_limit"]) == _mib(s["mem_limit"]), name


def test_one_scheduler_per_lane_and_worker_lanes() -> None:
    svcs = _services()
    lanes = {n: s["command"][s["command"].index("--model") + 1] for n, s in svcs.items() if n.startswith("scheduler-")}
    assert lanes == {
        "scheduler-hrrr": "hrrr",
        "scheduler-gfs": "gfs",
        "scheduler-rrfs": "rrfs",
        "scheduler-hafs": "hafsa,hafsb",
    }
    entry = {n: " ".join(s.get("entrypoint") or []) for n, s in svcs.items()}
    assert "-Q render_fast,loop_fast " in entry["worker-fast"]
    assert "-Q render_bulk " in entry["render-bulk"]
    assert "-Q loop_bulk " in entry["loop-bulk"]
    assert "-Q download " in entry["download-worker"]
    env = svcs["worker-fast"]["environment"]
    assert env["RENDER_LANES"] == "1" and env["SCHEDULER_PER_MODEL_STATE"] == "1"
    assert "S3_KEEP_RUNS" not in env
