"""Automated model cycle discovery, availability checking, and streaming backoff."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Tuple, Any

from ..sources.fallback import SourceManager
from ..core.logging import get_logger
from ..core.exceptions import SourceUnavailableError

logger = get_logger(__name__)

STANDARD_CYCLES = ["18", "12", "06", "00"]
HOURLY_CYCLES = [f"{h:02d}" for h in range(23, -1, -1)]


def expand_hour_spec(hcfg: Dict[str, Any]) -> List[int]:
    """Expand a forecast-hour spec into a sorted list of hours.

    Supported forms (first match wins):
      - ``values``: explicit list of hours.
      - ``ranges``: list of ``{start, end, step}`` blocks (e.g. 3-hourly to f240, then 6-hourly),
        optionally clipped by a top-level ``start``/``end`` (layer overrides such as precip_6h start=6).
        A top-level ``step`` is ignored when ``ranges`` is present.
      - ``start``/``end``/``step``.
    """
    if not hcfg:
        return []
    if "values" in hcfg:
        return sorted(int(h) for h in hcfg["values"])
    if hcfg.get("ranges"):
        hrs_set = set()
        for blk in hcfg["ranges"]:
            b_step = max(1, int(blk.get("step", 1)))
            hrs_set.update(range(int(blk["start"]), int(blk["end"]) + 1, b_step))
        hrs = sorted(hrs_set)
        if "start" in hcfg:
            hrs = [h for h in hrs if h >= int(hcfg["start"])]
        if "end" in hcfg:
            hrs = [h for h in hrs if h <= int(hcfg["end"])]
        return hrs
    start = int(hcfg.get("start", 0))
    end = int(hcfg.get("end", 0))
    step = max(1, int(hcfg.get("step", 1)))
    return list(range(start, end + 1, step))


class CycleResolver:
    """Resolves the latest available model cycle and verifies forecast hour availability."""

    @staticmethod
    def get_hours_for_model(
        model_cfg: Dict[str, Any],
        cycle: Optional[str] = None,
        layer_id: Optional[str] = None,
        layer_cfg: Optional[Dict[str, Any]] = None,
        max_hour: Optional[int] = None,
        model_name: Optional[str] = None,
    ) -> List[int]:
        """Return sorted forecast hours from models.yaml (hours_by_cycle + layer_hour_overrides)."""
        cyc_clean = str(cycle).lower().rstrip("z").zfill(2) if cycle is not None else None
        hcfg: Dict[str, Any] = {}
        by_cyc = model_cfg.get("hours_by_cycle") or {}
        if cyc_clean and cyc_clean in by_cyc:
            hcfg = dict(by_cyc[cyc_clean])
        elif by_cyc and "default_hourly" in by_cyc and cyc_clean is not None:
            hcfg = dict(by_cyc["default_hourly"])
        elif model_cfg.get("forecast_hours"):
            hcfg = dict(model_cfg["forecast_hours"])
        elif layer_cfg and model_name and (layer_cfg.get("hours") or {}).get(model_name):
            hcfg = dict(layer_cfg["hours"][model_name])

        if layer_id and (model_cfg.get("layer_hour_overrides") or {}).get(layer_id):
            hcfg.update(model_cfg["layer_hour_overrides"][layer_id])
        elif layer_cfg and model_name and (layer_cfg.get("hours") or {}).get(model_name):
            # Preserve layer-specific start/step constraints (e.g. precip_6h start=6)
            l_hrs = layer_cfg["hours"][model_name]
            if "start" in l_hrs and int(l_hrs["start"]) > int(hcfg.get("start", 0)):
                hcfg["start"] = int(l_hrs["start"])
            if "values" in l_hrs:
                hcfg = {"values": l_hrs["values"]}

        if not hcfg:
            return []
        hrs = expand_hour_spec(hcfg)

        if max_hour is not None:
            hrs = [h for h in hrs if h <= int(max_hour)]
        return hrs

    @staticmethod
    def find_latest_cycle(
        source_mgr: SourceManager,
        idx_pattern: str,
        require_hour: Optional[int] = None,
        lookback_days: int = 2,
        now_utc: Optional[datetime] = None,
        cycles: Optional[List[str]] = None,
        latency_minutes: int = 0,
        model_cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, str, str]:
        """Find the newest cycle whose require_hour .idx exists on primary or fallback.

        Args:
            source_mgr: Configured SourceManager.
            idx_pattern: Pattern e.g. 'gfs.{date}/{cycle}/atmos/gfs.t{cycle}z.pgrb2.0p25.f{hour:03d}.idx'.
            require_hour: Forecast hour to require (defaults to configured max hour, or 0 if unset).
            lookback_days: Number of days to walk backward.
            now_utc: Optional UTC reference time.
            cycles: Ordered list of cycle strings (defaults to STANDARD_CYCLES).
            latency_minutes: Skip cycles published less than this many minutes ago.
            model_cfg: Optional model config used when require_hour is None.

        Returns:
            Tuple of (date_str YYYYMMDD, cycle_str HH, source_name).
        """
        if require_hour is None:
            if model_cfg:
                hrs = CycleResolver.get_hours_for_model(model_cfg)
                req_h = max(hrs) if hrs else 0
            else:
                req_h = 0
        else:
            req_h = int(require_hour)
        ref_dt = (now_utc or datetime.now(timezone.utc)) - timedelta(minutes=latency_minutes)
        cycle_list = cycles or STANDARD_CYCLES
        candidates: List[Tuple[str, str]] = []
        for day_offset in range(lookback_days + 1):
            d_str = (ref_dt - timedelta(days=day_offset)).strftime("%Y%m%d")
            for cyc in cycle_list:
                cyc_dt = datetime.strptime(f"{d_str}{cyc}", "%Y%m%d%H").replace(tzinfo=timezone.utc)
                if cyc_dt <= ref_dt:
                    candidates.append((d_str, cyc))

        for d_str, cyc in candidates:
            eff_req = req_h
            if require_hour is None and model_cfg:
                cyc_hrs = CycleResolver.get_hours_for_model(model_cfg, cycle=cyc)
                if cyc_hrs:
                    eff_req = max(cyc_hrs)
            rel_idx = idx_pattern.format(date=d_str, cycle=cyc, hour=eff_req)
            avail, src = source_mgr.check_availability(rel_idx)
            if avail and src:
                logger.info(
                    "Resolved latest cycle: %s %sz (f%03d verified on %s)",
                    d_str,
                    cyc,
                    eff_req,
                    src,
                )
                return d_str, cyc, src

        raise SourceUnavailableError(
            f"No cycle found with f{req_h:03d} available in the last {lookback_days} days"
        )

    @staticmethod
    def check_hours_availability(
        source_mgr: SourceManager,
        idx_pattern: str,
        date: str,
        cycle: str,
        hours: List[int],
        max_workers: int = 16,
    ) -> Dict[str, Any]:
        """Check .idx existence for every hour in parallel and report missing hours."""
        available: List[int] = []
        missing: List[int] = []
        sources_used: Dict[int, str] = {}

        def _check(h: int) -> Tuple[int, bool, Optional[str]]:
            rel_idx = idx_pattern.format(date=date, cycle=cycle, hour=h)
            ok, src = source_mgr.check_availability(rel_idx)
            return h, ok, src

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_check, h) for h in hours]
            for fut in as_completed(futs):
                h, ok, src = fut.result()
                if ok:
                    available.append(h)
                    if src:
                        sources_used[h] = src
                else:
                    missing.append(h)

        available.sort()
        missing.sort()
        return {
            "date": date,
            "cycle": cycle,
            "total_expected": len(hours),
            "available_count": len(available),
            "missing_count": len(missing),
            "available_hours": available,
            "missing_hours": missing,
            "sources": sources_used,
        }

    @staticmethod
    def wait_for_hour(
        source_mgr: SourceManager,
        relative_idx_path: str,
        max_wait_s: float = 300.0,
        initial_backoff_s: float = 5.0,
        backoff_factor: float = 1.5,
        max_backoff_s: float = 60.0,
    ) -> str:
        """Wait/retry with exponential backoff until an hour's .idx is published (Contract §2.2.3)."""
        elapsed = 0.0
        delay = initial_backoff_s
        while elapsed <= max_wait_s:
            avail, src = source_mgr.check_availability(relative_idx_path)
            if avail and src:
                return src
            if elapsed + delay > max_wait_s:
                break
            logger.info(
                "Waiting %.1fs for %s to publish (elapsed %.1fs / %.1fs)",
                delay,
                relative_idx_path,
                elapsed,
                max_wait_s,
            )
            time.sleep(delay)
            elapsed += delay
            delay = min(max_backoff_s, delay * backoff_factor)

        raise SourceUnavailableError(
            f"Timed out after {max_wait_s}s waiting for {relative_idx_path}"
        )
