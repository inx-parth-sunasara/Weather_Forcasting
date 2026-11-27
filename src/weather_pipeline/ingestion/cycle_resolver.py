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


class CycleResolver:
    """Resolves the latest available model cycle and verifies forecast hour availability."""

    @staticmethod
    def find_latest_cycle(
        source_mgr: SourceManager,
        idx_pattern: str,
        require_hour: int = 384,
        lookback_days: int = 2,
        now_utc: Optional[datetime] = None,
        cycles: Optional[List[str]] = None,
        latency_minutes: int = 0,
    ) -> Tuple[str, str, str]:
        """Find the newest cycle whose require_hour .idx exists on primary or fallback.

        Args:
            source_mgr: Configured SourceManager.
            idx_pattern: Pattern e.g. 'gfs.{date}/{cycle}/atmos/gfs.t{cycle}z.pgrb2.0p25.f{hour:03d}.idx'.
            require_hour: Forecast hour to require (384 for full published run, 0 for early start).
            lookback_days: Number of days to walk backward.
            now_utc: Optional UTC reference time.
            cycles: Ordered list of cycle strings (defaults to STANDARD_CYCLES).
            latency_minutes: Skip cycles published less than this many minutes ago.

        Returns:
            Tuple of (date_str YYYYMMDD, cycle_str HH, source_name).
        """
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
            rel_idx = idx_pattern.format(date=d_str, cycle=cyc, hour=require_hour)
            avail, src = source_mgr.check_availability(rel_idx)
            if avail and src:
                logger.info(
                    "Resolved latest cycle: %s %sz (f%03d verified on %s)",
                    d_str,
                    cyc,
                    require_hour,
                    src,
                )
                return d_str, cyc, src

        raise SourceUnavailableError(
            f"No cycle found with f{require_hour:03d} available in the last {lookback_days} days"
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
