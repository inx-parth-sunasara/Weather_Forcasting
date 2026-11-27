"""Model run cycle discovery and availability verification."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from typing import Tuple, List, Optional
from ..sources.fallback import SourceManager
from ..core.logging import get_logger
from ..core.exceptions import SourceUnavailableError

logger = get_logger(__name__)


class CycleResolver:
    """Discovers the latest fully available model cycle."""

    @staticmethod
    def resolve_latest_cycle(
        model_id: str,
        source_manager: SourceManager,
        pattern_idx: str,
        required_hours: List[int],
        max_lookback_cycles: int = 8,
    ) -> Tuple[str, str]:
        """Find the newest cycle where .idx exists for f000 and the maximum requested forecast hour.
        
        Args:
            model_id: e.g. "gfs" or "hrrr"
            source_manager: SourceManager with primary and fallback sources
            pattern_idx: e.g. "gfs.{date}/{cycle}/atmos/gfs.t{cycle}z.pgrb2.0p25.f{hour:03d}.idx"
            required_hours: list of forecast hours e.g. [0, 6]
            max_lookback_cycles: how many cycles (6-hour steps) to test into the past
            
        Returns:
            Tuple of (date_str 'YYYYMMDD', cycle_str '00'|'06'|'12'|'18')
        """
        now = datetime.now(timezone.utc)
        step_hours = 1 if model_id == "hrrr" else 6
        max_hour = max(required_hours)

        for i in range(max_lookback_cycles):
            t = now - timedelta(hours=i * step_hours)
            date_str = t.strftime("%Y%m%d")
            cycle_num = (t.hour // step_hours) * step_hours
            cycle_str = f"{cycle_num:02d}"

            idx_f000 = pattern_idx.format(date=date_str, cycle=cycle_str, hour=0)
            idx_fmax = pattern_idx.format(date=date_str, cycle=cycle_str, hour=max_hour)

            # Check primary (and fallback) availability for both start and end forecast hours
            avail_0 = source_manager.primary.check_availability(idx_f000)
            avail_max = source_manager.primary.check_availability(idx_fmax)

            if avail_0 and avail_max:
                logger.info(
                    "Resolved latest complete %s cycle: date=%s, cycle=%sZ (checked f000 & f%03d on %s)",
                    model_id.upper(),
                    date_str,
                    cycle_str,
                    max_hour,
                    source_manager.primary.name,
                )
                return date_str, cycle_str

            # If primary doesn't have it, test fallback if available
            if source_manager.fallback is not None:
                fb_avail_0 = source_manager.fallback.check_availability(idx_f000)
                fb_avail_max = source_manager.fallback.check_availability(idx_fmax)
                if fb_avail_0 and fb_avail_max:
                    logger.info(
                        "Resolved latest complete %s cycle on fallback: date=%s, cycle=%sZ",
                        model_id.upper(),
                        date_str,
                        cycle_str,
                    )
                    return date_str, cycle_str

            logger.debug("Cycle %s %sZ incomplete or not published yet", date_str, cycle_str)

        raise SourceUnavailableError(
            f"Could not find a published cycle for {model_id.upper()} within the last {max_lookback_cycles} cycles"
        )
