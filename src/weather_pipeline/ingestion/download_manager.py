"""Download manager utilizing single-pass multi-field byte-range requests and local caching."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple
from ..sources.fallback import SourceManager
from .index_parser import GribIndexParser
from .validator import GribValidator
from ..core.logging import get_logger

logger = get_logger(__name__)


def sanitize_filename_token(text: str) -> str:
    """Sanitize strings (e.g. '2 m above ground' -> '2_m_above_ground')."""
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_")


class DownloadManager:
    """Coordinates single-pass .idx fetching, merged byte-range downloads, and caching."""

    def __init__(self, source_manager: SourceManager, raw_cache_dir: Path) -> None:
        self.sources = source_manager
        self.cache_dir = Path(raw_cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def build_cache_filename(
        model: str,
        date: str,
        cycle: str,
        forecast_hour: int,
        var: str,
        level: str,
        tag: Optional[str] = None,
    ) -> str:
        """Construct a unique cache key including model, date, cycle, hour, var and level."""
        lvl_sanitized = sanitize_filename_token(level)
        var_tag = tag or var
        cycle_clean = cycle.lower().rstrip("z")
        return f"{model}_{date}_{cycle_clean}z_f{forecast_hour:03d}_{var_tag}_{lvl_sanitized}.grib2"

    def _get_hour_cache_dir(self, model: str, date: str, cycle: str) -> Path:
        cycle_clean = cycle.lower().rstrip("z")
        cycle_folder = f"{cycle_clean}z"
        if self.cache_dir.name == model:
            dest_dir = self.cache_dir / date / cycle_folder
        else:
            dest_dir = self.cache_dir / model / date / cycle_folder
        dest_dir.mkdir(parents=True, exist_ok=True)
        return dest_dir

    @staticmethod
    def collect_queries_for_model(
        layers_cfg: Dict[str, Any],
        model: str,
        forecast_hour: int,
    ) -> List[Dict[str, Any]]:
        """Collect all unique GRIB queries needed by all configured layers for a model/hour."""
        unique: Dict[Tuple[str, str, Optional[str]], Dict[str, Any]] = {}
        for layer_id, lcfg in layers_cfg.items():
            if forecast_hour == 0 and not lcfg.get("has_f000", True):
                continue
            model_vars = lcfg.get("grib_variable", {}).get(model)
            if not model_vars:
                continue

            # Single var dict vs multi-component dict (e.g. u_wind, v_wind, mslp)
            if "var" in model_vars and "level" in model_vars:
                entries = [model_vars]
            else:
                entries = [v for v in model_vars.values() if isinstance(v, dict) and "var" in v]

            for entry in entries:
                var = entry["var"]
                level = entry["level"]
                ftime = entry.get("ftime")
                # Skip dynamic accumulation fields lacking explicit ftime match unless configured
                if var == "APCP" and ftime is None:
                    continue
                key = (var, level, ftime)
                if key not in unique:
                    unique[key] = {
                        "var": var,
                        "level": level,
                        "ftime": ftime,
                        "tag": entry.get("tag", var),
                    }
        return list(unique.values())

    def fetch_index(self, relative_idx_path: str) -> Tuple[str, str]:
        """Fetch index and return (index_text, source_name_used)."""
        payload, src_used = self.sources.fetch_with_fallback(relative_idx_path)
        return payload.decode("utf-8", errors="replace"), src_used

    def download_hour_fields(
        self,
        model: str,
        date: str,
        cycle: str,
        forecast_hour: int,
        relative_grib_path: str,
        relative_idx_path: str,
        queries: List[Dict[str, Any]],
        max_gap_bytes: int = 65536,
        allow_missing: bool = False,
    ) -> Dict[Tuple[str, str], Path]:
        """Download all required fields for a forecast hour in one pass.

        - Checks local cache first for each field.
        - Fetches .idx once for missing fields.
        - Merges adjacent/nearby byte ranges into minimal HTTP Range requests.
        - Fetches data from the EXACT same source that served the .idx.
        - Validates and caches each field independently.
        """
        dest_dir = self._get_hour_cache_dir(model, date, cycle)
        results: Dict[Tuple[str, str], Path] = {}
        missing_queries: List[Dict[str, Any]] = []

        for q in queries:
            var = q["var"]
            level = q["level"]
            tag = q.get("tag", var)
            cache_filename = self.build_cache_filename(
                model=model,
                date=date,
                cycle=cycle,
                forecast_hour=forecast_hour,
                var=var,
                level=level,
                tag=tag,
            )
            dest_path = dest_dir / cache_filename

            legacy_path = self.cache_dir / cache_filename
            if not dest_path.exists() and legacy_path.exists() and GribValidator.validate_file(legacy_path):
                shutil.copy2(legacy_path, dest_path)

            if GribValidator.validate_file(dest_path):
                results[(var, level)] = dest_path
            else:
                q_copy = dict(q)
                q_copy["_dest_path"] = dest_path
                q_copy["_unique_tag"] = f"{var}::{level}::{q.get('ftime', '')}"
                missing_queries.append(q_copy)

        if not missing_queries:
            logger.info("Cache hit: all %d fields for f%03d already cached", len(queries), forecast_hour)
            return results

        # 1. Fetch & parse index ONCE, recording exact source
        idx_text, src_used = self.fetch_index(relative_idx_path)
        records = GribIndexParser.parse(idx_text)

        spans: Dict[str, Tuple[int, Optional[int]]] = {}
        query_by_utag: Dict[str, Dict[str, Any]] = {}
        for q in missing_queries:
            utag = q["_unique_tag"]
            try:
                span = GribIndexParser.find_byte_range(
                    records=records,
                    var=q["var"],
                    level=q["level"],
                    ftime=q.get("ftime"),
                )
                query_by_utag[utag] = q
                spans[utag] = span
            except Exception:
                if not allow_missing:
                    raise
                logger.info("f%03d: skipping absent field %s (%s)", forecast_hour, q["var"], q["level"])

        if not spans:
            return results

        # 2. Merge adjacent/overlapping byte ranges
        merged_ranges = GribIndexParser.merge_byte_ranges(spans, max_gap_bytes=max_gap_bytes)
        logger.info(
            "f%03d: %d missing fields consolidated into %d HTTP Range request(s) from %s",
            forecast_hour,
            len(missing_queries),
            len(merged_ranges),
            src_used,
        )

        # 3. Fetch merged spans from the EXACT same source
        for mrange in merged_ranges:
            buf = self.sources.fetch_from_source(
                source_name=src_used,
                relative_path=relative_grib_path,
                byte_range=(mrange.start, mrange.end),
            )
            for item in mrange.items:
                utag = item["tag"]
                q = query_by_utag[utag]
                rel_start = item["start"] - mrange.start
                if item["end"] is not None:
                    rel_end = item["end"] - mrange.start + 1
                    slice_bytes = buf[rel_start:rel_end]
                    expected_len = item["end"] - item["start"] + 1
                else:
                    slice_bytes = buf[rel_start:]
                    expected_len = None

                GribValidator.validate_bytes(
                    slice_bytes,
                    expected_length=expected_len,
                    check_end_marker=True,
                )
                dest_path: Path = q["_dest_path"]
                dest_path.write_bytes(slice_bytes)
                results[(q["var"], q["level"])] = dest_path

        return results

    def download_field(
        self,
        model: str,
        date: str,
        cycle: str,
        forecast_hour: int,
        relative_grib_path: str,
        relative_idx_path: str,
        var: str,
        level: str,
        ftime: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> Path:
        """Download and cache a single GRIB2 message (delegates to single-pass logic)."""
        queries = [{"var": var, "level": level, "ftime": ftime, "tag": tag or var}]
        paths = self.download_hour_fields(
            model=model,
            date=date,
            cycle=cycle,
            forecast_hour=forecast_hour,
            relative_grib_path=relative_grib_path,
            relative_idx_path=relative_idx_path,
            queries=queries,
        )
        return paths[(var, level)]


def validate_grib_hour(grib_paths: List[Path], min_messages: int = 1) -> None:
    """Verify downloaded GRIB files for an hour exist, are non-empty, decode, and are not all-NaN."""
    if not grib_paths:
        raise ValueError("No GRIB files provided for forecast hour validation")
    import numpy as np
    try:
        import pygrib
    except ImportError:
        pygrib = None

    for path in grib_paths:
        p = Path(path)
        if not p.exists() or p.stat().st_size <= 0:
            raise ValueError(f"Missing or empty GRIB file: {p}")
        if pygrib is not None:
            with pygrib.open(str(p)) as grbs:
                msgs = list(grbs)
                if len(msgs) < min_messages:
                    raise ValueError(f"GRIB file has {len(msgs)} messages (< {min_messages}): {p}")
                if not any(bool(np.isfinite(m.values).any()) for m in msgs):
                    raise ValueError(f"GRIB file contains only NaN values: {p}")
