"""GRIB2 .idx sidecar file parser for byte-range determination and range merging."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any
from ..core.exceptions import IndexParseError


@dataclass
class IndexRecord:
    msg_num: int
    offset: int
    date: str
    var: str
    level: str
    ftime: str


@dataclass
class MergedByteRange:
    """A consolidated HTTP byte range covering one or more individual GRIB2 fields."""
    start: int
    end: Optional[int]
    items: List[Dict[str, Any]]  # Each item has 'tag', 'start', 'end'


class GribIndexParser:
    """Parses standard NOAA/NCEP .idx sidecar files."""

    @staticmethod
    def parse(index_text: str) -> List[IndexRecord]:
        records: List[IndexRecord] = []
        for line in index_text.splitlines():
            parts = line.strip().split(":")
            if len(parts) < 6:
                continue
            try:
                msg_num = int(parts[0])
                offset = int(parts[1])
            except ValueError:
                continue
            records.append(
                IndexRecord(
                    msg_num=msg_num,
                    offset=offset,
                    date=parts[2],
                    var=parts[3],
                    level=parts[4],
                    ftime=parts[5],
                )
            )
        return records

    @classmethod
    def find_byte_range(
        cls,
        records: List[IndexRecord],
        var: str,
        level: str,
        ftime: Optional[str] = None,
    ) -> Tuple[int, Optional[int]]:
        """Determine the [start_byte, end_byte] for a specific message using exact equality.
        
        Skips records that share the same starting offset when finding end_byte.
        If no subsequent record has a larger offset, end_byte is None (open-ended range).
        """
        for i, rec in enumerate(records):
            if rec.var != var:
                continue
            if rec.level != level:
                continue
            if ftime is not None and rec.ftime != ftime:
                continue

            start = rec.offset
            end: Optional[int] = None
            for j in range(i + 1, len(records)):
                if records[j].offset > start:
                    end = records[j].offset - 1
                    break
            return start, end

        extra = f" at ftime='{ftime}'" if ftime else ""
        raise IndexParseError(f"Field '{var}' (level='{level}'{extra}) not found in index")

    @classmethod
    def find_multiple_ranges(
        cls,
        records: List[IndexRecord],
        queries: List[Dict[str, Any]],
    ) -> Dict[str, Tuple[int, Optional[int]]]:
        """Find byte spans for multiple variables (e.g. UGRD and VGRD)."""
        results: Dict[str, Tuple[int, Optional[int]]] = {}
        for q in queries:
            tag = q.get("tag", q["var"])
            start, end = cls.find_byte_range(
                records=records,
                var=q["var"],
                level=q["level"],
                ftime=q.get("ftime"),
            )
            results[tag] = (start, end)
        return results

    @staticmethod
    def merge_byte_ranges(
        spans: Dict[str, Tuple[int, Optional[int]]],
        max_gap_bytes: int = 65536,
    ) -> List[MergedByteRange]:
        """Merge adjacent, overlapping, or nearby byte ranges to minimize HTTP requests.
        
        Open-ended ranges (end is None) are only merged if they share the exact start offset
        or are adjacent to the preceding range, and remain open-ended at the tail.
        """
        if not spans:
            return []

        items = [{"tag": tag, "start": s, "end": e} for tag, (s, e) in spans.items()]
        # Sort by start offset, then put None-ended last
        items.sort(key=lambda x: (x["start"], x["end"] if x["end"] is not None else float("inf")))

        merged: List[MergedByteRange] = []
        for item in items:
            if not merged:
                merged.append(MergedByteRange(start=item["start"], end=item["end"], items=[item]))
                continue

            last = merged[-1]
            if last.end is None:
                # Current open-ended range already reaches EOF, covers any later item
                last.items.append(item)
            elif item["start"] <= last.end + 1 + max_gap_bytes:
                if item["end"] is None:
                    last.end = None
                else:
                    last.end = max(last.end, item["end"])
                last.items.append(item)
            else:
                merged.append(MergedByteRange(start=item["start"], end=item["end"], items=[item]))

        return merged
