from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass(frozen=True)
class SizeParseResult:
    width: int
    height: int
    aligned: bool
    original: Tuple[int, int] | None


def parse_size(
    size: str | None,
    *,
    presets: Dict[str, Tuple[int, int]] | None = None,
    default: Tuple[int, int] = (1024, 1024),
    align_to: int = 64,
) -> SizeParseResult:
    if not size:
        return SizeParseResult(width=default[0], height=default[1], aligned=False, original=None)

    if presets and size in presets:
        w, h = presets[size]
        return SizeParseResult(width=w, height=h, aligned=False, original=(w, h))

    sep = "x" if "x" in size else "*"
    if sep not in size:
        return SizeParseResult(width=default[0], height=default[1], aligned=False, original=None)

    try:
        w_str, h_str = size.split(sep, 1)
        w, h = int(w_str), int(h_str)
    except Exception:
        return SizeParseResult(width=default[0], height=default[1], aligned=False, original=None)

    if align_to <= 1:
        return SizeParseResult(width=max(1, w), height=max(1, h), aligned=False, original=(w, h))

    aligned_w = max(align_to, int(round(w / float(align_to))) * align_to)
    aligned_h = max(align_to, int(round(h / float(align_to))) * align_to)
    return SizeParseResult(
        width=aligned_w,
        height=aligned_h,
        aligned=(aligned_w != w or aligned_h != h),
        original=(w, h),
    )
