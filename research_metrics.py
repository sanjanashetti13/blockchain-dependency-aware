"""Explicit comparison formulas for saved builder results.

percent_change is (candidate - baseline) / baseline * 100.
A missing value or a zero baseline returns None. Those runs are not treated as zero.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence


def percent_change(candidate: Optional[float], baseline: Optional[float]) -> Optional[float]:
    if candidate is None or baseline is None:
        return None
    if baseline == 0:
        return None
    return (float(candidate) - float(baseline)) * 100.0 / float(baseline)


def fee_per_capacity(total_fee_satoshis: Optional[float], capacity_used: Optional[float]) -> Optional[float]:
    if total_fee_satoshis is None or capacity_used is None or capacity_used <= 0:
        return None
    return float(total_fee_satoshis) / float(capacity_used)


def summarize(values: Sequence[Optional[float]]) -> dict[str, Optional[float]]:
    usable = [float(value) for value in values if value is not None and not math.isnan(float(value))]
    if not usable:
        return {"n": 0, "mean": None, "median": None, "stdev": None}
    usable.sort()
    n = len(usable)
    mean = sum(usable) / n
    mid = n // 2
    median = usable[mid] if n % 2 else (usable[mid - 1] + usable[mid]) / 2
    variance = sum((value - mean) ** 2 for value in usable) / (n - 1) if n > 1 else 0.0
    return {"n": n, "mean": mean, "median": median, "stdev": math.sqrt(variance)}
