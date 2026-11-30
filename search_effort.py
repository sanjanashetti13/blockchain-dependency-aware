"""Effort to a validated exact fee. Ordering does not change the candidate set.

The baseline is the current fee-rate generation order with one evaluation.
A remaining gap means that evaluation does not reach a completed exact fee.
XGBoost and stored-fee order then walk the same moves. The test seeds are
not used to train or select the model.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any, Optional

BASELINE_EVALUATIONS = 1
# Descriptive unless at least this many untouched gap instances contain the exact set.
MIN_GAP_INSTANCES = 8


def stored_accounting_fee(move: dict[str, Any], baseline_fee: float) -> float:
    features = move["features"]
    return float(baseline_fee) + float(features["added_fee"]) - float(features["removed_fee"])


def order_by_stored_fee(moves: list[dict[str, Any]], baseline_fee: float) -> list[dict[str, Any]]:
    return sorted(moves, key=lambda move: (-stored_accounting_fee(move, baseline_fee), tuple(move["txids"])))


def order_by_ranker(moves: list[dict[str, Any]], baseline_fee: float, ranker) -> tuple[list[dict[str, Any]], Optional[str], float]:
    """Score every move, then sort. A ranker failure uses stored-fee order."""
    if ranker is None or not moves:
        return order_by_stored_fee(moves, baseline_fee), None, 0.0
    started = perf_counter()
    try:
        scored = [(float(ranker(move)), move) for move in moves]
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        return order_by_stored_fee(moves, baseline_fee), f"{type(exc).__name__}: {exc}", 0.0
    elapsed = perf_counter() - started
    if any(score != score or score in {float("inf"), float("-inf")} for score, _move in scored):
        return order_by_stored_fee(moves, baseline_fee), "The ranker returned a non-finite score.", 0.0
    scored.sort(key=lambda pair: (-pair[0], tuple(pair[1]["txids"])))
    return [move for _score, move in scored], None, elapsed


def evaluations_until_fee(fees: list[Optional[float]], target: float) -> Optional[int]:
    """1-based validations until a reliable fee equals the target. Invalid fees do not match."""
    for index, fee in enumerate(fees, start=1):
        if fee is not None and abs(float(fee) - float(target)) <= 1e-6:
            return index
    return None
