"""Opt-in XGBoost ordering for fee-improving local search.

The Miner, AI, and Ancestor routes do not call this module. A missing or
incompatible artifact falls back to fee-rate proposal order.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from fee_local_search import select_fee_improving_local_search

ARTIFACT = Path(__file__).resolve().parent / "experiments" / "ml_local_search" / "artifacts" / "xgb_fee_delta.joblib"
MAX_TRANSACTIONS = 40


def ml_ranked_payload(
    frame,
    capacity: dict[str, Any],
    *,
    snapshot_id: str,
    transaction_count: int,
    data_source: Optional[str],
    scope: Optional[str],
) -> dict[str, Any]:
    blocked = None
    if data_source == "historical_dataset" and scope == "full_historical_dataset_pool":
        blocked = "The XGBoost local search is not run on the full historical pool."
    elif transaction_count > MAX_TRANSACTIONS:
        blocked = f"The XGBoost local search runs only for a snapshot of at most {MAX_TRANSACTIONS} transactions."
    base = {
        "method": "xgboost_ranked_local_search",
        "snapshot_id": snapshot_id,
        "optimal": False,
        "exactness": None,
        "consensus_validation": False,
        "valid_fee_satoshis": None,
        "fee_is_valid_revenue": False,
        "candidates_generated": None,
        "candidates_evaluated": None,
        "invalid_moves": None,
        "inference_seconds": None,
        "total_seconds": None,
        "baseline_valid_fee_satoshis": None,
        "model_name": None,
        "model_version": None,
        "model_fingerprint": None,
        "fallback": True,
    }
    if blocked:
        base.update({
            "status": "unsupported",
            "error": blocked,
            "fallback_reason": blocked,
            "validation_status": None,
        })
        return base
    ranker = None
    fallback_reason = None
    model_name = None
    try:
        from experiments.ml_local_search.xgb_rank import load_ranker

        ranker = load_ranker(ARTIFACT)
        model_name = ranker.bundle.get("model_name")
    except Exception as exc:
        ranker = None
        fallback_reason = f"{type(exc).__name__}: {exc}"
    result = select_fee_improving_local_search(
        frame,
        capacity,
        proposal="fee_rate",
        move_ranker=ranker,
        order_full_batch=True,
        pair_removal=False,
    )
    validation = result.get("validation") or {}
    reliable = validation.get("status") in {"pass", "empty"} and bool(result.get("total_fee_reliable"))
    fee = result.get("total_fee_satoshis") if reliable else None
    search = result.get("search") or {}
    applied = bool(search.get("ml_guidance_applied"))
    if ranker is not None and not applied:
        fallback_reason = search.get("guidance_error") or fallback_reason or "The ranker did not score a candidate batch."
    fingerprint = None
    if ARTIFACT.is_file() and applied:
        import hashlib
        digest = hashlib.sha256()
        with ARTIFACT.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        fingerprint = digest.hexdigest()
    base.update({
        "status": result.get("status"),
        "error": result.get("error"),
        "validation_status": validation.get("status"),
        "valid_fee_satoshis": None if fee is None else float(fee),
        "fee_is_valid_revenue": bool(reliable and fee is not None),
        "candidates_generated": search.get("candidates_generated"),
        "candidates_evaluated": search.get("candidates_evaluated"),
        "invalid_moves": search.get("invalid_moves"),
        "accepted_improvements": search.get("accepted_improvements"),
        "inference_seconds": search.get("guidance_seconds") if applied else None,
        "total_seconds": (result.get("runtime") or {}).get("total_seconds"),
        "baseline_valid_fee_satoshis": (result.get("baseline") or {}).get("total_fee_satoshis"),
        "model_name": model_name if applied else None,
        "model_version": "xgb_fee_delta" if applied else None,
        "model_fingerprint": fingerprint,
        "fallback": not applied,
        "fallback_reason": None if applied else fallback_reason,
        "stop_reason": search.get("stop_reason"),
    })
    return base
