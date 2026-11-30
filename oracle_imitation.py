"""Imitation of exact MaxDCK inclusion on small instances.

The production AI block is not modified. This selector is an experiment.
Its numerator is a predicted inclusion probability, not a satoshi fee.
``optimal`` stays false. A failed prototype check publishes no fee.

Training labels are allowed only from development instances whose pathwidth
solve returned ``optimal: true``. Features do not read that set.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np
import pandas as pd

from data_contract import fee_measurement, size_measurement
from dependency_graph import build_dependency_graph
from dependency_selector import _select

FEATURE_NAMES = (
    "fee",
    "size",
    "fee_rate",
    "ancestor_fee",
    "ancestor_size",
    "ancestor_fee_rate",
    "depth",
    "conflict_count",
    "size_over_capacity",
)
FEE_FEATURE_NAMES = frozenset({"fee", "fee_rate", "ancestor_fee", "ancestor_fee_rate"})
STRUCTURE_FEATURE_NAMES = tuple(name for name in FEATURE_NAMES if name not in FEE_FEATURE_NAMES)

LOGISTIC_C = 1.0
LOGISTIC_MAX_ITER = 500
LOGISTIC_RANDOM_STATE = 0
BUILDER = "oracle_imitation"
VERSION = "oracle-inclusion-logistic-1"

DEVELOPMENT_SEEDS = tuple(range(14001, 14009))
HELD_OUT_SEEDS = tuple(range(14101, 14107))
STRUCTURES = ("trap", "independent", "chain", "conflict")
MIN_HELD_OUT_OPTIMAL = 8
REGRET_GAIN_PERCENTAGE_POINTS = 0.5
MAX_MEDIAN_SLOWDOWN = 5.0


def capacity_vb(limit: int) -> dict[str, Any]:
    return {"column": "vsize_vb", "unit": "vB", "limit": int(limit)}


def make_trap(seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Three-transaction pool where the ancestor greedy is fee-suboptimal.

    A medium singleton has a higher fee rate than the parent-child package,
    but the package's total fee is higher and it fills the capacity. The
    remainder after the singleton is smaller than the parent, so the greedy
    cannot add the package afterwards.
    """
    rng = np.random.default_rng(int(seed) + 17)
    parent_size = int(rng.integers(40, 61))
    child_size = int(rng.integers(20, parent_size))
    parent_fee = int(rng.integers(5, 25))
    child_fee = int(rng.integers(90, 160))
    package = parent_fee + child_fee
    limit = parent_size + child_size
    threshold = parent_size * package / limit
    other_fee = int(np.floor(threshold)) + 1
    if not threshold < other_fee < package:
        raise ValueError(f"Seed {seed} did not produce a strict greedy gap.")
    frame = pd.DataFrame([
        _row(f"trap-{seed}-parent", parent_fee, parent_size, [{"kind": "coinbase"}]),
        _row(f"trap-{seed}-child", child_fee, child_size, [_parent(f"trap-{seed}-parent", 0)]),
        _row(f"trap-{seed}-other", other_fee, parent_size, [{"kind": "coinbase"}]),
    ])
    return frame, capacity_vb(limit)


def transaction_features(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    graph: Optional[dict[str, Any]] = None,
) -> dict[str, dict[str, float]]:
    """Pre-decision features. The optimal set is not an input."""
    built = graph if graph is not None else build_dependency_graph(frame)
    nodes = {str(node["txid"]): node for node in built.get("nodes") or []}
    conflicts: dict[str, int] = {txid: 0 for txid in nodes}
    for group in built.get("conflicts") or []:
        members = [str(txid) for txid in group.get("txids") or []]
        extra = max(0, len(set(members)) - 1)
        for txid in set(members):
            conflicts[txid] = conflicts.get(txid, 0) + extra
    limit = float(capacity.get("limit") or 0)
    rows = _indexed_rows(frame)
    own_fee: dict[str, float] = {}
    own_size: dict[str, float] = {}
    for txid, row in rows.items():
        fee = fee_measurement(row)
        size = size_measurement(row, capacity)
        if fee["fee_reliable"] and size["size_reliable"]:
            own_fee[txid] = float(fee["fee_satoshis"])
            own_size[txid] = float(size["size"])
    features: dict[str, dict[str, float]] = {}
    for txid in own_fee:
        node = nodes.get(txid) or {}
        ancestors = [str(item) for item in node.get("ancestor_txids") or [] if str(item) in own_fee]
        members = ancestors + [txid]
        ancestor_fee = float(sum(own_fee[item] for item in members))
        ancestor_size = float(sum(own_size[item] for item in members))
        size = own_size[txid]
        features[txid] = {
            "fee": own_fee[txid],
            "size": size,
            "fee_rate": own_fee[txid] / size,
            "ancestor_fee": ancestor_fee,
            "ancestor_size": ancestor_size,
            "ancestor_fee_rate": ancestor_fee / ancestor_size if ancestor_size else 0.0,
            "depth": float(len(ancestors)),
            "conflict_count": float(conflicts.get(txid, 0)),
            "size_over_capacity": size / limit if limit else 0.0,
        }
    return features


def inclusion_labels(features: dict[str, dict[str, float]], optimal_txids: list[str]) -> list[tuple[dict[str, float], int]]:
    chosen = {str(txid) for txid in optimal_txids}
    return [(features[txid], 1 if txid in chosen else 0) for txid in sorted(features)]


def fit_inclusion_model(
    samples: list[tuple[dict[str, float], int]],
    feature_names: tuple[str, ...] = FEATURE_NAMES,
) -> dict[str, Any]:
    """Fit on the rows passed in. This function does not load a pool."""
    names = tuple(feature_names)
    if len(samples) < 2:
        return _unfit("At least two labeled transactions are required.")
    labels = [int(label) for _features, label in samples]
    if len(set(labels)) < 2:
        return _unfit("The development labels contain only one class.")
    matrix = np.asarray([[float(row[name]) for name in names] for row, _label in samples], dtype=float)
    if not np.isfinite(matrix).all():
        return _unfit("A development feature is not finite.")
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    classifier = LogisticRegression(
        C=LOGISTIC_C,
        class_weight="balanced",
        max_iter=LOGISTIC_MAX_ITER,
        random_state=LOGISTIC_RANDOM_STATE,
    )
    classifier.fit(scaled, np.asarray(labels, dtype=int))
    scale = [float(value) if float(value) else 1.0 for value in scaler.scale_]
    return {
        "status": "fitted",
        "kind": "logistic_inclusion",
        "feature_names": list(names),
        "mean": [float(value) for value in scaler.mean_],
        "scale": scale,
        "coef": [float(value) for value in classifier.coef_.ravel()],
        "intercept": float(classifier.intercept_.ravel()[0]),
        "hyperparameters": {
            "C": LOGISTIC_C,
            "class_weight": "balanced",
            "max_iter": LOGISTIC_MAX_ITER,
            "random_state": LOGISTIC_RANDOM_STATE,
        },
        "train_rows": int(len(samples)),
        "train_positive": int(sum(labels)),
        "fee_features_included": any(name in FEE_FEATURE_NAMES for name in names),
    }


def select_oracle_imitation(
    frame: pd.DataFrame,
    capacity: dict[str, Any],
    model: dict[str, Any],
    graph: Optional[dict[str, Any]] = None,
    *,
    trace_memory: bool = False,
) -> dict[str, Any]:
    """Greedy ancestor packages ordered by predicted inclusion probability."""
    if not isinstance(frame, pd.DataFrame) or frame.empty or "txid" not in frame.columns:
        return _closed("The snapshot has no usable transaction table.")
    if model.get("status") != "fitted":
        return _closed(str(model.get("reason") or "The inclusion model is not fitted."))
    names = [str(name) for name in model.get("feature_names") or []]
    try:
        mean = [float(value) for value in model["mean"]]
        scale = [float(value) for value in model["scale"]]
        coef = [float(value) for value in model["coef"]]
        intercept = float(model["intercept"])
    except (KeyError, TypeError, ValueError):
        return _closed("The inclusion model coefficients are incomplete.")
    if not (len(names) == len(mean) == len(scale) == len(coef)) or not names:
        return _closed("The inclusion model feature list does not match its coefficients.")
    try:
        features = transaction_features(frame, capacity, graph)
    except (TypeError, ValueError, KeyError) as exc:
        return _closed(f"Features could not be built: {exc}")

    if not features:
        return _closed("No transaction had a reliable fee and size.")
    for row in features.values():
        missing_name = next((name for name in names if name not in row), None)
        if missing_name is not None:
            return _closed(f"Feature {missing_name} is not available. No fee was computed.")

    def value_of(txid: str) -> Optional[float]:
        row = features.get(str(txid))
        if row is None:
            return None
        return _probability(row, names, mean, scale, coef, intercept)

    result = _select(
        frame,
        capacity,
        graph,
        value_of=value_of,
        builder=BUILDER,
        version=VERSION,
        policy="predicted_inclusion_probability_per_incremental_size",
        trace_memory=trace_memory,
    )
    result["model"] = {
        "kind": model.get("kind"),
        "feature_names": names,
        "fee_features_included": bool(model.get("fee_features_included")),
        "train_rows": model.get("train_rows"),
        "hyperparameters": model.get("hyperparameters"),
        "selection_policy": (
            "Ancestor packages are ordered by the sum of predicted optimal-inclusion "
            "probabilities divided by incremental size. The probability is not a satoshi fee."
        ),
    }
    result["optimal"] = False
    return _hide_invalid_fee(result)


def regret_ratio(optimal_fee: Optional[float], fee: Optional[float]) -> Optional[float]:
    """(optimal - fee) / optimal. The denominator is the optimal fee."""
    if optimal_fee is None or fee is None:
        return None
    if optimal_fee <= 0:
        return None
    return (float(optimal_fee) - float(fee)) / float(optimal_fee)


def _probability(
    row: dict[str, float],
    names: list[str],
    mean: list[float],
    scale: list[float],
    coef: list[float],
    intercept: float,
) -> float:
    score = intercept
    for index, name in enumerate(names):
        width = scale[index] if scale[index] else 1.0
        score += coef[index] * ((float(row[name]) - mean[index]) / width)
    if score >= 0:
        expo = np.exp(-score)
        return float(1.0 / (1.0 + expo))
    expo = np.exp(score)
    return float(expo / (1.0 + expo))


def _hide_invalid_fee(result: dict[str, Any]) -> dict[str, Any]:
    validation = result.get("validation") or {}
    if validation.get("status") not in {"pass", "empty"}:
        result["status"] = "failed"
        result["total_fee_satoshis"] = None
        result["total_fee_reliable"] = False
        if not result.get("error"):
            result["error"] = "Prototype validation did not pass. The fee is omitted."
    return result


def _closed(reason: str) -> dict[str, Any]:
    return {
        "builder": BUILDER,
        "builder_version": VERSION,
        "status": "failed",
        "error": reason,
        "optimal": False,
        "txids": [],
        "total_fee_satoshis": None,
        "total_fee_reliable": False,
        "validation": {"status": "fail", "consensus_validation": False},
        "model": None,
    }


def _unfit(reason: str) -> dict[str, Any]:
    return {"status": "failed", "reason": reason, "kind": "logistic_inclusion"}


def _indexed_rows(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    if "txid" not in frame.columns:
        return {}
    columns = [
        column
        for column in ("txid", "fee", "size", "vsize_vb", "vsize_reliable", "input_refs")
        if column in frame.columns
    ]
    return {str(record["txid"]): record for record in frame.loc[:, columns].to_dict(orient="records") if record.get("txid")}


def _row(txid: str, fee: int, vsize: int, refs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": fee / vsize,
        "size": vsize,
        "vsize": vsize,
        "vsize_vb": vsize,
        "vsize_reliable": True,
        "weight": vsize * 4,
        "weight_from_api": True,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _parent(txid: str, vout: int) -> dict[str, Any]:
    return {"kind": "parent", "txid": txid, "vout": vout, "confirmed": False}
