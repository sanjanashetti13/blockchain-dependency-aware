"""Dependency-aware selection, validation, and the measurement contract."""

from __future__ import annotations

import pandas as pd

from block_builder import build_miner_block
from candidate_validation import validate_candidate
from data_contract import dependency_data_coverage, fee_measurement
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate, select_dependency_ml, select_optimized_from_miner
from synthetic_mempool import best_fee_by_enumeration
from snapshot_contract import annotate_provider_mempool_index
from research_metrics import percent_change, summarize


def _tx(txid, fee, vsize, refs, fee_rate=None):
    return {
        "txid": txid,
        "fee": fee,
        "fee_rate": (None if fee is None else fee / vsize) if fee_rate is None else fee_rate,
        "size": vsize,
        "vsize": vsize,
        "vsize_vb": vsize,
        "vsize_reliable": True,
        "weight": vsize * 4,
        "weight_from_api": True,
        "found_at": "2026-01-01T00:00:00+00:00",
        "input_refs": refs,
    }


def _parent(txid, vout, confirmed=False):
    return {"kind": "parent", "txid": txid, "vout": vout, "confirmed": confirmed}


def _capacity(limit=1_000_000):
    return {"column": "vsize_vb", "unit": "vB", "limit": limit}


def test_fee_total_uses_satoshis_and_includes_the_required_parent():
    frame = pd.DataFrame([
        _tx("parent", 100, 100, [{"kind": "coinbase"}], fee_rate=1),
        _tx("child", 50, 10, [_parent("parent", 0)], fee_rate=50),
        _tx("other", 40, 10, [{"kind": "coinbase"}], fee_rate=40),
    ])
    miner = build_miner_block(frame, size_col="vsize_vb", block_size_limit=20)
    assert list(miner["txid"]) == ["child", "other"]
    selected = select_dependency_fee_rate(frame, _capacity(20))
    assert selected["status"] == "success"
    assert selected["txids"] == ["other"]
    assert "child" not in selected["txids"]
    assert selected["total_fee_satoshis"] == 40
    assert selected["validation"]["status"] == "pass"
    assert selected["optimal"] is False
    runtime = selected["runtime"]
    assert runtime["coverage_seconds"] >= 0
    assert runtime["normalization_seconds"] >= 0
    assert runtime["selection_seconds"] >= 0
    assert runtime["validation_seconds"] >= 0
    before = list(selected["txids"])
    selected["validation"]
    assert selected["txids"] == before


def test_overlapping_ancestors_are_counted_once_and_order_is_valid():
    frame = pd.DataFrame([
        _tx("parent", 100, 50, [{"kind": "coinbase"}]),
        _tx("left", 100, 50, [_parent("parent", 0)]),
        _tx("right", 80, 50, [_parent("parent", 1)]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(150))
    assert selected["total_fee_satoshis"] == 280
    assert selected["txids"].index("parent") < selected["txids"].index("left")
    assert selected["txids"].index("parent") < selected["txids"].index("right")
    assert selected["validation"]["conflict_free"] is True
    assert selected["validation"]["duplicate_count"] == 0


def test_same_outpoint_cannot_be_selected_twice():
    frame = pd.DataFrame([
        _tx("rich", 500, 100, [_parent("outside", 0)]),
        _tx("poor", 100, 100, [_parent("outside", 0)]),
    ])
    # Both parents are unresolved, so neither package is reliable.
    refused = select_dependency_fee_rate(frame, _capacity(200))
    assert refused["status"] == "failed"
    assert "complete" in refused["error"].lower() or "invent" in refused["error"].lower()

    confirmed = pd.DataFrame([
        _tx("rich", 500, 100, [_parent("outside", 0, confirmed=True)]),
        _tx("poor", 100, 100, [_parent("outside", 0, confirmed=True)]),
    ])
    selected = select_dependency_fee_rate(confirmed, _capacity(200))
    assert selected["txids"] == ["rich"]
    assert selected["validation"]["conflict_free"] is True


def test_different_outputs_of_one_parent_are_both_allowed():
    frame = pd.DataFrame([
        _tx("parent", 10, 40, [{"kind": "coinbase"}]),
        _tx("a", 30, 40, [_parent("parent", 0)]),
        _tx("b", 20, 40, [_parent("parent", 1)]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(120))
    assert set(selected["txids"]) == {"parent", "a", "b"}
    assert selected["total_fee_satoshis"] == 60


def test_missing_inputs_and_missing_fees_are_not_invented():
    frame = pd.DataFrame([
        _tx("known", 25, 50, [{"kind": "coinbase"}]),
        {"txid": "unknown", "fee": 999, "fee_rate": 99, "size": 10, "vsize_vb": 10, "vsize_reliable": True, "weight": 40, "found_at": "2026-01-01T00:00:00+00:00"},
        _tx("nofee", None, 10, [{"kind": "coinbase"}]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(100))
    assert selected["txids"] == ["known"]
    reasons = {item["txid"]: item["reason"] for item in selected["decisions"]}
    assert reasons["unknown"] == "unavailable_inputs"
    assert reasons["nofee"] == "unreliable_fee"
    assert fee_measurement({"fee": None})["fee_reliable"] is False
    graph = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, graph)
    assert coverage["transactions_with_unavailable_inputs"] == 1
    assert "unknown" in coverage["transactions_excluded_from_reliable_selection"]


def test_both_greedy_selectors_can_miss_the_exact_fee_maximum():
    """Parent 10/50, child 100/50, independent 60/50, capacity 100.

    The child package is worth 110 and fills the block. Ancestor fee-rate
    takes the independent transaction first because 60/50 beats 110/100,
    then adds the parent, for 70. A hybrid score with the same ordering
    does the same. A score that ranks the child package first reaches 110.
    """
    frame = pd.DataFrame([
        _tx("parent", 10, 50, [{"kind": "coinbase"}]),
        _tx("child", 100, 50, [_parent("parent", 0)]),
        _tx("other", 60, 50, [{"kind": "coinbase"}]),
    ])
    capacity = _capacity(100)
    graph = build_dependency_graph(frame)
    exact = best_fee_by_enumeration(frame, 100)
    fee = select_dependency_fee_rate(frame, capacity, graph=graph)
    score_like_fee = select_dependency_ml(
        frame,
        capacity,
        {"parent": 10.0, "child": 100.0, "other": 60.0},
        model={"active_version": "test", "model_role": "legacy_unvalidated"},
        graph=graph,
    )
    score_prefers_child = select_dependency_ml(
        frame,
        capacity,
        {"parent": 1.0, "child": 1000.0, "other": 1.0},
        model={"active_version": "test", "model_role": "legacy_unvalidated"},
        graph=graph,
    )
    assert exact["optimal_fee_satoshis"] == 110
    assert fee["total_fee_satoshis"] == 70
    assert score_like_fee["total_fee_satoshis"] == 70
    assert score_prefers_child["total_fee_satoshis"] == 110
    for result in (fee, score_like_fee, score_prefers_child):
        assert result["validation"]["status"] == "pass"
        assert result["optimal"] is False
        assert result["total_fee_satoshis"] <= exact["optimal_fee_satoshis"]


def test_conflict_oracle_picks_the_higher_fee_when_rates_agree():
    frame = pd.DataFrame([
        _tx("low", 50, 40, [_parent("external", 0, confirmed=True)]),
        _tx("high", 80, 40, [_parent("external", 0, confirmed=True)]),
    ])
    capacity = _capacity(100)
    graph = build_dependency_graph(frame)
    exact = best_fee_by_enumeration(frame, 100)
    fee = select_dependency_fee_rate(frame, capacity, graph=graph)
    agrees = select_dependency_ml(
        frame,
        capacity,
        {"low": 50.0, "high": 80.0},
        model={"active_version": "test", "model_role": "legacy_unvalidated"},
        graph=graph,
    )
    prefers_low = select_dependency_ml(
        frame,
        capacity,
        {"low": 100.0, "high": 1.0},
        model={"active_version": "test", "model_role": "legacy_unvalidated"},
        graph=graph,
    )
    assert exact["optimal_fee_satoshis"] == 80
    assert fee["total_fee_satoshis"] == 80
    assert agrees["total_fee_satoshis"] == 80
    assert prefers_low["total_fee_satoshis"] == 50
    assert prefers_low["validation"]["conflict_free"] is True
    assert "high" not in prefers_low["txids"]



def test_ml_selector_uses_scores_and_keeps_the_same_constraints():
    frame = pd.DataFrame([
        _tx("parent", 10, 50, [{"kind": "coinbase"}]),
        _tx("child", 10, 50, [_parent("parent", 0)]),
        _tx("solo", 10, 50, [{"kind": "coinbase"}]),
    ])
    # Fee rates are tied. The ML score prefers the solo transaction when only 50 vB fit.
    selected = select_dependency_ml(
        frame,
        _capacity(50),
        {"parent": 0.1, "child": 0.1, "solo": 5.0},
        model={"active_version": "test", "model_role": "legacy_unvalidated", "warning": "unvalidated"},
    )
    assert selected["txids"] == ["solo"]
    assert selected["model"]["predictions_are_validated"] is False
    wider = select_dependency_ml(
        frame,
        _capacity(100),
        {"parent": 1.0, "child": 9.0, "solo": 0.1},
        model={"active_version": "test", "model_role": "legacy_unvalidated", "warning": "unvalidated"},
    )
    assert wider["txids"] == ["parent", "child"]
    assert wider["validation"]["dependency_order_valid"] is True
    miner = validate_candidate(frame, ["child"], _capacity(100), build_dependency_graph(frame))
    assert miner["status"] == "fail"
    assert miner["consensus_validation"] is False


def test_dependency_builder_endpoint_stays_on_the_frozen_snapshot():
    from fastapi.testclient import TestClient

    import api_server
    from live_hub import get_hub
    from live_mempool import normalize_live_transactions

    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    state = get_hub().state
    with state._lock:
        state._transactions.clear()
    state.upsert_batch(normalize_live_transactions([
        _tx("parent", 100, 100, [{"kind": "coinbase"}]),
        _tx("child", 50, 40, [_parent("parent", 0)]),
    ]))
    with TestClient(api_server.app) as client:
        frozen = client.post("/api/freeze")
        assert frozen.status_code == 200
        snapshot_id = frozen.json()["snapshot_id"]
        graph = client.get(f"/api/snapshots/{snapshot_id}/graph")
        built = client.post("/api/blocks/dependency-fee", json={})
        miner = client.post("/api/blocks/miner", json={})
    assert graph.status_code == 200
    assert graph.json()["data_coverage"]["transactions_with_complete_inputs"] == 2
    assert built.status_code == 200
    body = built.json()
    assert body["status"] == "success"
    assert body["txids"][0] == "parent"
    assert "child" in body["txids"]
    assert body["validation"]["consensus_validation"] is False
    assert body["optimal"] is False
    assert body["eligibility"]["snapshot_transactions"] == 2
    assert body["eligibility"]["eligible_transactions"] == 2
    miner_body = miner.json()
    assert miner_body["validation"]["status"] == "pass"
    assert miner_body["status"] == "success"
    assert miner_body["txids"]
    assert miner_body["tx_count"] == len(miner_body["txids"])
    assert isinstance(miner_body["total_size"], (int, float))
    assert miner_body["fee_is_valid_revenue"] is True
    assert miner_body["valid_fee_satoshis"] is not None
    assert miner_body["valid_fee_satoshis"] <= body["valid_fee_satoshis"]
    assert set(miner_body["txids"]) <= set(body["txids"])
    assert miner_body["raw_fee_satoshis"] == miner_body["total_fee_satoshis"]
    assert miner_body["runtime"]["selection_seconds"] >= 0
    assert isinstance(miner_body["validation"]["order_violations"], list)
    assert isinstance(miner_body["validation"]["conflicts"], list)
    assert body["valid_fee_satoshis"] == body["total_fee_satoshis"]
    assert body["fee_is_valid_revenue"] is True
    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    with state._lock:
        state._transactions.clear()


def test_provider_index_absence_does_not_make_an_external_parent_selectable():
    frame = pd.DataFrame([
        _tx("solo", 100, 50, [_parent("confirmed-utxo", 0)]),
        _tx("blocked", 80, 40, [_parent("still-in-mempool", 1)]),
        _tx("other", 30, 20, [_parent("another-confirmed", 0)]),
    ])
    annotate_provider_mempool_index(frame, {"solo", "blocked", "other", "still-in-mempool"})
    frame.attrs["provider_mempool_index"] = {"status": "available", "captured": True, "count": 4}
    graph = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, graph)
    assert coverage["transactions_with_complete_inputs"] == 0
    assert coverage["reliable_dependency_selection_possible"] is False
    assert coverage["provider_mempool_index"]["status"] == "available"
    selected = select_dependency_fee_rate(frame, _capacity(200), graph)
    assert selected["status"] == "failed"


def test_source_confirmed_parents_can_be_selected_without_using_the_index_as_proof():
    frame = pd.DataFrame([
        _tx("solo", 100, 50, [_parent("confirmed-utxo", 0, confirmed=True)]),
        _tx("blocked", 80, 40, [_parent("still-in-mempool", 1)]),
        _tx("other", 30, 20, [_parent("another-confirmed", 0, confirmed=True)]),
    ])
    annotate_provider_mempool_index(frame, {"solo", "blocked", "other", "still-in-mempool"})
    frame.attrs["provider_mempool_index"] = {
        "status": "available",
        "captured": True,
        "count": 4,
        "reason": None,
    }
    graph = build_dependency_graph(frame)
    coverage = dependency_data_coverage(frame, graph)
    assert coverage["transactions_with_complete_inputs"] == 2
    assert coverage["transactions_with_partial_inputs"] == 1
    assert coverage["reliable_dependency_selection_possible"] is True
    selected = select_dependency_fee_rate(frame, _capacity(200), graph)
    assert selected["status"] == "success"
    assert selected["txids"] == ["other", "solo"]
    assert "blocked" not in selected["txids"]
    assert selected["validation"]["status"] == "pass"
    assert selected["validation"]["consensus_validation"] is False
    reasons = {item["txid"]: item["reason"] for item in selected["decisions"]}
    assert reasons["blocked"] == "partial_dependencies"


def test_equal_rate_prefers_the_larger_txid_and_a_large_pool_stays_fast():
    frame = pd.DataFrame([
        _tx("m", 50, 100, [{"kind": "coinbase"}]),
        _tx("a", 50, 100, [{"kind": "coinbase"}]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(100))
    assert selected["txids"] == ["m"]
    assert selected["status"] == "success"

    wide = []
    for index in range(2500):
        wide.append(_tx(f"t{index:05d}", 20 + (index % 7), 80, [{"kind": "parent", "txid": f"u{index}", "vout": 0, "confirmed": True}]))
    started = select_dependency_fee_rate(pd.DataFrame(wide), _capacity(1_000_000))
    assert started["status"] == "success"
    assert started["validation"]["status"] == "pass"
    assert started["runtime"]["selection_seconds"] < 8


def test_fee_primary_ai_keeps_the_higher_fee_when_the_score_disagrees(monkeypatch):
    from block_builder import build_dependency_aware_ai_block

    frame = pd.DataFrame([
        _tx("rich", 500, 50, [{"kind": "coinbase"}]),
        _tx("favored", 20, 50, [{"kind": "coinbase"}]),
    ])

    def fake_score(df, _ranker, _features, _calibrator, **_kwargs):
        scored = df.copy()
        scored["final_score"] = scored["txid"].map({"rich": 0.1, "favored": 100.0})
        return scored

    monkeypatch.setattr("block_builder._score_pool_for_ai", fake_score)
    capacity = _capacity(50)
    score_first = build_dependency_aware_ai_block(
        frame, object(), [], capacity, model={"active_version": "test"},
    )
    fee_first = build_dependency_aware_ai_block(
        frame, object(), [], capacity, model={"active_version": "test"}, fee_primary=True,
    )
    assert score_first["txids"] == ["favored"]
    assert fee_first["txids"] == ["rich"]
    assert fee_first["validation"]["status"] == "pass"
    assert fee_first["total_fee_satoshis"] == 500
    assert fee_first["model"]["ranking_method"] == "ancestor_fee_rate_ml_tiebreak"
    assert fee_first["optimal"] is False


def test_dependency_aware_ai_uses_existing_hybrid_scores(monkeypatch):
    from block_builder import build_ai_block, build_dependency_aware_ai_block

    frame = pd.DataFrame([
        _tx("parent", 10, 50, [{"kind": "coinbase"}]),
        _tx("child", 10, 40, [_parent("parent", 0)]),
        _tx("solo", 10, 40, [{"kind": "coinbase"}]),
    ])

    def fake_score(df, _ranker, _features, _calibrator, **_kwargs):
        scored = df.copy()
        scored["final_score"] = scored["txid"].map({"parent": 1.0, "child": 5.0, "solo": 4.0})
        return scored

    monkeypatch.setattr("block_builder._score_pool_for_ai", fake_score)
    guided = build_dependency_aware_ai_block(
        frame,
        object(),
        [],
        _capacity(200),
        model={"active_version": "legacy", "model_role": "research", "predictions_are_validated": False},
    )
    assert guided["ai_role"] == "primary_dependency_aware"
    assert guided["policy"] == "incremental_hybrid_score_per_size"
    assert guided["model"]["predictions_are_validated"] is False
    assert guided["status"] == "success"
    assert "parent" in guided["txids"]
    assert guided["txids"].index("parent") < guided["txids"].index("child")
    assert guided["runtime"]["score_seconds"] >= 0
    legacy_source = build_ai_block.__doc__ or ""
    assert "dependency" not in legacy_source.lower()


def test_percentage_change_does_not_mix_missing_fees():
    assert percent_change(150, 100) == 50
    assert percent_change(100, 0) is None
    assert percent_change(None, 100) is None
    stats = summarize([1, 3, None, 5])
    assert stats["n"] == 3
    assert stats["median"] == 3


def test_distinct_scores_do_not_change_a_set_that_already_fits():
    frame = pd.DataFrame([
        _tx("a", 10, 20, [{"kind": "coinbase"}]),
        _tx("b", 12, 20, [{"kind": "coinbase"}]),
        _tx("c", 8, 20, [{"kind": "coinbase"}]),
    ])
    fee = select_dependency_fee_rate(frame, _capacity(100))
    ml = select_dependency_ml(frame, _capacity(100), {"a": 1.0, "b": 100.0, "c": 3.0}, model={"active_version": "test", "model_role": "research", "predictions_are_validated": False})
    assert fee["policy"] == "incremental_ancestor_fee_per_size"
    assert ml["policy"] == "incremental_hybrid_score_per_size"
    assert set(fee["txids"]) == {"a", "b", "c"}
    assert set(ml["txids"]) == set(fee["txids"])
    assert fee["eligibility"]["termination_reason"] == "all_eligible_transactions_selected"
    assert ml["eligibility"]["remaining_unselected_eligible"] == 0
    assert fee["eligibility"]["rejected_capacity"] == 0


def test_distinct_scores_change_the_selection_when_capacity_binds():
    frame = pd.DataFrame([
        _tx("low_fee_high_score", 5, 50, [{"kind": "coinbase"}]),
        _tx("high_fee_low_score", 40, 50, [{"kind": "coinbase"}]),
    ])
    fee = select_dependency_fee_rate(frame, _capacity(50))
    ml = select_dependency_ml(
        frame,
        _capacity(50),
        {"low_fee_high_score": 100.0, "high_fee_low_score": 1.0},
        model={"active_version": "test", "model_role": "research", "predictions_are_validated": False},
    )
    assert fee["txids"] == ["high_fee_low_score"]
    assert ml["txids"] == ["low_fee_high_score"]
    assert fee["eligibility"]["termination_reason"] == "remaining_packages_exceed_capacity"
    assert fee["eligibility"]["rejected_capacity"] == 1
    assert fee["total_fee_satoshis"] == 40
    assert ml["total_fee_satoshis"] == 5


def test_a_partial_parent_stays_excluded_and_does_not_fill_capacity():
    frame = pd.DataFrame([
        _tx("ready", 10, 30, [{"kind": "coinbase"}]),
        _tx("partial", 500, 30, [_parent("missing-parent", 0)]),
    ])
    selected = select_dependency_fee_rate(frame, _capacity(1000))
    assert selected["txids"] == ["ready"]
    assert selected["eligibility"]["eligible_transactions"] == 1
    assert selected["eligibility"]["exclusion_reasons"]["partial_dependencies"] == 1
    assert selected["eligibility"]["termination_reason"] == "all_eligible_transactions_selected"
    assert selected["total_size"] == 30


def test_optimized_block_starts_from_the_miner_ids_and_adds_a_missing_parent():
    parent = _tx("parent", 5, 10, [{"kind": "coinbase"}])
    child = _tx("child", 50, 10, [_parent("parent", 0)])
    other = _tx("other", 40, 10, [{"kind": "coinbase"}])
    frame = pd.DataFrame([parent, child, other])
    miner = build_miner_block(frame, fee_col="fee_rate", size_col="vsize_vb", block_size_limit=10)
    assert miner["txid"].tolist() == ["child"]
    graph = build_dependency_graph(frame)
    invalid = validate_candidate(frame, ["child"], _capacity(10), graph)
    assert invalid["status"] != "pass"
    repaired = select_optimized_from_miner(frame, _capacity(20), ["child"], graph=graph)
    assert repaired["status"] == "success"
    assert repaired["validation"]["status"] == "pass"
    assert repaired["miner_seed"]["initial_txids"] == ["child"]
    assert repaired["miner_seed"]["kept_txids"] == ["child"]
    assert "parent" in repaired["miner_seed"]["added_txids"]
    assert repaired["txids"] == ["parent", "child"]
    assert repaired["total_fee_satoshis"] == 55
    assert repaired["model"]["ranking_method"] == "not_used"


def test_score_tiebreak_changes_only_equal_fee_rates():
    from dependency_selector import select_fee_rate_with_score_tiebreak

    frame = pd.DataFrame([
        _tx("m", 100, 100, [{"kind": "coinbase"}]),
        _tx("z", 100, 100, [{"kind": "coinbase"}]),
        _tx("rich", 300, 100, [{"kind": "coinbase"}]),
    ])
    capacity = _capacity(100)
    pair = frame.iloc[:2]
    ancestor = select_dependency_fee_rate(pair, capacity)
    tiebreak = select_fee_rate_with_score_tiebreak(pair, capacity, {"m": 9.0, "z": 1.0})
    assert ancestor["txids"] == ["z"]
    assert tiebreak["txids"] == ["m"]
    assert tiebreak["validation"]["status"] == "pass"
    rich_ancestor = select_dependency_fee_rate(frame, capacity)
    rich_tie = select_fee_rate_with_score_tiebreak(frame, capacity, {"m": 9.0, "z": 1.0, "rich": 0.0})
    assert rich_ancestor["txids"] == ["rich"]
    assert rich_tie["txids"] == ["rich"]
    assert rich_tie["total_fee_satoshis"] == rich_ancestor["total_fee_satoshis"]
