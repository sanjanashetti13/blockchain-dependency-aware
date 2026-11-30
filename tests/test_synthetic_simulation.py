"""Observed-information simulation. Builders receive only the observed frame."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from candidate_validation import validate_candidate
from data_contract import dependency_data_coverage
from dck_pathwidth import select_pathwidth_exact
from dependency_graph import build_dependency_graph
from dependency_selector import select_dependency_fee_rate
from live_hub import get_hub
from synthetic_mempool import STRUCTURES, best_fee_by_enumeration, simulate_mempool


ROOT = Path(__file__).resolve().parents[1]
CAPACITY = {"column": "vsize_vb", "unit": "vB", "limit": 5000}


def test_same_seed_and_visibility_reproduce_the_observed_dataset():
    first, ground_a, truth_a = simulate_mempool(25, 41, structure="mixed", dependency_visibility=0.5)
    second, ground_b, truth_b = simulate_mempool(25, 41, structure="mixed", dependency_visibility=0.5)
    assert first["txid"].tolist() == second["txid"].tolist()
    assert first["fee"].tolist() == second["fee"].tolist()
    assert first["input_refs"].tolist() == second["input_refs"].tolist()
    assert ground_a["input_refs"].tolist() == ground_b["input_refs"].tolist()
    assert truth_a["dataset_id"] == truth_b["dataset_id"]
    assert len(set(truth_a["txids"])) == 25


def test_every_structure_has_integer_sizes_and_valid_ground_truth_parents():
    for structure in STRUCTURES:
        _observed, ground, truth = simulate_mempool(18, 9, structure=structure, dependency_visibility=1.0)
        present = set(truth["txids"])
        assert ground["txid"].is_unique
        assert set(ground["vsize_vb"]) <= set(range(100, 251))
        for refs in ground["input_refs"]:
            assert isinstance(refs, list)
            for ref in refs:
                if ref.get("kind") == "parent":
                    assert ref["txid"] in present
                    assert ref["confirmed"] is False
                    assert isinstance(ref["vout"], int)


def test_hidden_parents_are_not_treated_as_confirmed():
    observed, ground, truth = simulate_mempool(
        30,
        17,
        structure="shallow",
        dependency_visibility=0.0,
        confirmed_external_rate=0.0,
    )
    hidden = set(truth["observation_report"]["hidden_parent_txids"])
    assert hidden
    present = set(truth["txids"])
    for refs in observed["input_refs"]:
        if not isinstance(refs, list):
            continue
        for ref in refs:
            if ref.get("kind") != "parent":
                continue
            assert ref["txid"] not in hidden
            assert ref["txid"] not in present
            assert ref.get("confirmed") is False
    graph = build_dependency_graph(observed)
    coverage = dependency_data_coverage(observed, graph)
    assert coverage["transactions_with_partial_inputs"] > 0
    selected = select_dependency_fee_rate(observed, CAPACITY, graph)
    ground_ids = {
        txid
        for txid, refs in zip(ground["txid"], ground["input_refs"])
        if isinstance(refs, list) and refs and refs[0].get("kind") == "parent"
    }
    assert ground_ids.isdisjoint(selected["txids"])


def test_observed_selector_cannot_read_a_hidden_parent_edge():
    observed, ground, truth = simulate_mempool(16, 5, structure="deep_chain", dependency_visibility=0.0)
    observed_graph = build_dependency_graph(observed)
    ground_graph = build_dependency_graph(ground)
    observed_edges = {(edge["parent_txid"], edge["child_txid"]) for edge in observed_graph["edges"]}
    ground_edges = {(edge["parent_txid"], edge["child_txid"]) for edge in ground_graph["edges"]}
    assert ground_edges
    assert observed_edges.isdisjoint(ground_edges)
    assert "hidden_parent_txids" not in json.dumps({
        key: value for key, value in truth["observation"].items()
    })


def test_full_visibility_keeps_ground_truth_edges_visible():
    observed, ground, _truth = simulate_mempool(12, 3, structure="mixed", dependency_visibility=1.0)
    assert observed["input_refs"].tolist() == ground["input_refs"].tolist()


def test_explicit_confirmed_external_parent_is_distinct_from_omission():
    observed, _ground, _truth = simulate_mempool(
        20,
        8,
        structure="shallow",
        dependency_visibility=0.0,
        confirmed_external_rate=1.0,
    )
    confirmed = [
        ref
        for refs in observed["input_refs"]
        if isinstance(refs, list)
        for ref in refs
        if ref.get("kind") == "parent" and ref.get("confirmed") is True
    ]
    assert confirmed
    assert all(str(ref["txid"]).startswith("external-confirmed_external-") for ref in confirmed)


def test_selected_observed_candidate_passes_validation():
    observed, _ground, _truth = simulate_mempool(20, 13, structure="conflicts", dependency_visibility=0.8)
    graph = build_dependency_graph(observed)
    selected = select_dependency_fee_rate(observed, CAPACITY, graph)
    validation = validate_candidate(observed, selected["txids"], CAPACITY, graph)
    assert validation["status"] == "pass"
    assert validation["within_capacity"] is True
    assert validation["conflict_free"] is True
    assert selected["optimal"] is False


def test_exact_chain_is_exact_and_a_wide_instance_is_not_labeled_optimal():
    observed, _ground, _truth = simulate_mempool(
        8,
        2,
        structure="deep_chain",
        dependency_visibility=1.0,
        capacity_vb=20,
        vsize_low=2,
        vsize_high=2,
        fee_low=10,
        fee_high=40,
    )
    capacity = {"column": "vsize_vb", "unit": "vB", "limit": 20}
    exact = select_pathwidth_exact(observed, capacity, time_limit_seconds=5)
    assert exact["exactness"] == "exact"
    assert exact["optimal"] is True
    enumerated = best_fee_by_enumeration(observed, 20)
    assert exact["total_fee_satoshis"] == enumerated["optimal_fee_satoshis"]

    wide, _ground, _truth = simulate_mempool(12, 4, structure="fanout", dependency_visibility=1.0)
    unsupported = select_pathwidth_exact(wide, CAPACITY, time_limit_seconds=1)
    assert unsupported["status"] != "success"
    assert unsupported["optimal"] is False
    assert unsupported["txids"] == []
    assert unsupported["total_fee_satoshis"] is None


def test_simulation_does_not_rewrite_historical_outputs(tmp_path, monkeypatch):
    historical = ROOT / "experiment_outputs" / "scalability_primary" / "rows.jsonl"
    before = historical.read_bytes()
    simulate_mempool(10, 1, structure="independent", dependency_visibility=0.25)
    assert historical.read_bytes() == before
    assert not (tmp_path / "rows.jsonl").exists()


@pytest.fixture(scope="module")
def client():
    from api_server import app

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def _clean():
    import api_server

    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    api_server._frozen = None
    api_server._frozen_at = None
    api_server._blocks.clear()
    state = get_hub().state
    with state._lock:
        state._transactions.clear()
    yield
    api_server._snapshots.clear()
    api_server._active_snapshot_id = None
    api_server._frozen = None
    api_server._frozen_at = None
    api_server._blocks.clear()


def test_api_simulation_summary_omits_hidden_parent_ids(client: TestClient):
    response = client.post("/api/snapshots/synthetic", json={
        "n": 20,
        "seed": 6,
        "structure": "shallow",
        "dependency_visibility": 0.0,
        "capacity_vb": 5000,
    })
    assert response.status_code == 200
    body = response.json()
    assert body["data_source"] == "synthetic"
    summary = body["synthetic"]
    assert summary["dataset_id"] == "sim-shallow-n20-seed6-vis0.00"
    assert summary["unresolved_parents"] > 0
    assert summary["unresolved_parents"] > 0
    encoded = json.dumps(summary)
    assert "hidden_parent" not in encoded
    assert "external-" not in encoded
    graph = client.get(f"/api/snapshots/{body['snapshot_id']}/graph")
    assert graph.status_code == 200
    coverage = graph.json()["data_coverage"]
    assert coverage["transactions_with_partial_inputs"] > 0
    assert all(edge["parent_txid"].startswith("synthetic-") for edge in graph.json().get("edges") or [])


def test_unknown_structure_is_a_client_error(client: TestClient):
    response = client.post("/api/snapshots/synthetic", json={"n": 4, "seed": 1, "structure": "chain"})
    assert response.status_code == 400
    assert "Unknown structure" in response.json()["detail"]
