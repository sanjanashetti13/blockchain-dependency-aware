"""Frozen snapshot identity, immutability, and parent classification."""

from __future__ import annotations

import pandas as pd
import pytest

from comparison_cycle import ComparisonService, CycleControlError
from live_mempool import _row_from_recent_item
from snapshot_contract import dependency_report, schema_report


def _frame(n: int = 3) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append(
            {
                "txid": f"tx{i}",
                "fee": 100.0 + i,
                "fee_rate": 10.0 - i,
                "size": 200.0,
                "weight": 800,
                "found_at": "2026-01-01T00:00:00+00:00",
                "vsize_vb": 200.0,
                "vsize_reliable": True,
                "fee_rate_basis": "sat_per_vb",
            }
        )
    return pd.DataFrame(rows)


class _Hub:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame
        self.reads = 0
        self.seen: list[tuple] = []

    def raw_snapshot(self) -> pd.DataFrame:
        self.reads += 1
        return self.frame

    def network_stats(self) -> dict:
        return {"count": 10}

    def prepare_features(self, df: pd.DataFrame, reference_time) -> pd.DataFrame:
        df.loc[:, "fee"] = -1
        self.seen.append(("prepare", tuple(df["txid"].astype(str))))
        return df.copy()

    def run_inference(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["rank_score"] = out["fee_rate"]
        out["predicted_waittime"] = 3.0
        self.seen.append(("infer", tuple(out["txid"].astype(str))))
        return out

    def build_miner(self, df: pd.DataFrame, limit: int, size_col: str) -> pd.DataFrame:
        self.frame.loc[0, "txid"] = "changed-live"
        self.frame.loc[0, "fee_rate"] = 999
        df.loc[:, "fee_rate"] = 0
        self.seen.append(("miner", tuple(df["txid"].astype(str)), limit, size_col))
        return df.sort_values("txid").head(2).copy()

    def build_ai(self, df: pd.DataFrame, limit: int, size_col: str) -> pd.DataFrame:
        self.seen.append(("ai", tuple(df["txid"].astype(str)), limit, size_col))
        return df.sort_values("txid").head(2).copy()

    def build_optimized(self, miner_block: pd.DataFrame, pool: pd.DataFrame, limit: int, size_col: str) -> pd.DataFrame:
        self.seen.append(("opt", tuple(pool["txid"].astype(str)), limit, size_col))
        return miner_block.copy()


def _service(hub: _Hub) -> ComparisonService:
    return ComparisonService(
        raw_snapshot=hub.raw_snapshot,
        network_stats=hub.network_stats,
        prepare_features=hub.prepare_features,
        run_inference=hub.run_inference,
        build_miner=hub.build_miner,
        build_ai=hub.build_ai,
        build_optimized=hub.build_optimized,
        block_limit=1_000_000,
    )


def test_running_cycle_publishes_completed_stages_before_later_builders():
    source = _frame()
    hub = _Hub(source)
    service = _service(hub)
    seen: list[dict] = []

    def build_ai(df: pd.DataFrame, limit: int, size_col: str) -> pd.DataFrame:
        seen.append(service.status())
        return hub.build_ai(df, limit, size_col)

    service._build_ai = build_ai
    payload = service.run_cycle()
    assert payload is not None
    assert seen, "AI builder did not run"
    active = seen[0]["active_cycle"]
    assert active["cycle_id"]
    states = {row["name"]: row["status"] for row in active["stages"]}
    assert states["capture_snapshot"] == "success"
    assert states["prepare_features"] == "success"
    assert states["run_inference"] == "success"
    assert states["build_miner"] == "success"
    assert states["build_ai"] == "in_progress"
    assert "publish_metrics" not in states
    assert service.status()["active_cycle"] is None
    published = {row["name"]: row["status"] for row in payload["stages"]}
    assert published["build_ai"] == "success"
    assert published["build_optimized"] == "success"


def test_builders_share_one_frozen_snapshot_while_the_live_pool_changes():
    source = _frame()
    original_ids = tuple(source["txid"].astype(str))
    hub = _Hub(source)
    payload = _service(hub).run_cycle()
    assert payload is not None
    assert hub.reads == 1
    miner, ai, opt = hub.seen[2], hub.seen[3], hub.seen[4]
    assert miner[1] == ai[1] == opt[1] == original_ids
    assert miner[2] == ai[2] == opt[2]
    assert miner[3] == ai[3] == opt[3]
    assert "changed-live" not in miner[1]
    assert payload["snapshot_id"]
    assert payload["snapshot"]["frozen"] is True
    assert payload["snapshot"]["transaction_count"] == 3


def test_feature_preparation_does_not_mutate_the_captured_rows():
    source = _frame()
    fees = source["fee"].tolist()
    hub = _Hub(source)
    service = _service(hub)
    payload = service.run_cycle()
    assert payload["candidates"]["miner"]["status"] == "success"
    assert source["fee"].tolist() == fees
    again = service.rerun(payload["snapshot_id"])
    assert again["candidates"]["miner"]["selected_transaction_ids"] == payload["candidates"]["miner"]["selected_transaction_ids"]
    assert again["cycle_id"] != payload["cycle_id"]
    assert again["snapshot_id"] != payload["snapshot_id"]


def test_empty_and_malformed_snapshots_are_failed_cycles():
    empty = _Hub(pd.DataFrame())
    failed = _service(empty).run_cycle()
    assert failed["status"] == "failed"
    assert failed["snapshot"]["status"] == "failed"
    assert failed["candidates"] == {}
    assert "empty" in failed["errors"][0]["message"]

    broken = _Hub(pd.DataFrame([{"txid": "only"}]))
    malformed = _service(broken).run_cycle()
    assert malformed["status"] == "failed"
    assert "fee_rate" in malformed["errors"][0]["message"]
    assert malformed["candidates"] == {}


def test_history_keeps_the_original_snapshot_id():
    hub = _Hub(_frame())
    service = _service(hub)
    first = service.run_cycle()
    hub.frame = _frame(1)
    second = service.run_cycle()
    saved = service.get_cycle(first["cycle_id"])
    assert saved["snapshot_id"] == first["snapshot_id"]
    assert saved["snapshot"]["transaction_count"] == 3
    assert second["snapshot"]["transaction_count"] == 1
    assert saved["candidates"]["miner"]["txids"] != second["candidates"]["miner"]["txids"]


def test_rerun_refuses_a_snapshot_that_was_not_retained():
    service = _service(_Hub(_frame()))
    with pytest.raises(CycleControlError):
        service.rerun("missing-snapshot")


def test_dependency_roles_do_not_treat_absence_as_confirmation():
    frame = pd.DataFrame(
        [
            {
                "txid": "child",
                "fee_rate": 1.0,
                "size": 100,
                "input_refs": [
                    {"kind": "parent", "txid": "inside", "confirmed": False},
                    {"kind": "parent", "txid": "outside", "confirmed": False},
                    {"kind": "parent", "txid": "spent", "confirmed": True},
                    {"kind": "coinbase"},
                ],
            },
            {"txid": "inside", "fee_rate": 2.0, "size": 100, "input_refs": [{"kind": "coinbase"}]},
            {"txid": "no-inputs", "fee_rate": 3.0, "size": 100},
        ]
    )
    meta, per_txid = dependency_report(frame)
    assert meta["status"] == "partial"
    roles = {parent.get("txid"): parent["role"] for parent in per_txid["child"]["parents"] if parent.get("txid")}
    assert roles["inside"] == "in_snapshot"
    assert roles["outside"] == "unresolved"
    assert roles["spent"] == "confirmed"
    assert per_txid["no-inputs"]["status"] == "unavailable"
    bare = schema_report(pd.DataFrame([{"txid": "x", "size": 1}]))
    assert bare["status"] == "malformed"
    none = dependency_report(pd.DataFrame([{"txid": "x", "fee_rate": 1.0, "size": 1}]))[0]
    assert none["status"] == "unavailable"


def test_recent_rows_keep_input_refs_without_inferring_parents():
    row = _row_from_recent_item(
        {
            "txid": "abc",
            "fee": 200,
            "vsize": 100,
            "weight": 400,
            "vin": [{"txid": "parent-1", "vout": 0}, {"is_coinbase": True}],
        },
        enrich=False,
    )
    assert row["input_refs"][0]["txid"] == "parent-1"
    assert row["input_refs"][0]["confirmed"] is False
    assert row["input_refs"][1]["kind"] == "coinbase"
    plain = _row_from_recent_item({"txid": "abc", "fee": 200, "vsize": 100, "weight": 400}, enrich=False)
    assert "input_refs" not in plain
