"""Deterministic tests for one shared comparison cycle. No public mempool calls."""

from __future__ import annotations

import json
import threading
import time

import pandas as pd
import pytest

from block_builder import build_ai_block
from comparison_cycle import (
    ComparisonService,
    jaccard,
    resolve_capacity,
)
from config import MODEL_FEATURES
from live_mempool import (
    RollingMempoolState,
    _row_from_recent_item,
    normalize_live_transactions,
    row_from_blockchain_info_item,
)
from metrics import calculate_total_fee_satoshis
from optimizer import optimize_miner_with_ranker


def _pool(n: int = 4, *, reliable: bool = True, size: float = 500.0, vsize: float = 120.0) -> pd.DataFrame:
    rows = []
    for i in range(n):
        rows.append(
            {
                "txid": f"tx{i}",
                "fee": 100.0 + i,
                "fee_rate": 50.0 - i,
                "size": size + i,
                "weight": int(vsize * 4),
                "found_at": "2026-01-01T00:00:00+00:00",
                "vsize_vb": vsize + i if reliable else None,
                "vsize_reliable": reliable,
                "fee_rate_basis": "sat_per_vb" if reliable else "sat_per_serialized_byte",
            }
        )
    return pd.DataFrame(rows)


class _Recorder:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame
        self.snapshot_calls = 0
        self.events: list[tuple] = []
        self.fail_ai = False
        self.fail_inference = False
        self.fail_miner = False
        self.miner_delay = 0.0

    def raw_snapshot(self) -> pd.DataFrame:
        self.snapshot_calls += 1
        return self.frame.copy()

    def network_stats(self) -> dict:
        return {"count": 80000}

    def prepare_features(self, df: pd.DataFrame, reference_time) -> pd.DataFrame:
        self.events.append(("prepare", tuple(df["txid"].astype(str)), reference_time))
        return df.copy()

    def run_inference(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.fail_inference:
            raise RuntimeError("inference down")
        out = df.copy()
        out["rank_score"] = pd.to_numeric(out["fee_rate"], errors="coerce")
        out["predicted_waittime"] = 20.0
        self.events.append(("infer", tuple(out["txid"].astype(str))))
        return out

    def build_miner(self, df: pd.DataFrame, limit: int, size_col: str) -> pd.DataFrame:
        if self.fail_miner:
            raise RuntimeError("miner failed on purpose")
        if self.miner_delay:
            time.sleep(self.miner_delay)
        self.events.append(("miner", limit, size_col, tuple(df["txid"].astype(str))))
        return df.sort_values("fee_rate", ascending=False).head(2).copy()

    def build_ai(self, df: pd.DataFrame, limit: int, size_col: str) -> pd.DataFrame:
        self.events.append(("ai", limit, size_col, tuple(df["txid"].astype(str))))
        if self.fail_ai:
            raise RuntimeError("AI builder failed on purpose")
        return df.sort_values("rank_score", ascending=False).head(2).copy()

    def build_optimized(self, miner_block: pd.DataFrame, pool: pd.DataFrame, limit: int, size_col: str) -> pd.DataFrame:
        self.events.append(("opt", limit, size_col, tuple(pool["txid"].astype(str))))
        kept = miner_block.iloc[:-1].copy() if len(miner_block) else miner_block.copy()
        used = set(kept["txid"].astype(str))
        extra = pool.loc[~pool["txid"].astype(str).isin(used)].head(1)
        return pd.concat([kept, extra], ignore_index=True)


def _service(recorder: _Recorder, **kwargs) -> ComparisonService:
    return ComparisonService(
        raw_snapshot=recorder.raw_snapshot,
        network_stats=recorder.network_stats,
        prepare_features=recorder.prepare_features,
        run_inference=recorder.run_inference,
        build_miner=recorder.build_miner,
        build_ai=recorder.build_ai,
        build_optimized=recorder.build_optimized,
        interval_seconds=kwargs.get("interval_seconds", 30),
        history_limit=kwargs.get("history_limit", 4),
        block_limit=kwargs.get("block_limit", 1_000_000),
    )


def test_ensure_running_starts_one_scheduler_and_leaves_pause_alone():
    service = _service(_Recorder(_pool(n=2)))
    service.ensure_running()
    worker = service._thread
    assert worker is not None and worker.is_alive()
    again = service.ensure_running()
    assert again["worker_alive"] is True
    assert service._thread is worker
    service.pause()
    paused = service.ensure_running()
    assert paused["control"] in {"paused", "pausing"}
    assert service._thread is worker
    service.stop()
    assert service.worker_alive is False


def test_three_builders_share_snapshot_limit_and_cycle_id():
    recorder = _Recorder(_pool())
    service = _service(recorder)
    payload = service.run_cycle()
    assert payload is not None
    assert payload["status"] == "success"
    miner = [event for event in recorder.events if event[0] == "miner"]
    ai = [event for event in recorder.events if event[0] == "ai"]
    opt = [event for event in recorder.events if event[0] == "opt"]
    assert recorder.snapshot_calls == 1
    assert miner[0][1] == ai[0][1] == opt[0][1] == 1_000_000
    assert miner[0][2] == ai[0][2] == opt[0][2] == "vsize_vb"
    assert miner[0][3] == ai[0][3] == opt[0][3]
    cycle_id = payload["cycle_id"]
    for key in ("miner", "ai", "optimized"):
        assert payload["candidates"][key]["cycle_id"] == cycle_id
        assert payload["candidates"][key]["snapshot_at"] == payload["snapshot_at"]
        assert payload["candidates"][key]["capacity_limit"] == 1_000_000
        assert payload["candidates"][key]["capacity_unit"] == "vB"
    assert payload["policy"]["capacity_shrink"] is False
    assert payload["coverage"]["complete_network_mempool"] is False


def test_capacity_uses_virtual_size_when_every_row_is_reliable():
    work, spec = resolve_capacity(_pool(size=500, vsize=120), 1_000_000)
    assert spec["unit"] == "vB"
    assert spec["column"] == "vsize_vb"
    assert spec["limit"] == 1_000_000
    assert work["fee_rate"].tolist()[0] == pytest.approx(100.0 / 120.0)
    recorder = _Recorder(work)
    payload = _service(recorder).run_cycle()
    miner = payload["candidates"]["miner"]
    # After fee/vsize normalization the two highest rates are tx3 and tx2.
    assert miner["total_size"] == pytest.approx(123.0 + 122.0)
    assert miner["fill_pct"] == pytest.approx(miner["total_size"] / 1_000_000 * 100.0)
    assert miner["total_fee_reliable"] is True
    assert miner["total_fee_satoshis"] == pytest.approx(103.0 + 102.0)


def test_mixed_size_stays_on_legacy_unit():
    mixed = _pool(reliable=True)
    mixed.loc[0, "vsize_reliable"] = False
    mixed.loc[0, "vsize_vb"] = None
    _work, spec = resolve_capacity(mixed, 1_000_000)
    assert spec["unit"] == "legacy_size"
    assert spec["column"] == "size"
    assert "legacy_size" in spec["note"]
    assert "consensus-valid" in spec["note"]


def test_total_fee_is_omitted_when_a_fee_is_missing():
    block = _pool(n=2)
    assert calculate_total_fee_satoshis(block) == pytest.approx(201.0)
    broken = block.copy()
    broken.loc[0, "fee"] = None
    assert calculate_total_fee_satoshis(broken) is None


def test_overlap_additions_and_removals():
    assert jaccard(set(), set()) == 1.0
    assert jaccard({"a"}, set()) == 0.0
    recorder = _Recorder(_pool())
    payload = _service(recorder).run_cycle()
    comparison = payload["comparison"]
    miner_ids = set(payload["candidates"]["miner"]["txids"])
    opt_ids = set(payload["candidates"]["optimized"]["txids"])
    assert comparison["added_by_optimization"] == len(opt_ids - miner_ids)
    assert comparison["removed_by_optimization"] == len(miner_ids - opt_ids)
    assert comparison["miner_optimized_jaccard"] == pytest.approx(jaccard(miner_ids, opt_ids))
    assert comparison["added_by_optimization"] == 1
    assert comparison["removed_by_optimization"] == 1


def test_cycles_do_not_overlap():
    recorder = _Recorder(_pool())
    recorder.miner_delay = 0.3
    service = _service(recorder)
    results: list = []

    def _run() -> None:
        results.append(service.run_cycle())

    first = threading.Thread(target=_run)
    first.start()
    time.sleep(0.05)
    second = service.run_cycle()
    first.join()
    assert second is None
    assert sum(event[0] == "miner" for event in recorder.events) == 1
    assert results[0] is not None


def test_pause_resume_and_stop_join_the_worker():
    recorder = _Recorder(_pool(n=2))
    service = _service(recorder, interval_seconds=30)
    service.start()
    deadline = time.time() + 2
    while recorder.snapshot_calls < 1 and time.time() < deadline:
        time.sleep(0.02)
    service.pause()
    time.sleep(0.3)
    paused_calls = recorder.snapshot_calls
    time.sleep(0.3)
    assert recorder.snapshot_calls == paused_calls
    assert service.status()["control"] == "paused"
    service.resume()
    deadline = time.time() + 2
    while recorder.snapshot_calls < paused_calls + 1 and time.time() < deadline:
        time.sleep(0.02)
    assert recorder.snapshot_calls >= paused_calls + 1
    status = service.stop()
    assert status["control"] == "stopped"
    assert status["worker_alive"] is False
    assert service._thread is None or not service._thread.is_alive()


def test_failed_builder_is_not_success_and_last_success_is_kept():
    recorder = _Recorder(_pool())
    service = _service(recorder)
    recorder.fail_ai = True
    failed = service.run_cycle()
    assert failed["status"] == "partial"
    assert failed["candidates"]["miner"]["status"] == "success"
    assert failed["candidates"]["ai"]["status"] == "failed"
    assert failed["candidates"]["ai"]["error"]
    assert failed["candidates"]["ai"]["tx_count"] is None
    assert service.latest_view()["last_success_cycle_id"] is None

    recorder.fail_ai = False
    recorder.frame = _pool()
    good = service.run_cycle()
    assert good["status"] == "success"
    good_id = good["cycle_id"]

    recorder.fail_ai = True
    recorder.frame = _pool(n=3)
    later = service.run_cycle()
    assert later["status"] == "partial"
    view = service.latest_view()
    assert view["last_success_cycle_id"] == good_id
    assert view["showing"]["cycle_id"] == later["cycle_id"]

    recorder.fail_ai = False
    recorder.fail_inference = True
    recorder.fail_miner = True
    crashed = service.run_cycle()
    assert crashed["status"] == "failed"
    assert crashed["candidates"]["ai"]["status"] == "failed"
    assert "Inference failed" in crashed["candidates"]["ai"]["error"]
    assert crashed["candidates"]["miner"]["status"] == "failed"
    view = service.latest_view()
    assert view["showing_is_stale"] is True
    assert view["showing"]["cycle_id"] == good_id
    assert view["showing"]["status"] == "success"
    json.dumps(view)


def test_history_cycles_stay_isolated_and_payloads_are_serializable():
    recorder = _Recorder(_pool(n=3))
    service = _service(recorder, history_limit=2)
    first = service.run_cycle()
    recorder.frame = _pool(n=2)
    recorder.frame["txid"] = ["aa", "bb"]
    second = service.run_cycle()
    saved = service.get_cycle(first["cycle_id"])
    assert saved is not None
    assert saved["cycle_id"] == first["cycle_id"]
    saved_ids = set(saved["candidates"]["miner"]["txids"])
    second_ids = set(service.get_cycle(second["cycle_id"])["candidates"]["miner"]["txids"])
    assert saved_ids
    assert saved_ids.isdisjoint({"aa", "bb"})
    assert second_ids
    assert second_ids.issubset({"aa", "bb"})
    assert saved_ids != second_ids
    json.dumps(service.history())
    json.dumps(saved)
    json.dumps(service.latest_view())


def test_reuse_existing_scores_does_not_call_the_ranker():
    class Boom:
        def predict(self, _frame):
            raise AssertionError("ranker.predict was called")

    frame = _pool(n=60, reliable=False)
    for feature in MODEL_FEATURES:
        if feature not in frame.columns:
            frame[feature] = 0.1
    frame["rank_score"] = 0.2
    frame["predicted_waittime"] = 5.0
    frame["fee_per_weight"] = 0.01
    built = build_ai_block(
        frame,
        Boom(),
        MODEL_FEATURES,
        block_size_limit=1_000_000,
        reuse_existing_scores=True,
    )
    assert not built.empty
    miner = built.head(10).copy()
    pool = frame.copy()
    optimized = optimize_miner_with_ranker(
        miner,
        pool,
        Boom(),
        MODEL_FEATURES,
        block_size_limit=1_000_000,
        removal_rate=0.1,
        reuse_existing_scores=True,
    )
    assert not optimized.empty


def test_recent_rows_mark_virtual_size_and_unreliable_rows_do_not_overwrite_it():
    recent = _row_from_recent_item({"txid": "abc", "fee": 200, "vsize": 100, "size": 180, "weight": 400}, enrich=False)
    assert recent is not None
    assert recent["vsize_reliable"] is True
    assert recent["vsize_vb"] == 100
    assert recent["fee_rate_basis"] == "sat_per_vb"
    assert recent["size"] == 100

    info = row_from_blockchain_info_item({"hash": "abc", "fee": 200, "size": 180})
    assert info is not None
    assert info["vsize_reliable"] is False
    assert info["fee_rate_basis"] == "sat_per_serialized_byte"

    weighted = row_from_blockchain_info_item({"hash": "def", "fee": 400, "size": 180, "weight": 400})
    assert weighted is not None
    assert weighted["vsize_reliable"] is True
    assert weighted["vsize_vb"] == 100
    assert weighted["fee_rate"] == pytest.approx(400 / 180)
    assert weighted["fee_rate_basis"] == "sat_per_serialized_byte"

    state = RollingMempoolState()
    state.upsert_batch(normalize_live_transactions([recent | {"found_at": "2026-01-01T00:00:00+00:00"}]))
    state.upsert_batch(normalize_live_transactions([info | {"found_at": "2026-01-01T00:00:01+00:00"}]))
    kept = state.snapshot().iloc[0]
    assert bool(kept["vsize_reliable"]) is True
    assert float(kept["vsize_vb"]) == 100


def test_published_stages_stay_terminal_and_durations_reconcile():
    recorder = _Recorder(_pool())
    service = _service(recorder)
    payload = service.run_cycle()
    assert payload is not None
    assert service.status()["cycle_active"] is False
    assert service.status()["current_stage"] is None
    assert {row["status"] for row in payload["stages"]} <= {"success", "failed", "skipped"}
    assert payload["stage_duration_sum_seconds"] == pytest.approx(
        sum(row["duration_seconds"] or 0 for row in payload["stages"])
    )
    assert payload["unassigned_seconds"] == pytest.approx(
        payload["duration_seconds"] - payload["stage_duration_sum_seconds"]
    )
    assert payload["duration_seconds"] + 1e-6 >= payload["stage_duration_sum_seconds"]
    miner_stage = next(row for row in payload["stages"] if row["name"] == "build_miner")
    assert payload["candidates"]["miner"]["duration_scope"] == "builder_call"
    assert payload["candidates"]["miner"]["duration_seconds"] <= miner_stage["duration_seconds"] + 1e-9
    for key in ("miner", "ai", "optimized"):
        assert payload["candidates"][key]["cycle_id"] == payload["cycle_id"]
    assert payload["coverage"]["local_pool_exceeds_network_count"] is False

    stored = json.loads(json.dumps(payload))
    recorder.miner_delay = 0.3
    service.start()
    deadline = time.time() + 2
    while not service.status()["cycle_active"] and time.time() < deadline:
        time.sleep(0.02)
    again = service.get_cycle(payload["cycle_id"])
    assert again is not None
    assert again["stages"] == stored["stages"]
    assert again["status"] == "success"
    service.stop()


def test_overrun_does_not_queue_extra_cycles():
    recorder = _Recorder(_pool(n=2))
    recorder.miner_delay = 0.25
    service = _service(recorder, interval_seconds=0.05)
    service.start()
    time.sleep(0.7)
    service.stop()
    assert 1 <= recorder.snapshot_calls <= 4


def test_outcome_log_stays_off_unless_configured(tmp_path, monkeypatch):
    monkeypatch.delenv("BLOCKCHAIN_AI_OUTCOME_LOG", raising=False)
    recorder = _Recorder(_pool(n=2))
    payload = _service(recorder).run_cycle()
    assert payload is not None
    assert "outcome_observations_written" not in payload["coverage"]

    destination = tmp_path / "outcomes.jsonl"
    monkeypatch.setenv("BLOCKCHAIN_AI_OUTCOME_LOG", str(destination))
    payload = _service(recorder).run_cycle()
    assert payload["coverage"]["outcome_observations_written"] == 2
    assert payload["coverage"]["outcome_label_status"] == "unknown"
    lines = destination.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert all(json.loads(line)["label_status"] == "unknown" for line in lines)
