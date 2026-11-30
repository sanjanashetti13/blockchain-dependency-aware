import assert from "node:assert/strict";
import test from "node:test";

import {
  acceptConstructionUpdate,
  chooseBuilder,
  describeStages,
  noteLiveStatus,
  optimizedRelation,
  shouldApplyFetchedStatus,
  transactionsForBuilder,
} from "./cycleView.ts";

test("builder selection does not request a new cycle and uses that builder's rows", () => {
  const choice = chooseBuilder("ai");
  assert.equal(choice.builder, "ai");
  assert.equal(choice.requestsCycle, false);
  const rows = [
    { txid: "a", in_miner: true, in_ai: false, in_optimized: false },
    { txid: "b", in_miner: false, in_ai: true, in_optimized: true },
    { txid: "c", in_miner: true, in_ai: false, in_optimized: false },
  ];
  assert.deepEqual(transactionsForBuilder(rows, "miner").map((row) => row.txid), ["a", "c"]);
  assert.deepEqual(transactionsForBuilder(rows, "ai").map((row) => row.txid), ["b"]);
  assert.equal(optimizedRelation({ in_miner: false, in_ai: true, in_optimized: true }), "Added after Miner · Also in AI");
  assert.equal(transactionsForBuilder([], "optimized").length, 0);
});

test("completed stage records stay completed when a later stage is in progress", () => {
  const described = describeStages([
    { name: "capture_snapshot", status: "success", started_at: null, finished_at: null, duration_seconds: 1.2, error: null },
    { name: "prepare_features", status: "success", started_at: null, finished_at: null, duration_seconds: 2, error: null },
    { name: "build_optimized", status: "in_progress", started_at: null, finished_at: null, duration_seconds: null, error: null },
  ]);
  const byId = new Map(described.map((stage) => [stage.id, stage.state]));
  assert.equal(byId.get("capture_snapshot"), "completed");
  assert.equal(byId.get("prepare_features"), "completed");
  assert.equal(byId.get("run_inference"), "pending");
  assert.equal(byId.get("build_optimized"), "in_progress");
  assert.equal(byId.get("publish_metrics"), "pending");
});

test("an older stage update for the same running cycle is ignored", () => {
  const current = {
    latest_finished_at: "2026-10-10T12:00:02+00:00",
    cycle_active: true,
    current_stage: "build_optimized",
    active_cycle: { cycle_id: "abc", started_at: "", elapsed_seconds: 4, current_stage: "build_optimized", stages: [] },
  };
  const stale = {
    ...current,
    current_stage: "prepare_features",
    active_cycle: { ...current.active_cycle, current_stage: "prepare_features" },
  };
  assert.equal(acceptConstructionUpdate(current, stale), false);
  assert.equal(acceptConstructionUpdate(current, current), true);
});

test("an older websocket status does not replace a newer finished cycle", () => {
  const current = { latest_finished_at: "2026-10-10T12:00:02+00:00" };
  const stale = { latest_finished_at: "2026-10-10T12:00:01+00:00" };
  const same = { latest_finished_at: "2026-10-10T12:00:02+00:00" };
  assert.equal(acceptConstructionUpdate(current, stale), false);
  assert.equal(acceptConstructionUpdate(current, same), true);
});

test("a slow status fetch does not overwrite a newer live update", () => {
  const revision = { version: 0 };
  const versionAtStart = revision.version;
  noteLiveStatus(revision);
  const current = { latest_finished_at: "2026-10-10T12:00:02+00:00" };
  const olderFetch = { latest_finished_at: "2026-10-10T12:00:01+00:00" };
  const newerFetch = { latest_finished_at: "2026-10-10T12:00:03+00:00" };
  assert.equal(shouldApplyFetchedStatus(current, olderFetch, revision.version, versionAtStart), false);
  assert.equal(shouldApplyFetchedStatus(current, newerFetch, revision.version, versionAtStart), true);
});
