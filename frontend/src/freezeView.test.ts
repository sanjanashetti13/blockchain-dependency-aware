import assert from "node:assert/strict";
import test from "node:test";

import { blockStatus, buildAction, buildersToRun, cachePresentation, comparisonTable, datasetChoiceCopy, datasetIdentityLine, datasetLoadBody, datasetRunLabel, datasetStatusLine, dependencyControls, eligibilityWarning, exactSolverBlocked, freezeAction, graphMatchesView, invalidCandidateFields, invalidSelectionNote, isFullDatasetSnapshot, minerOverlap, resultBelongs, resultMatchesDataset, simulationStatus, timingBreakdown, toolbarMode, visibleTransactions, type CompareBlock } from "./freezeView.ts";

test("the two dataset choices stay distinct and the second is the public dump", () => {
  const historical = datasetChoiceCopy("historical");
  const benchmark = datasetChoiceCopy("sipa");
  assert.equal(historical.displayName, "Historical Bitcoin Transaction Log (2021)");
  assert.equal(benchmark.displayName, "Sipa mempool cluster dump (2026-02-15)");
  assert.equal(benchmark.sourceType, "public mempool cluster dump");
  assert.match(benchmark.limitation, /conflict list/i);
  assert.match(benchmark.limitation, /transaction ids/i);
  assert.match(benchmark.limitation, /consensus validity/i);
  assert.equal(historical.displayName === benchmark.displayName, false);
});

test("a result from one dataset is not shown for the other", () => {
  const historical = { snapshot_id: "hist", dataset: { dataset_id: "historical-bitcoin-log-2021", fingerprint: "aaa" } };
  const benchmark = { snapshot_id: "bench", dataset: { dataset_id: "sipa-mempool-20260215-first-snapshot", fingerprint: "bbb" } };
  const historicalBlock = { snapshot_id: "hist", dataset_id: "historical-bitcoin-log-2021", dataset_fingerprint: "aaa" };
  assert.equal(resultMatchesDataset(historicalBlock, historical), true);
  assert.equal(resultMatchesDataset(historicalBlock, benchmark), false);
  assert.equal(resultMatchesDataset({ ...historicalBlock, dataset_fingerprint: "stale" }, historical), false);
  assert.equal(graphMatchesView({ view: "sipa", snapshotId: "bench", snapshotSource: "sipa_mempool_dump", graphId: "bench", graphSource: "sipa_mempool_dump" }), true);
  assert.equal(graphMatchesView({ view: "sipa", snapshotId: "bench", snapshotSource: "historical_dataset", graphId: "bench", graphSource: "historical_dataset" }), false);
});

test("dataset mode is labeled separately from live and simulation", () => {
  const dataset = simulationStatus("historical_dataset");
  assert.equal(dataset.mode, "dataset");
  assert.equal(dataset.banner, "Historical Dataset Pool — Not Live Mempool Data and Not Necessarily One Historical Snapshot");
  assert.equal(simulationStatus("historical_dataset", "explicit_entry_time_subset").banner, "Historical Dataset Subset — Not the Full Imported Pool");
  assert.equal(simulationStatus("synthetic").mode, "simulation");
  assert.equal(simulationStatus("live_mempool").mode, "live");
});

test("the default dataset request has no row limit", () => {
  assert.deepEqual(datasetLoadBody(true), { entire: true });
  assert.deepEqual(datasetLoadBody(false, 500), { entire: false, limit: 500 });
});

test("build stays disabled until the loaded count matches the imported count", () => {
  assert.equal(isFullDatasetSnapshot({
    data_source: "historical_dataset",
    dataset: { scope: "full_historical_dataset_pool", imported_transactions: 244343, loaded_transactions: 500, load_limit: 500 },
  }), false);
  assert.equal(isFullDatasetSnapshot({
    data_source: "historical_dataset",
    dataset: { scope: "full_historical_dataset_pool", imported_transactions: 244343, loaded_transactions: 244343, load_limit: null },
  }), true);
  assert.equal(datasetStatusLine({ loading: true, building: false, failed: false, verified: false, loadedCount: null, constructionDone: false }), "Loading historical Bitcoin transaction dataset…");
  assert.equal(datasetStatusLine({ loading: false, building: false, failed: false, verified: true, loadedCount: 244343, constructionDone: false }), "Dataset loaded: 244,343 records");
  assert.equal(datasetStatusLine({ loading: false, building: true, failed: false, verified: true, loadedCount: 244343, constructionDone: false }), "Building candidate blocks from the loaded dataset…");
  assert.equal(isFullDatasetSnapshot({
    data_source: "historical_dataset",
    dataset: { scope: "full_historical_dataset_pool", imported_transactions: 10, database_row_count: 10, loaded_transactions: 10, load_limit: null, full_dataset: false },
  }), false);
  assert.match(datasetIdentityLine({ imported: 3, loaded: 3, snapshotId: "abc", capacity: 1000000, unit: "vB" }), /Imported rows 3/);
  assert.match(datasetIdentityLine({ imported: 3, loaded: 3, snapshotId: "abc", capacity: 1000000, unit: "vB" }), /Loaded rows 3/);
  assert.equal(datasetRunLabel(false), "Partial dataset run");
  assert.equal(datasetRunLabel(true), "Full historical log — many entry times, not one simultaneous mempool");
});

test("simulation mode is labeled and does not describe a live snapshot as synthetic", () => {
  const synthetic = simulationStatus("synthetic");
  assert.equal(synthetic.mode, "simulation");
  assert.equal(synthetic.banner, "Synthetic Data — Not Live Bitcoin Mempool Data");
  const live = simulationStatus("live_mempool");
  assert.equal(live.mode, "live");
  assert.equal(live.banner, null);
  assert.equal(simulationStatus(null).banner, null);
});

test("the live table is replaced only while a snapshot is frozen", () => {
  const live = ["new"];
  const frozen = ["saved"];
  assert.deepEqual(visibleTransactions("live", live, frozen), ["new"]);
  assert.deepEqual(visibleTransactions("frozen", live, frozen), ["saved"]);
});

test("an already built block is shown without another build request", () => {
  assert.equal(buildAction(false), "run");
  assert.equal(buildAction(true), "show");
});

function built(snapshotId: string, txids: string[], fees = true): CompareBlock {
  return {
    status: "success",
    snapshot_id: snapshotId,
    tx_count: txids.length,
    total_size: 500,
    capacity_limit: 1000000,
    capacity_unit: "vB",
    fill_pct: 0.05,
    duration_seconds: 0.125,
    total_fee_satoshis: fees ? 400 : null,
    total_fee_reliable: fees,
    txids,
  };
}

test("the comparison table fills builders as they finish and does not invent the others", () => {
  const snapshotId = "snap-a";
  const waiting = comparisonTable({ snapshotId, running: "ai", miner: built(snapshotId, ["a", "b", "c", "d"]) });
  const status = waiting.find((row) => row.metric === "Status");
  assert.equal(status?.miner, "Success");
  assert.equal(status?.ai, "Building");
  assert.equal(status?.optimize, "Not built yet");
  assert.equal(waiting.find((row) => row.metric === "Transactions selected")?.optimize, "—");
  assert.equal(waiting.find((row) => row.metric === "Transaction overlap with Miner")?.ai, "—");

  const done = comparisonTable({
    snapshotId,
    running: null,
    miner: built(snapshotId, ["a", "b", "c", "d"]),
    ai: built(snapshotId, ["a", "b"], false),
    optimize: built(snapshotId, ["a", "c", "d"]),
  });
  assert.equal(done.find((row) => row.metric === "Status")?.optimize, "Success");
  assert.equal(done.find((row) => row.metric === "Transaction overlap with Miner")?.miner, "Baseline");
  assert.equal(done.find((row) => row.metric === "Transaction overlap with Miner")?.ai, "2 / 4 (50.0%)");
  assert.equal(done.find((row) => row.metric === "Transaction overlap with Miner")?.optimize, "3 / 4 (75.0%)");
  assert.equal(done.find((row) => row.metric === "Total fees")?.ai, "Omitted");
  assert.equal(minerOverlap(["a", "b", "c", "d"], ["a", "b"]), "2 / 4 (50.0%)");
});

test("results from a different snapshot are not compared", () => {
  const rows = comparisonTable({
    snapshotId: "snap-a",
    running: null,
    miner: built("snap-a", ["a", "b", "c", "d"]),
    ai: built("snap-b", ["a", "b"]),
  });
  assert.equal(rows.find((row) => row.metric === "Status")?.ai, "Different snapshot");
  assert.equal(rows.find((row) => row.metric === "Transactions selected")?.ai, "—");
  assert.equal(rows.find((row) => row.metric === "Transaction overlap with Miner")?.ai, "—");
});

test("a small eligible subset warns that the comparison is not the whole mempool", () => {
  assert.match(eligibilityWarning({ snapshot_transactions: 53132, eligible_transactions: 1159 }) || "", /eligible subset/);
  assert.equal(eligibilityWarning({ snapshot_transactions: 100, eligible_transactions: 80 }), null);
});

test("an unsupported pathwidth result does not display a fee or a selection", () => {
  const rows = comparisonTable({
    snapshotId: "snap-a",
    running: null,
    miner: built("snap-a", ["a"]),
    pathwidth_exact: {
      status: "unsupported",
      exactness: "unsupported",
      snapshot_id: "snap-a",
      tx_count: null,
      txids: [],
      total_fee_satoshis: null,
      total_fee_reliable: false,
      error: "Width was not estimated.",
    },
  });
  assert.equal(rows.find((row) => row.metric === "Status")?.pathwidth_exact, "Unsupported");
  assert.equal(rows.find((row) => row.metric === "Total fees")?.pathwidth_exact, "—");
  assert.equal(rows.find((row) => row.metric === "Transactions selected")?.pathwidth_exact, "—");
  assert.equal(blockStatus({ status: "failed", exactness: "invalid", snapshot_id: "snap-a" }, false, "snap-a"), "Invalid");
});

test("a failed builder stays failed and does not supply overlap", () => {
  const rows = comparisonTable({
    snapshotId: "snap-a",
    running: null,
    miner: built("snap-a", ["a", "b"]),
    optimize: { status: "failed", snapshot_id: "snap-a", tx_count: null, txids: [] },
  });
  assert.equal(rows.find((row) => row.metric === "Status")?.optimize, "Failed");
  assert.equal(rows.find((row) => row.metric === "Transaction overlap with Miner")?.optimize, "—");
});

test("dependency builders enable only when coverage says a reliable subset exists", () => {
  assert.equal(dependencyControls({ graphLoaded: false, graphError: null, reliable: null, limitation: null, running: false }).enabled, false);
  assert.match(dependencyControls({ graphLoaded: false, graphError: null, reliable: null, limitation: null, running: false }).reason || "", /loading/);
  const blocked = dependencyControls({
    graphLoaded: true,
    graphError: null,
    reliable: false,
    limitation: "No transaction has complete dependency information.",
    running: false,
  });
  assert.equal(blocked.enabled, false);
  assert.match(blocked.reason || "", /complete dependency/);
  const ready = dependencyControls({
    graphLoaded: true,
    graphError: null,
    reliable: true,
    limitation: "4 partial transactions stay excluded.",
    running: false,
  });
  assert.equal(ready.enabled, true);
  assert.equal(ready.reason, null);
  const failed = dependencyControls({
    graphLoaded: false,
    graphError: "Graph request failed.",
    reliable: null,
    limitation: null,
    running: false,
  });
  assert.equal(failed.enabled, false);
  assert.equal(failed.reason, "Graph request failed.");
  assert.equal(dependencyControls({ graphLoaded: true, graphError: null, reliable: true, limitation: null, running: true }).enabled, false);
  const indexFailed = dependencyControls({
    graphLoaded: false,
    graphError: null,
    reliable: null,
    limitation: null,
    running: false,
    indexStatus: "failed",
    indexReason: "Provider mempool index request failed: HTTP 429",
  });
  assert.equal(indexFailed.enabled, false);
  assert.match(indexFailed.reason || "", /429/);
  const indexedButIncomplete = dependencyControls({
    graphLoaded: true,
    graphError: null,
    reliable: false,
    limitation: "External parents stay unresolved.",
    running: false,
    indexStatus: "available",
    indexReason: null,
  });
  assert.equal(indexedButIncomplete.enabled, false);
  assert.match(indexedButIncomplete.reason || "", /unresolved/);
});

test("builder status distinguishes prototype validity from insufficient data", () => {
  assert.equal(blockStatus(undefined, true, "snap"), "Building");
  assert.equal(blockStatus(undefined, false, "snap"), "Not built yet");
  assert.equal(blockStatus({ status: "failed", error: "No transaction has complete dependency information." }, false, "snap"), "Insufficient data");
  assert.equal(blockStatus({ status: "failed", error: "ranker missing" }, false, "snap"), "Failed");
  assert.equal(blockStatus({ status: "success", tx_count: 2, validation: { status: "fail" } }, false, "snap"), "Candidate invalid");
  assert.equal(blockStatus({ status: "success", tx_count: 2, validation: { status: "pass" } }, false, "snap"), "Successful prototype candidate");
  const rows = comparisonTable({
    snapshotId: "snap",
    running: null,
    miner: { status: "success", snapshot_id: "snap", tx_count: 1, txids: ["a"], total_fee_reliable: true, total_fee_satoshis: 10 },
    dependency_ml: { status: "success", snapshot_id: "snap", tx_count: 1, txids: ["a"], total_fee_reliable: true, total_fee_satoshis: 8, validation: { status: "pass" } },
  });
  assert.equal(rows.find((row) => row.metric === "Status")?.dependency_ml, "Successful prototype candidate");
  assert.equal(rows.find((row) => row.metric === "Total fees")?.dependency_ml, "8 satoshis");
  assert.equal(rows.find((row) => row.metric === "Attempted raw fees")?.dependency_ml, "—");
  assert.equal(rows.find((row) => row.metric === "Attempted raw fees")?.miner, "—");
  const invalidMiner = comparisonTable({
    snapshotId: "snap",
    running: null,
    miner: {
      status: "invalid_selection",
      snapshot_id: "snap",
      tx_count: 2,
      txids: ["a", "b"],
      total_fee_reliable: true,
      total_fee_satoshis: 999,
      validation: { status: "fail" },
    },
  });
  assert.equal(invalidMiner.find((row) => row.metric === "Status")?.miner, "Invalid selection");
  assert.equal(invalidMiner.find((row) => row.metric === "Total fees")?.miner, "N/A — candidate invalid");
  assert.equal(invalidMiner.find((row) => row.metric === "Transactions selected")?.miner, "2 (attempted)");
  assert.equal(invalidMiner.find((row) => row.metric === "Attempted raw fees")?.miner, "999 satoshis (unvalidated)");
  const card = invalidCandidateFields({
    status: "invalid_selection",
    tx_count: 3501,
    total_size: 999961,
    capacity_unit: "vB",
    fill_pct: 99.9961,
    total_fee_satoshis: 410563898,
    raw_fee_satoshis: 410563898,
    valid_fee_satoshis: null,
    fee_is_valid_revenue: false,
    duration_seconds: 1.25,
    runtime: { selection_seconds: 0.4 },
  });
  assert.equal(card.find((field) => field.label === "Attempted transactions")?.value, "3501");
  assert.equal(card.find((field) => field.label === "Attempted size")?.value, "999961 vB (unvalidated)");
  assert.equal(card.find((field) => field.label === "Attempted utilization")?.value, "99.9961% (unvalidated)");
  assert.equal(card.find((field) => field.label === "Attempted raw fee")?.value, "410563898 satoshis (unvalidated)");
  assert.equal(card.find((field) => field.label === "Valid candidate fee")?.value, "N/A — candidate invalid");
  assert.equal(card.find((field) => field.label === "Selection runtime")?.value, "0.400 s");
  assert.equal(card.find((field) => field.label === "Total construction runtime")?.value, "1.250 s");
  assert.equal(card.some((field) => field.label === "Valid candidate fee" && field.value.includes("410563898")), false);
  assert.equal(
    invalidSelectionNote({ order_violations: [{}, {}], conflicts: [{}] }),
    "Prototype check failed (2 dependency-order violations, 1 conflict). The builder's raw fee is not valid revenue.",
  );
  assert.equal(timingBreakdown({ selection_seconds: 1.5, graph_seconds: 0.25, graph_reused: true, total_seconds: 2 }), "Selection 1.500 s · Graph 0.250 s (reused) · Selector total 2.000 s");
  const hiddenRaw = comparisonTable({
    snapshotId: "snap",
    running: null,
    dependency_ml: {
      status: "success",
      snapshot_id: "snap",
      tx_count: 1,
      total_fee_reliable: true,
      total_fee_satoshis: 50,
      valid_fee_satoshis: null,
      fee_is_valid_revenue: false,
      validation: { status: "pass" },
    },
  });
  assert.equal(hiddenRaw.find((row) => row.metric === "Total fees")?.dependency_ml, "—");
});

test("the toolbar switches live, dataset, and simulation without mixing them", () => {
  assert.equal(toolbarMode({ datasetOpen: false, simulationOpen: false }), "live");
  assert.equal(toolbarMode({ datasetOpen: true, simulationOpen: false }), "dataset");
  assert.equal(toolbarMode({ datasetOpen: false, simulationOpen: true }), "simulation");
  assert.equal(freezeAction("live", false), "freeze_live");
  assert.equal(freezeAction("dataset", false), "load_dataset");
  assert.equal(freezeAction("dataset", true), "reuse_dataset");
  assert.equal(freezeAction("simulation", false), "generate_simulation");
  assert.deepEqual(datasetLoadBody(true), { entire: true });
});

test("build all runs each applicable builder once and ignores a second click", () => {
  const first = buildersToRun({
    hasSnapshot: true,
    dependencyReady: true,
    builtForSnapshot: {},
    inFlight: false,
  });
  assert.deepEqual(first.kinds, ["miner", "dependency_ml", "dependency_fee"]);
  assert.equal(first.kinds.includes("pathwidth_exact" as never), false);
  const again = buildersToRun({
    hasSnapshot: true,
    dependencyReady: true,
    builtForSnapshot: { dependency_ml: true, dependency_fee: true, miner: true },
    inFlight: false,
  });
  assert.deepEqual(again.kinds, []);
  assert.equal(buildersToRun({ hasSnapshot: true, dependencyReady: true, builtForSnapshot: {}, inFlight: true }).status, "busy");
  assert.equal(buildersToRun({ hasSnapshot: false, dependencyReady: true, builtForSnapshot: {}, inFlight: false }).status, "need_snapshot");
});

test("results and the dependency graph stay on the active snapshot", () => {
  assert.equal(resultBelongs({ snapshot_id: "old" }, "current"), false);
  assert.equal(resultBelongs({ snapshot_id: "current" }, "current"), true);
  const stale = comparisonTable({
    snapshotId: "current",
    running: null,
    dependency_ml: { status: "success", snapshot_id: "old", tx_count: 9, total_fee_reliable: true, total_fee_satoshis: 99, validation: { status: "pass" } },
  });
  assert.equal(stale.find((row) => row.metric === "Total fees")?.dependency_ml, "—");
  assert.equal(graphMatchesView({ view: "dataset", snapshotId: "d1", snapshotSource: "historical_dataset", graphId: "d1", graphSource: "historical_dataset" }), true);
  assert.equal(graphMatchesView({ view: "live", snapshotId: "d1", snapshotSource: "historical_dataset", graphId: "d1", graphSource: "historical_dataset" }), false);
  assert.equal(graphMatchesView({ view: "simulation", snapshotId: "s1", snapshotSource: "synthetic", graphId: "s1", graphSource: "synthetic" }), true);
  assert.equal(graphMatchesView({ view: "dataset", snapshotId: "d1", snapshotSource: "historical_dataset", graphId: "other", graphSource: "historical_dataset" }), false);
});

test("cached, running, successful, stale, and failed cache states stay distinct", () => {
  assert.equal(cachePresentation({ state: "current", savedAt: "2026-10-13T19:25:25Z" }).headline, "Cached historical result");
  assert.match(cachePresentation({ state: "current", savedAt: "2026-10-13T19:25:25Z" }).detail, /2026-10-13/);
  assert.equal(cachePresentation({ state: "running", runningBuilder: "dependency_ml" }).headline, "Recomputing");
  assert.match(cachePresentation({ state: "running", runningBuilder: "dependency_ml" }).detail, /dependency_ml/);
  assert.equal(cachePresentation({ state: "missing" }).headline, "No saved run");
  assert.equal(cachePresentation({ state: "stale", staleReasons: ["block capacity changed"] }).headline, "Saved results are stale");
  assert.match(cachePresentation({ state: "stale", staleReasons: ["block capacity changed"] }).detail, /block capacity changed/);
  assert.equal(cachePresentation({ state: "failed", failedError: "dependency builder failed" }).headline, "Recomputation failed");
  assert.match(cachePresentation({ state: "failed", failedError: "dependency builder failed" }).detail, /dependency builder failed/);
});

test("the exact solver stays out of the full historical pool and warnings stay available", () => {
  assert.equal(exactSolverBlocked("historical_dataset", "full_historical_dataset_pool"), "The exact solver is not run on the full historical pool.");
  assert.equal(exactSolverBlocked("synthetic", null), null);
  assert.match(eligibilityWarning({ snapshot_transactions: 100, eligible_transactions: 10 }) || "", /eligible/);
});
