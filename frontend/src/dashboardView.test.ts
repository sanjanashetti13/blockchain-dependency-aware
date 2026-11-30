import assert from "node:assert/strict";
import test from "node:test";
import {
  DASHBOARD_PAGES,
  minerAiCharts,
  modelFeatureNote,
  paperComparison,
  overviewCards,
  selectionTrace,
  violationLine,
  benchmarkTable,
} from "./dashboardView.ts";

test("research results and the base-paper comparison stay in navigation", () => {
  const ids = DASHBOARD_PAGES.map((item) => item.id);
  assert.deepEqual(ids, ["overview", "scalability", "findings", "comparison", "ai", "explorer"]);
  assert.equal(DASHBOARD_PAGES.find((item) => item.id === "findings")?.label, "Research results");
  assert.equal(DASHBOARD_PAGES.find((item) => item.id === "comparison")?.label, "Comparison");
});

test("an invalid miner fee is not reported as valid revenue", () => {
  const rows = benchmarkTable({
    snapshotId: "snap",
    running: null,
    miner: {
      status: "invalid_selection",
      snapshot_id: "snap",
      tx_count: 3,
      total_size: 400,
      capacity_unit: "vB",
      fill_pct: 40,
      total_fee_satoshis: 999,
      raw_fee_satoshis: 999,
      valid_fee_satoshis: null,
      fee_is_valid_revenue: false,
      validation: { status: "fail", order_violations: [{}, {}], conflicts: [{}] },
    },
    dependency_fee: {
      status: "success",
      snapshot_id: "snap",
      tx_count: 2,
      total_fee_reliable: true,
      total_fee_satoshis: 500,
      valid_fee_satoshis: 500,
      fee_is_valid_revenue: true,
      validation: { status: "pass" },
    },
    dependency_ml: {
      status: "success",
      snapshot_id: "snap",
      tx_count: 4,
      total_fee_reliable: true,
      total_fee_satoshis: 200,
      valid_fee_satoshis: 200,
      fee_is_valid_revenue: true,
      validation: { status: "pass" },
    },
    pathwidth_exact: { status: "unsupported", snapshot_id: "snap", error: "Pool is too large." },
  });
  assert.equal(rows.find((row) => row.metric === "Total fees")?.miner, "N/A — candidate invalid");
  assert.equal(rows.find((row) => row.metric === "Total fees")?.dependency_fee, "500 satoshis");
  assert.equal(rows.find((row) => row.metric === "Attempted raw fees")?.miner, "999 satoshis (unvalidated)");
  assert.equal(violationLine({ status: "fail", order_violations: [{}, {}], conflicts: [{}] }), "Prototype check failed (2 dependency-order violations, 1 conflict). The builder's raw fee is not valid revenue.");
});

test("overview cards keep an invalid fee out of valid revenue", () => {
  const cards = overviewCards({
    snapshotId: "snap",
    ancestor: {
      status: "success",
      snapshot_id: "snap",
      tx_count: 2,
      fill_pct: 99,
      total_fee_reliable: true,
      total_fee_satoshis: 500,
      valid_fee_satoshis: 500,
      fee_is_valid_revenue: true,
      runtime: { selection_seconds: 1.5 },
      validation: { status: "pass" },
    },
    ai: {
      status: "invalid_selection",
      snapshot_id: "snap",
      tx_count: 9,
      fill_pct: 80,
      total_fee_satoshis: 9000,
      raw_fee_satoshis: 9000,
      fee_is_valid_revenue: false,
      validation: { status: "fail" },
    },
  });
  const revenue = cards.find((card) => card.label === "Valid fee revenue");
  assert.match(revenue?.value || "", /Ancestor 500 satoshis/);
  assert.match(revenue?.value || "", /AI N\/A — candidate invalid/);
  assert.equal((revenue?.value || "").includes("9000"), false);
});

test("model status does not invent importance weights and the trace is clipped", () => {
  const note = modelFeatureNote(["fee_rate", "tx_age_seconds"]);
  assert.equal(note.importance, "unavailable");
  assert.deepEqual(note.features, ["fee_rate", "tx_age_seconds"]);
  assert.equal(note.note.toLowerCase().includes("importance"), true);
  const trace = selectionTrace([1, 2, 3, 4], 2);
  assert.deepEqual(trace.shown, [1, 2]);
  assert.equal(trace.hidden, 2);
  assert.equal(selectionTrace(undefined).shown.length, 0);
});

test("miner versus AI charts keep an invalid miner fee out of valid revenue", () => {
  const charts = minerAiCharts(
    {
      status: "invalid_selection",
      tx_count: 3501,
      total_size: 999961,
      fill_pct: 99.99,
      total_fee_satoshis: 410563898,
      raw_fee_satoshis: 410563898,
      valid_fee_satoshis: null,
      fee_is_valid_revenue: false,
      runtime: { selection_seconds: 0.4, total_seconds: 1.1 },
      validation: { status: "fail", order_violations: [{}, { missing: true }], conflicts: [{}] },
    },
    {
      status: "success",
      tx_count: 8769,
      total_size: 999902,
      fill_pct: 99.99,
      total_fee_satoshis: 141495401,
      valid_fee_satoshis: 141495401,
      fee_is_valid_revenue: true,
      runtime: { selection_seconds: 19 },
      validation: { status: "pass" },
    },
  );
  const fee = charts.find((chart) => chart.id === "fee");
  assert.ok(fee);
  assert.equal(fee.bars[0].name, "Miner");
  assert.equal(fee.bars[1].name, "AI Block");
  assert.equal(fee.bars.some((bar) => bar.name === "Dependency"), false);
  assert.equal(charts.some((chart) => chart.id === "fee-rate" || chart.id === "construction"), false);
  assert.equal(charts.find((chart) => chart.id === "transactions")?.title, "Transactions selected");
  assert.match(charts.find((chart) => chart.id === "transactions")?.definition || "", /not a higher fee/);
  assert.equal(charts.find((chart) => chart.id === "runtime")?.title, "Total construction time");
  assert.deepEqual(
    charts.filter((chart) => chart.section === "primary").map((chart) => chart.id),
    ["fee", "transactions", "utilization", "validity", "runtime"],
  );
  assert.deepEqual(
    charts.filter((chart) => chart.section === "technical").map((chart) => chart.id),
    ["size", "selection", "selection-throughput"],
  );
  assert.equal(fee.bars[0].value, null);
  assert.equal(fee.bars[0].rawValue, 410563898);
  assert.equal(fee.bars[1].value, 141495401);
  assert.equal(fee.display, "fees");
  assert.match(fee.bars[0].validFeeText || "", /N\/A — candidate invalid/);
  assert.match(fee.bars[0].rawFeeText || "", /Attempted raw fee: 410563898 satoshis, unvalidated/);
  assert.equal((fee.bars[0].rawFeeText || "").includes("valid revenue"), false);
  assert.equal(charts.find((chart) => chart.id === "size")?.bars[0].value, 999961);
  assert.equal(charts.find((chart) => chart.id === "transactions")?.bars[1].value, 8769);
  assert.equal(charts.find((chart) => chart.id === "selection")?.bars[1].value, 19);
  assert.equal(charts.find((chart) => chart.id === "selection-throughput")?.bars[0].value, 3501 / 0.4);
  assert.equal(charts.some((chart) => chart.id === "builder-throughput"), false);
  assert.match(fee.bars[1].caption, /Valid revenue/);
  assert.equal(fee.bars[0].caption.toLowerCase().includes("valid revenue.") && !fee.bars[0].caption.includes("not valid"), false);
  const validity = charts.find((chart) => chart.id === "validity");
  assert.ok(validity);
  assert.equal(validity.display, "status");
  assert.equal(validity.bars[0].verdict, "FAIL");
  assert.match(validity.bars[0].caption, /1 dependency-order violation/);
  assert.match(validity.bars[0].caption, /1 missing ancestor/);
  assert.match(validity.bars[0].caption, /1 known conflict/);
  assert.equal(validity.bars[1].verdict, "PASS");
  assert.equal(validity.bars.length, 2);
  assert.ok(charts.every((chart) => chart.definition.length > 0));
});

test("a saved miner failure uses the omitted count and does not invent the missing split", () => {
  const charts = minerAiCharts({
    status: "invalid_selection",
    total_fee_satoshis: 410563898,
    raw_fee_satoshis: 410563898,
    fee_is_valid_revenue: false,
    validation: { status: "fail", order_violations_omitted: 1743, conflict_free: false },
  });
  const validity = charts.find((chart) => chart.id === "validity");
  assert.equal(validity?.bars[0].verdict, "FAIL");
  assert.match(validity?.bars[0].caption || "", /1743 combined dependency-order records/);
  assert.match(validity?.bars[0].caption || "", /Missing-ancestor count: Unavailable/);
  assert.match(validity?.bars[0].caption || "", /Conflict count: Unavailable/);
  assert.equal((validity?.bars[0].caption || "").includes("Counts were not reported"), false);
  assert.equal((validity?.bars[0].caption || "").includes("0 known conflict"), false);
});

test("the paper comparison keeps their fee gap out of this implementation", () => {
  const rows = paperComparison();
  const fee = rows.find((row) => row.topic === "Fee result");
  assert.ok(fee);
  assert.match(fee.paper, /11\.34%/);
  assert.match(fee.paper, /theirs/i);
  assert.equal(fee.implementation.includes("11.34"), false);
  assert.equal(rows.some((row) => row.implementation.toLowerCase().includes("beats")), false);
});
