import assert from "node:assert/strict";
import test from "node:test";
import {
  averageFeeRate,
  builderThroughput,
  feeInterpretation,
  performanceRows,
  scaleSeries,
  selectionThroughput,
  throughput,
  validFeeSats,
} from "./performanceView.ts";

test("a builder that was not run stays distinct from an unmeasured duration", () => {
  const rows = performanceRows(undefined, undefined, undefined);
  assert.equal(rows.every((row) => row.miner === "Not run" && row.ancestor === "Not run" && row.ai === "Not run"), true);
});

test("invalid miner revenue stays unavailable and throughput uses the recorded durations", () => {
  const rows = performanceRows(
    {
      status: "invalid_selection",
      tx_count: 3501,
      total_size: 999961,
      fill_pct: 99.9961,
      total_fee_satoshis: 410563898,
      raw_fee_satoshis: 410563898,
      fee_is_valid_revenue: false,
      duration_seconds: 1.179117,
      runtime: null,
      validation: { status: "fail", order_violations_omitted: 1743, conflict_free: false },
    },
    {
      status: "success",
      tx_count: 3183,
      total_size: 999920,
      fill_pct: 99.992,
      total_fee_satoshis: 340493358,
      valid_fee_satoshis: 340493358,
      fee_is_valid_revenue: true,
      runtime: { selection_seconds: 17.077173799974844, total_seconds: 30.745690100011416 },
      validation: { status: "pass", order_violations: [], conflicts: [] },
    },
    {
      status: "success",
      tx_count: 8769,
      total_size: 999902,
      fill_pct: 99.9902,
      total_fee_satoshis: 141495401,
      valid_fee_satoshis: 141495401,
      fee_is_valid_revenue: true,
      runtime: { selection_seconds: 14.936047299997881, total_seconds: 34.977565700071864 },
      validation: { status: "pass", conflicts: [] },
    },
  );
  const value = (metric: string, column: "miner" | "ancestor" | "ai") => rows.find((row) => row.metric === metric)?.[column];
  assert.equal(validFeeSats({ status: "invalid_selection", fee_is_valid_revenue: false, total_fee_satoshis: 410563898 }), null);
  assert.match(value("Candidate validity", "miner") || "", /FAIL/);
  assert.match(value("Candidate validity", "miner") || "", /1743 combined/);
  assert.equal(value("Valid candidate fee (sats)", "miner"), "N/A");
  assert.match(value("Attempted raw fee (sats)", "miner") || "", /410,563,898 unvalidated/);
  assert.equal(value("Average selected fee rate (sats\/vB)", "miner"), "N/A");
  assert.equal(value("Selection throughput (tx\/s)", "miner"), "N/A");
  assert.equal(rows.some((row) => row.metric === "End-to-end builder throughput (tx/s)"), false);
  assert.equal(value("Selection throughput (tx\/s)", "ancestor"), (3183 / 17.077173799974844).toLocaleString("en-US", { maximumFractionDigits: 3 }));
  assert.equal(averageFeeRate({
    status: "success",
    total_size: 999920,
    valid_fee_satoshis: 340493358,
    fee_is_valid_revenue: true,
    validation: { status: "pass" },
  }), 340493358 / 999920);
  const gap = feeInterpretation(
    { status: "success", valid_fee_satoshis: 340493358, fee_is_valid_revenue: true, validation: { status: "pass" }, runtime: { total_seconds: 30 } },
    { status: "success", valid_fee_satoshis: 141495401, fee_is_valid_revenue: true, validation: { status: "pass" }, runtime: { total_seconds: 35 } },
  );
  assert.ok((gap.feeDifferencePct || 0) < 0);
  assert.match(gap.text, /lower than Ancestor Fee-Rate/);
  assert.equal(throughput(10, 0), null);
  assert.equal(throughput(10, null), null);
});

test("scalability medians use measured values and skip missing sizes", () => {
  const rows = [1, 2, 3].map((seed) => ({
    plan: "mixed",
    n: seed === 3 ? 50000 : 20000,
    seed,
    capacity_vb: 1000000,
    status: "completed",
    strategies: {
      miner: {
        status: seed === 1 ? "invalid_selection" : "success",
        validation_status: seed === 1 ? "fail" : "pass",
        tx_count: 10,
        total_fee_satoshis: seed === 1 ? null : 100 * seed,
        reported_fee_satoshis: 9999,
        total_size: 100,
        capacity_utilization: 0.5,
        selection_seconds: null,
        end_to_end_seconds: seed,
        peak_traced_bytes: 1000 * seed,
        rss_after_bytes: null,
        input_per_second_pool_over_call: 9999,
      },
      ai: {
        status: "success",
        validation_status: "pass",
        tx_count: 8,
        total_fee_satoshis: 50,
        total_size: 80,
        capacity_utilization: 0.4,
        selection_seconds: null,
        end_to_end_seconds: 4,
        peak_traced_bytes: 20,
      },
    },
  }));
  const fees = scaleSeries(rows, "mixed", "miner", "valid_fee");
  assert.deepEqual(fees.map((point) => point.n), [20000, 50000]);
  assert.equal(fees[0].median, 200);
  assert.equal(fees[0].included, 1);
  assert.equal(fees[0].invalid, 1);
  assert.equal(fees[1].median, 300);
  const time = scaleSeries(rows, "mixed", "miner", "end_to_end_seconds");
  assert.equal(time[0].median, 1.5);
  assert.equal(time[0].seeds, 2);
  const throughputPoints = scaleSeries(rows, "mixed", "ai", "builder_throughput");
  assert.equal(throughputPoints[0].median, 8 / 4);
  assert.equal(builderThroughput(rows[0].strategies.miner), 10 / 1);
  assert.equal(selectionThroughput(rows[0].strategies.miner), null);
  assert.equal(scaleSeries(rows, "deep", "ai", "peak_traced_bytes").length, 0);
});
