import assert from "node:assert/strict";
import test from "node:test";
import { exactSolverReport, solverAssociation } from "./exactSolverView.ts";

const snap = "snap";

function base(over: Parameters<typeof exactSolverReport>[0] = { activeSnapshotId: snap, requestedSnapshotId: snap, running: false, error: null }) {
  return exactSolverReport({ activeSnapshotId: snap, requestedSnapshotId: snap, running: false, error: null, ...over });
}

test("no active snapshot does not run or invent a fee", () => {
  const report = exactSolverReport({ activeSnapshotId: null, requestedSnapshotId: null, running: false, error: null });
  assert.equal(report.phase, "need-snapshot");
  assert.equal(report.exactOptimum, false);
  assert.equal(report.optimumFee, null);
});

test("an exact optimal passing result shows the validated fee as an optimum", () => {
  const report = base({
    result: {
      status: "success",
      snapshot_id: snap,
      exactness: "exact",
      optimal: true,
      tx_count: 3,
      fee_is_valid_revenue: true,
      valid_fee_satoshis: 89,
      total_fee_satoshis: 89,
      validation: { status: "pass", consensus_validation: false },
      runtime: { total_seconds: 0.2, state_count: 12 },
    },
  });
  assert.equal(report.exactOptimum, true);
  assert.equal(report.optimumFee, "89 satoshis");
  assert.equal(report.runtimeSeconds, 0.2);
  assert.equal(report.stateCount, 12);
  assert.match(report.consensus || "", /consensus_validation is false/);
});

test("optimal false is not an exact optimum", () => {
  const report = base({
    result: {
      status: "success",
      snapshot_id: snap,
      exactness: "exact",
      optimal: false,
      fee_is_valid_revenue: true,
      valid_fee_satoshis: 40,
      validation: { status: "pass" },
    },
  });
  assert.equal(report.exactOptimum, false);
  assert.equal(report.optimumFee, null);
  assert.equal(report.candidateFee, "40 satoshis");
});

test("unsupported and incomplete responses are not optima and have no zero fee", () => {
  for (const status of ["unsupported", "incomplete"] as const) {
    const report = base({
      result: {
        status,
        snapshot_id: snap,
        exactness: status,
        optimal: false,
        error: status === "unsupported" ? "Layout is unsupported." : "The search stopped.",
        fee_is_valid_revenue: false,
        valid_fee_satoshis: null,
        total_fee_satoshis: null,
      },
    });
    assert.equal(report.exactOptimum, false);
    assert.equal(report.optimumFee, null);
    assert.equal(report.candidateFee, null);
    assert.equal(report.status, status === "unsupported" ? "Unsupported" : "Incomplete");
    assert.equal(JSON.stringify(report).includes("0 satoshis"), false);
  }
});

test("a validation failure is not an exact optimum", () => {
  const report = base({
    result: {
      status: "invalid_selection",
      snapshot_id: snap,
      exactness: "exact",
      optimal: true,
      tx_count: 2,
      raw_fee_satoshis: 50,
      total_fee_satoshis: 50,
      valid_fee_satoshis: null,
      fee_is_valid_revenue: false,
      validation: { status: "fail" },
    },
  });
  assert.equal(report.exactOptimum, false);
  assert.equal(report.optimumFee, null);
  assert.equal(report.candidateFee, null);
  assert.match(report.rawFee, /50 satoshis \(unvalidated\)/);
});

test("missing fee fields stay unavailable", () => {
  const report = base({
    result: {
      status: "success",
      snapshot_id: snap,
      exactness: "exact",
      optimal: true,
      fee_is_valid_revenue: false,
      valid_fee_satoshis: null,
      total_fee_satoshis: null,
      validation: { status: "pass" },
      runtime: {},
    },
  });
  assert.equal(report.exactOptimum, false);
  assert.equal(report.optimumFee, null);
  assert.equal(report.candidateFee, null);
  assert.equal(report.runtimeSeconds, null);
  assert.equal(report.stateCount, null);
});

test("a snapshot change or clear while solving hides the result", () => {
  assert.equal(solverAssociation("old", "new", "old"), "stale");
  assert.equal(solverAssociation("old", null, "old"), "stale");
  const report = exactSolverReport({
    activeSnapshotId: "new",
    requestedSnapshotId: "old",
    running: false,
    error: null,
    result: { status: "success", snapshot_id: "old", exactness: "exact", optimal: true, fee_is_valid_revenue: true, valid_fee_satoshis: 10, validation: { status: "pass" } },
  });
  assert.equal(report.phase, "stale");
  assert.equal(report.optimumFee, null);
});

test("a response snapshot id mismatch is not shown as the active result", () => {
  assert.equal(solverAssociation("snap", "snap", "other"), "mismatch");
  const report = base({
    result: { status: "success", snapshot_id: "other", exactness: "exact", optimal: true, fee_is_valid_revenue: true, valid_fee_satoshis: 10, validation: { status: "pass" } },
  });
  assert.equal(report.phase, "mismatch");
  assert.equal(report.optimumFee, null);
});
