import assert from "node:assert/strict";
import test from "node:test";
import { builderCards, comparisonReport, consensusNote, exactnessNote, PAPER_GAP_NOTE, SYNTHETIC_DEEP_CHAIN } from "./constructionView.ts";

test("an invalid miner fee is not valid revenue and the raw fee stays unvalidated", () => {
  const cards = builderCards({
    snapshotId: "snap",
    running: null,
    miner: {
      status: "invalid_selection",
      snapshot_id: "snap",
      tx_count: 8,
      total_size: 120,
      capacity_unit: "vB",
      fill_pct: 4.8,
      total_fee_satoshis: 7982,
      raw_fee_satoshis: 7982,
      valid_fee_satoshis: null,
      fee_is_valid_revenue: false,
      validation: { status: "fail" },
    },
  });
  const miner = cards.find((card) => card.kind === "miner");
  const value = (label: string) => miner?.fields.find((field) => field.label === label)?.value;
  assert.equal(value("Validation status"), "Invalid selection");
  assert.equal(value("Valid fee revenue"), "N/A — candidate invalid");
  assert.match(value("Raw attempted fee") || "", /7982 satoshis \(unvalidated\)/);
  assert.equal(value("Valid fee revenue")?.includes("0"), false);
});

test("a missing fee stays unavailable instead of zero", () => {
  const cards = builderCards({
    snapshotId: "snap",
    running: null,
    ancestor: {
      status: "success",
      snapshot_id: "snap",
      tx_count: 2,
      validation: { status: "pass" },
      fee_is_valid_revenue: false,
      valid_fee_satoshis: null,
      total_fee_satoshis: null,
    },
  });
  const ancestor = cards.find((card) => card.kind === "dependency_fee");
  const fee = ancestor?.fields.find((field) => field.label === "Valid fee revenue")?.value;
  assert.equal(fee, "—");
  assert.notEqual(fee, "0 satoshis");
});

test("exactness is stated only from the response fields", () => {
  assert.equal(exactnessNote(undefined), null);
  assert.match(exactnessNote({ optimal: false }) || "", /optimal false/);
  assert.match(exactnessNote({ exactness: "unsupported" }) || "", /Not shown as an optimum/);
  assert.match(exactnessNote({ optimal: true, exactness: "exact" }) || "", /exact result/);
  assert.equal(consensusNote(false), "Prototype validation. consensus_validation is false.");
  assert.equal(consensusNote(undefined), null);
});

test("the synthetic fixture is the supported deep_chain request", () => {
  assert.deepEqual(SYNTHETIC_DEEP_CHAIN, { n: 8, seed: 44, structure: "deep_chain", capacity_vb: 2500 });
});

function passed(snapshotId: string, fee: number): {
  status: "success";
  snapshot_id: string;
  tx_count: number;
  total_size: number;
  capacity_unit: "vB";
  fill_pct: number;
  valid_fee_satoshis: number;
  total_fee_satoshis: number;
  fee_is_valid_revenue: true;
  optimal: false;
  validation: { status: "pass" };
} {
  return {
    status: "success",
    snapshot_id: snapshotId,
    tx_count: 4,
    total_size: 100,
    capacity_unit: "vB",
    fill_pct: 10,
    valid_fee_satoshis: fee,
    total_fee_satoshis: fee,
    fee_is_valid_revenue: true,
    optimal: false,
    validation: { status: "pass" },
  };
}

test("comparison keeps an invalid miner raw fee out of valid revenue and out of the fee bar", () => {
  const report = comparisonReport({
    activeSnapshotId: "snap",
    capacityLimit: 2500,
    capacityUnit: "vB",
    miner: {
      status: "invalid_selection",
      snapshot_id: "snap",
      tx_count: 8,
      total_fee_satoshis: 7982,
      raw_fee_satoshis: 7982,
      valid_fee_satoshis: null,
      fee_is_valid_revenue: false,
      optimal: false,
      validation: { status: "fail" },
    },
  });
  const miner = report.rows[0];
  assert.equal(miner.fields.find((field) => field.label === "Valid fee revenue")?.value, "N/A — candidate invalid");
  assert.match(miner.fields.find((field) => field.label === "Raw attempted fee")?.value || "", /7982 satoshis \(unvalidated\)/);
  assert.equal(miner.validFeeBar, null);
  assert.match(miner.exactness || "", /Not an exact optimum/);
  assert.match(report.paperNote, /11\.34%/);
  assert.equal(report.rows.some((row) => row.fields.some((field) => field.value.includes("11.34"))), false);
});

test("three results from one snapshot are a complete comparison", () => {
  const report = comparisonReport({
    activeSnapshotId: "snap",
    capacityLimit: 2500,
    capacityUnit: "vB",
    miner: passed("snap", 10),
    ai: passed("snap", 20),
    ancestor: passed("snap", 30),
  });
  assert.equal(report.completeness, "complete");
  assert.deepEqual(report.rows.map((row) => row.method), ["Miner Block", "AI Block", "Ancestor Fee-Rate"]);
  assert.deepEqual(report.rows.map((row) => row.validFeeBar), [10, 20, 30]);
  assert.match(report.capacity, /2,500 vB/);
  assert.match(report.capacity, /not Bitcoin's 4,000,000 weight-unit consensus limit/);
});

test("a missing builder leaves the comparison incomplete", () => {
  const report = comparisonReport({
    activeSnapshotId: "snap",
    miner: passed("snap", 10),
    ai: passed("snap", 20),
  });
  assert.equal(report.completeness, "partial");
  assert.equal(report.rows.length, 2);
  assert.equal(report.rows.some((row) => row.method === "Ancestor Fee-Rate"), false);
});

test("a snapshot change or clear drops earlier results from the comparison", () => {
  const built = { miner: passed("old", 10), ai: passed("old", 20), ancestor: passed("old", 30) };
  const changed = comparisonReport({ activeSnapshotId: "new", ...built });
  assert.equal(changed.rows.length, 0);
  assert.equal(changed.staleOmitted, 3);
  assert.equal(changed.completeness, "none");
  const cleared = comparisonReport({ activeSnapshotId: null, ...built });
  assert.equal(cleared.rows.length, 0);
  assert.equal(cleared.staleOmitted, 3);
});

test("a missing fee stays unavailable in the comparison", () => {
  const report = comparisonReport({
    activeSnapshotId: "snap",
    ancestor: {
      status: "success",
      snapshot_id: "snap",
      tx_count: 2,
      validation: { status: "pass" },
      fee_is_valid_revenue: false,
      valid_fee_satoshis: null,
      total_fee_satoshis: null,
      optimal: false,
    },
  });
  const fee = report.rows[0].fields.find((field) => field.label === "Valid fee revenue")?.value;
  assert.equal(fee, "—");
  assert.equal(report.rows[0].validFeeBar, null);
  assert.equal(PAPER_GAP_NOTE.includes("has not been reproduced"), true);
});
