import assert from "node:assert/strict";
import test from "node:test";

import { feeBars, percentChange, quartiles } from "./researchView.ts";

test("percentage change stays empty when the baseline fee is missing or zero", () => {
  assert.equal(percentChange(150, 100), 50);
  assert.equal(percentChange(100, 0), null);
  assert.equal(percentChange(null, 100), null);
});

test("fee bars average only successful runs with reliable fees", () => {
  const bars = feeBars([
    { run_id: "1", builder: "miner", status: "success", total_fee_reliable: true, total_fee_satoshis: 100 },
    { run_id: "2", builder: "miner", status: "success", total_fee_reliable: true, total_fee_satoshis: 300 },
    { run_id: "3", builder: "miner", status: "failed", total_fee_reliable: false, total_fee_satoshis: 9999 },
    { run_id: "4", builder: "dependency_fee", status: "success", total_fee_reliable: false, total_fee_satoshis: 50 },
  ]);
  assert.equal(bars.find((bar) => bar.builder === "miner")?.value, 200);
  assert.equal(bars.find((bar) => bar.builder === "miner")?.n, 2);
  assert.equal(bars.find((bar) => bar.builder === "dependency_fee")?.value, null);
  assert.equal(bars.find((bar) => bar.builder === "ai")?.n, 0);
});

test("quartiles describe the saved fee distribution", () => {
  const stats = quartiles([1, 2, 3, 4, 5]);
  assert.equal(stats?.min, 1);
  assert.equal(stats?.median, 3);
  assert.equal(stats?.max, 5);
  assert.equal(quartiles([]), null);
});
