import assert from "node:assert/strict";
import test from "node:test";
import { formatNumber, formatSignedPercent, seriesFor, type ResearchGroup } from "./researchFindings.ts";

const groups: ResearchGroup[] = [
  {
    plan: "shallow",
    n: 400,
    algorithms: {
      miner: { median_valid_fee_satoshis: null, median_total_seconds: 0.01 },
      ai_full: { median_valid_fee_satoshis: 80 },
      ancestor_fee_rate: { median_valid_fee_satoshis: 100 },
    },
  },
  {
    plan: "independent",
    n: 1000,
    algorithms: { ai_full: { median_valid_fee_satoshis: 10 } },
  },
  {
    plan: "shallow",
    n: 1000,
    algorithms: { ai_full: { median_valid_fee_satoshis: null, median_total_seconds: 0 } },
  },
];

test("missing research measurements stay unavailable", () => {
  assert.equal(formatNumber(null), "N/A");
  assert.equal(formatNumber(undefined), "N/A");
  assert.equal(formatSignedPercent(null), "N/A");
  assert.equal(formatNumber(0, 3), "0");
});

test("chart series keep the recorded plan and do not fill gaps with zero", () => {
  const series = seriesFor(groups, "shallow", "ai_full", "median_valid_fee_satoshis");
  assert.deepEqual(series, [
    { n: 400, value: 80 },
    { n: 1000, value: null },
  ]);
  assert.equal(seriesFor(groups, "shallow", "miner", "median_valid_fee_satoshis")[0].value, null);
  assert.equal(seriesFor(groups, "independent", "ai_full", "median_total_seconds")[0].value, null);
});
