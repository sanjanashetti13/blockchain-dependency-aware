import assert from "node:assert/strict";
import test from "node:test";
import { packWinner, type DatasetRun } from "./demoView.ts";

const run = {
  dataset: "mempoolscape",
  name: "MempoolScape",
  model: "XGBoost regressor",
  target: "BlocksToConfirm",
  rows_read: 100,
  rows_trained: 80,
  rows_scored: 20,
  metric_name: "Mean absolute error",
  metric_value: 1.2,
  columns: [],
  preview: [],
  ml_pack: { selected_shown: [], selected_count_shown: 0, total_fee: 10, total_size: 20, capacity: 100 },
  fee_rate_pack: { selected_shown: [], selected_count_shown: 0, total_fee: 40, total_size: 20, capacity: 100 },
  note: "",
} satisfies DatasetRun;

test("the pack line reports the higher fee", () => {
  assert.match(packWinner(run), /Fee-rate order packs 40 fee/);
});
