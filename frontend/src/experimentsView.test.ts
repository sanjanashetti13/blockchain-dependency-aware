import assert from "node:assert/strict";
import test from "node:test";
import { chartLocalExperimentLog, experimentFrame, mlSearchView } from "./experimentsView.ts";

test("saved studies stay separate from the active snapshot", () => {
  const frame = experimentFrame();
  assert.match(frame.separation, /not measurements of the snapshot loaded in Overview/);
  assert.equal(frame.separation.includes("0 satoshis"), false);
});

test("local search is not one of the three construction builders", () => {
  assert.match(experimentFrame().localSearch, /not one of the three Block Construction builders/);
  assert.match(experimentFrame().localSearch, /opt-in XGBoost/);
});

test("ranking is not claimed to close a gap the generator never proposes", () => {
  assert.match(experimentFrame().generationLimit, /not among the generated moves/);
  assert.match(experimentFrame().generationLimit, /cannot select a block the generator does not propose/);
  assert.match(experimentFrame().generationLimit, /not the default/);
  assert.match(experimentFrame().unadopted.join(" "), /Extension actions remain unadopted/);
  assert.match(experimentFrame().unadopted.join(" "), /search-effort ordering remains unadopted/);
});

test("pair removal and two-family exchange stay unadopted", () => {
  const text = experimentFrame().unadopted.join(" ");
  assert.match(text, /Pair removal remains unadopted/);
  assert.match(text, /Two-family exchange remains research-only/);
});

test("the paper figure is not a project result and the local log is not charted", () => {
  const frame = experimentFrame();
  assert.match(frame.paper, /has not been reproduced/);
  assert.match(frame.localLog, /not charted/);
  assert.equal(chartLocalExperimentLog(), false);
});

test("a missing snapshot, a stale snapshot, and a missing fee stay unavailable", () => {
  assert.equal(mlSearchView({ activeSnapshotId: null, requestedSnapshotId: null, running: false, error: null }).phase, "need-snapshot");
  const stale = mlSearchView({
    activeSnapshotId: "new",
    requestedSnapshotId: "old",
    running: false,
    error: null,
    result: { snapshot_id: "old", fee_is_valid_revenue: true, valid_fee_satoshis: 10 },
  });
  assert.equal(stale.phase, "stale");
  assert.equal(stale.validFee, "Unavailable");
  const missing = mlSearchView({
    activeSnapshotId: "snap",
    requestedSnapshotId: "snap",
    running: false,
    error: null,
    result: { snapshot_id: "snap", status: "unsupported", fallback: true, valid_fee_satoshis: null, fee_is_valid_revenue: false },
  });
  assert.equal(missing.validFee, "Unavailable");
  assert.equal(missing.inference, null);
  assert.equal(JSON.stringify(missing).includes("0 satoshis"), false);
});
