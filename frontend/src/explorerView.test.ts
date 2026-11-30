import assert from "node:assert/strict";
import test from "node:test";
import { explorerPhase, graphBelongs, graphCapNote, GRAPH_DRAW_CAP } from "./explorerView.ts";

test("no active snapshot asks for Overview and does not show an example", () => {
  const state = explorerPhase({ snapshotId: null, snapshotCount: null, confirmedLarge: false, loading: false, error: null, graph: null });
  assert.equal(state.phase, "need-snapshot");
  assert.match(state.message, /Overview/);
  assert.equal(state.showExample, false);
});

test("a graph is current only for the requested snapshot", () => {
  const graph = { snapshot_id: "snap", nodes: [{ txid: "a" }] };
  const state = explorerPhase({ snapshotId: "snap", snapshotCount: 1, confirmedLarge: false, loading: false, error: null, graph });
  assert.equal(state.phase, "ready");
  assert.equal(graphBelongs(graph, "snap"), true);
  assert.equal(state.showExample, false);
});

test("changing or clearing the snapshot drops the previous graph", () => {
  const oldGraph = { snapshot_id: "old", nodes: [{ txid: "a" }] };
  const changed = explorerPhase({ snapshotId: "new", snapshotCount: 8, confirmedLarge: false, loading: false, error: null, graph: oldGraph });
  assert.equal(changed.phase, "empty");
  assert.equal(graphBelongs(oldGraph, "new"), false);
  const cleared = explorerPhase({ snapshotId: null, snapshotCount: null, confirmedLarge: false, loading: false, error: null, graph: oldGraph });
  assert.equal(cleared.phase, "need-snapshot");
  assert.equal(cleared.showExample, false);
});

test("an API error or a malformed graph is not shown as current data", () => {
  const failed = explorerPhase({ snapshotId: "snap", snapshotCount: 8, confirmedLarge: false, loading: false, error: "Snapshot is not in this server process.", graph: null });
  assert.equal(failed.phase, "error");
  assert.match(failed.message, /not in this server process/);
  const malformed = explorerPhase({ snapshotId: "snap", snapshotCount: 8, confirmedLarge: false, loading: false, error: null, graph: { snapshot_id: "snap", nodes: "bad" } });
  assert.equal(malformed.phase, "error");
  const empty = explorerPhase({ snapshotId: "snap", snapshotCount: 0, confirmedLarge: false, loading: false, error: null, graph: { snapshot_id: "snap", nodes: [] } });
  assert.equal(empty.phase, "empty");
});

test("a capped graph says that not every transaction is drawn", () => {
  assert.equal(GRAPH_DRAW_CAP, 250);
  const note = graphCapNote({
    nodes: new Array(250).fill({ txid: "n" }),
    nodes_total: 400,
    nodes_omitted: 150,
    display_note: "This response draws a subset so the page stays responsive.",
  });
  assert.match(note || "", /subset/);
  assert.match(note || "", /not every|not the same as an edge that does not exist|subset/);
  const complete = graphCapNote({ nodes: [{ txid: "a" }], nodes_total: 1, nodes_omitted: 0, display_note: "Every snapshot node is included in this response." });
  assert.match(complete || "", /Every snapshot node/);
});

test("the example illustration is never the live graph", () => {
  for (const snapshotId of [null, "snap"]) {
    const state = explorerPhase({ snapshotId, snapshotCount: 8, confirmedLarge: false, loading: false, error: null, graph: snapshotId ? { snapshot_id: snapshotId, nodes: [{ txid: "a" }] } : null });
    assert.equal(state.showExample, false);
  }
});
