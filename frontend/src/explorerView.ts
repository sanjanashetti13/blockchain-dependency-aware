export const GRAPH_DRAW_CAP = 250;
export const LARGE_GRAPH_COUNT = 5000;

export type ExplorerPhase = "need-snapshot" | "confirm-large" | "loading" | "ready" | "empty" | "error";

export function explorerPhase(input: {
  snapshotId: string | null;
  snapshotCount: number | null;
  confirmedLarge: boolean;
  loading: boolean;
  error: string | null;
  graph: { snapshot_id?: string | null; nodes?: unknown } | null;
}): { phase: ExplorerPhase; message: string; showExample: false } {
  if (!input.snapshotId) {
    return {
      phase: "need-snapshot",
      message: "No snapshot is loaded. Load one on Overview. This page does not create a snapshot or an example graph.",
      showExample: false,
    };
  }
  if (input.loading) {
    return { phase: "loading", message: "Loading the dependency graph for this snapshot.", showExample: false };
  }
  if (input.error) {
    return { phase: "error", message: input.error, showExample: false };
  }
  const large = (input.snapshotCount ?? 0) > LARGE_GRAPH_COUNT;
  const current = input.graph && input.graph.snapshot_id === input.snapshotId ? input.graph : null;
  if (!current && large && !input.confirmedLarge) {
    return {
      phase: "confirm-large",
      message: `This snapshot has ${input.snapshotCount?.toLocaleString("en-US")} transactions. Load the graph only if you want that request. It is not fetched automatically.`,
      showExample: false,
    };
  }
  if (!current) {
    return { phase: "empty", message: "No graph is loaded for this snapshot.", showExample: false };
  }
  if (!Array.isArray(current.nodes)) {
    return { phase: "error", message: "The graph response did not include a node list. The previous graph is not shown.", showExample: false };
  }
  if (current.nodes.length === 0) {
    return { phase: "empty", message: "This snapshot graph has no transactions to draw.", showExample: false };
  }
  return { phase: "ready", message: "Dependency graph for the active snapshot.", showExample: false };
}

export function graphCapNote(graph: {
  nodes?: unknown[] | null;
  nodes_total?: number | null;
  nodes_omitted?: number | null;
  display_note?: string | null;
} | null): string | null {
  if (!graph) return null;
  const drawn = Array.isArray(graph.nodes) ? graph.nodes.length : 0;
  const total = typeof graph.nodes_total === "number" ? graph.nodes_total : drawn;
  const omitted = typeof graph.nodes_omitted === "number" ? graph.nodes_omitted : Math.max(0, total - GRAPH_DRAW_CAP);
  if (omitted > 0 || total > GRAPH_DRAW_CAP || drawn > GRAPH_DRAW_CAP) {
    return graph.display_note
      || `At most ${GRAPH_DRAW_CAP} of ${total.toLocaleString("en-US")} nodes are drawn. Hidden nodes remain in the snapshot. An edge that is not drawn is not an edge that does not exist.`;
  }
  return graph.display_note ?? null;
}

export function graphBelongs(graph: { snapshot_id?: string | null } | null, snapshotId: string | null): boolean {
  return Boolean(snapshotId && graph?.snapshot_id === snapshotId);
}
