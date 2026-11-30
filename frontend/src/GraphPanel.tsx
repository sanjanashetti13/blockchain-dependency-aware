import { useMemo, useState } from "react";

export type GraphNode = {
  txid: string;
  input_status?: string;
  direct_parent_txids?: string[];
  ancestor_txids?: string[];
  child_txids?: string[];
  fee_satoshis?: number | null;
  fee_reliable?: boolean;
  size?: number | null;
  size_reliable?: boolean;
  size_unit?: string;
  fee_rate_sat_per_vb?: number | null;
  parents?: { role?: string; txid?: string }[];
};

export type SnapshotGraph = {
  snapshot_id?: string;
  captured_at?: string | null;
  scope?: string;
  data_source?: string;
  synthetic_note?: string | null;
  nodes: GraphNode[];
  edges: { parent_txid: string; child_txid: string; vout?: number | null }[];
  conflicts: { prev_txid: string; vout: number; txids: string[] }[];
  nodes_total?: number;
  nodes_omitted?: number;
  display_note?: string | null;
  data_coverage?: {
    total_transactions: number;
    transactions_with_complete_inputs: number;
    transactions_with_partial_inputs: number;
    transactions_with_unavailable_inputs: number;
    known_parent_child_edges: number;
    unresolved_references: number;
    conflict_groups: number;
    reliable_dependency_selection_possible: boolean;
    limitation?: string | null;
    provider_mempool_index?: {
      status?: string | null;
      reason?: string | null;
      count?: number | null;
      note?: string | null;
      lag_seconds?: number | null;
    } | null;
  };
};

const DRAW_LIMIT = 250;

function tone(status: string | undefined, selected: boolean, conflicted: boolean): string {
  if (selected) return "#86efac";
  if (conflicted) return "#fb7185";
  if (status === "unavailable" || status === "partial" || status === "unresolved" || status === "mixed") return "#fbbf24";
  if (status === "coinbase" || status === "confirmed" || status === "in_snapshot" || status === "no_parents") return "#7dd3fc";
  return "#a8a29e";
}

function coverageTotal(coverage: SnapshotGraph["data_coverage"]): number {
  if (!coverage) return 0;
  return coverage.transactions_with_complete_inputs + coverage.transactions_with_partial_inputs + coverage.transactions_with_unavailable_inputs;
}

function percent(count: number, total: number): string {
  if (!total) return "0.0";
  return ((count / total) * 100).toFixed(1);
}

export function GraphPanel({
  graph,
  selectedTxids,
  decisionFor,
}: {
  graph: SnapshotGraph;
  selectedTxids: string[];
  decisionFor: (txid: string) => string | null;
}) {
  const [focus, setFocus] = useState<string | null>(null);
  const [scale, setScale] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [drag, setDrag] = useState<{ x: number; y: number; panX: number; panY: number } | null>(null);
  const selected = useMemo(() => new Set(selectedTxids), [selectedTxids]);
  const conflicted = useMemo(() => {
    const ids = new Set<string>();
    for (const group of graph.conflicts || []) for (const txid of group.txids || []) ids.add(txid);
    return ids;
  }, [graph.conflicts]);
  const placed = useMemo(() => {
    const connected = new Set<string>();
    for (const edge of graph.edges || []) {
      connected.add(edge.parent_txid);
      connected.add(edge.child_txid);
    }
    const ranked = [...(graph.nodes || [])].sort((a, b) => Number(connected.has(b.txid)) - Number(connected.has(a.txid)) || a.txid.localeCompare(b.txid));
    const visible = ranked.slice(0, DRAW_LIMIT);
    const layers = new Map<number, GraphNode[]>();
    for (const node of visible) {
      const depth = Math.min(node.ancestor_txids?.length || 0, 12);
      const column = layers.get(depth) || [];
      column.push(node);
      layers.set(depth, column);
    }
    const points = new Map<string, { x: number; y: number; node: GraphNode }>();
    for (const [depth, column] of layers) {
      column.forEach((node, index) => {
        points.set(node.txid, { x: 40 + depth * 170, y: 30 + index * 28, node });
      });
    }
    return { points, omitted: Math.max(0, (graph.nodes || []).length - visible.length) };
  }, [graph]);
  const focusNode = graph.nodes.find((node) => node.txid === focus) || null;
  const coverage = graph.data_coverage;
  return (
    <section className="rounded-lg border border-stone-800 p-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-sm font-medium text-stone-200">Dependency graph</h2>
          <p className="mt-1 max-w-3xl text-xs leading-5 text-stone-500">
            {graph.data_source === "synthetic"
              ? "Synthetic snapshot."
              : graph.data_source === "historical_dataset"
                ? "Historical dataset snapshot."
                : "Live snapshot."}
          </p>
        </div>
        <p className="text-xs text-stone-400">
          Complete {coverage?.transactions_with_complete_inputs ?? "—"}
          {coverage ? ` (${percent(coverage.transactions_with_complete_inputs, coverageTotal(coverage))}%)` : ""} · Partial {coverage?.transactions_with_partial_inputs ?? "—"} · Unavailable{" "}
          {coverage?.transactions_with_unavailable_inputs ?? "—"} · Unresolved refs {coverage?.unresolved_references ?? "—"}
        </p>
      </div>
      {coverage ? (
        <svg viewBox="0 0 560 28" className="mt-3 w-full" role="img" aria-label="Input coverage">
          {(() => {
            const total = Math.max(1, coverage.transactions_with_complete_inputs + coverage.transactions_with_partial_inputs + coverage.transactions_with_unavailable_inputs);
            const complete = (coverage.transactions_with_complete_inputs / total) * 560;
            const partial = (coverage.transactions_with_partial_inputs / total) * 560;
            return (
              <>
                <rect x="0" y="4" width={complete} height="16" fill="#86efac" />
                <rect x={complete} y="4" width={partial} height="16" fill="#fbbf24" />
                <rect x={complete + partial} y="4" width={560 - complete - partial} height="16" fill="#78716c" />
              </>
            );
          })()}
        </svg>
      ) : null}
      <p className="mt-1 text-[11px] text-stone-500">Coverage bar: green complete inputs, amber partial, gray unavailable. Unavailable does not mean the transaction has no parents.</p>
      {coverage?.provider_mempool_index ? (
        <details className="mt-2 text-xs text-stone-500">
          <summary>Index note</summary>
          <p className="mt-1">
            {coverage.provider_mempool_index.status || "unknown"}
            {coverage.provider_mempool_index.reason || coverage.provider_mempool_index.note ? `. ${coverage.provider_mempool_index.reason || coverage.provider_mempool_index.note}` : ""}
          </p>
        </details>
      ) : null}
      {coverage?.limitation ? <p className="mt-3 text-sm text-amber-100">{coverage.limitation}</p> : null}
      {placed.omitted > 0 ? (
        <p className="mt-3 text-xs text-amber-100">
          Drawing {DRAW_LIMIT} of {graph.nodes.length} nodes so the page stays responsive. Hidden nodes are still part of the snapshot graph. An edge that is not drawn is not the same as an edge that does not exist.
        </p>
      ) : null}
      <div
        className="mt-3 h-[420px] overflow-hidden rounded-md border border-stone-800 bg-stone-950"
        onWheel={(event) => {
          event.preventDefault();
          setScale((current) => Math.min(2.5, Math.max(0.4, current + (event.deltaY < 0 ? 0.1 : -0.1))));
        }}
        onPointerDown={(event) => setDrag({ x: event.clientX, y: event.clientY, panX: pan.x, panY: pan.y })}
        onPointerMove={(event) => {
          if (!drag) return;
          setPan({ x: drag.panX + event.clientX - drag.x, y: drag.panY + event.clientY - drag.y });
        }}
        onPointerUp={() => setDrag(null)}
        onPointerLeave={() => setDrag(null)}
      >
        <svg width="100%" height="100%">
          <g transform={`translate(${pan.x} ${pan.y}) scale(${scale})`}>
            {(graph.conflicts || []).map((group) => {
              const placedIds = (group.txids || []).map((txid) => placed.points.get(txid)).filter((point): point is NonNullable<typeof point> => Boolean(point));
              if (placedIds.length < 2) return null;
              return placedIds.slice(1).map((point, index) => (
                <line
                  key={`conflict-${group.prev_txid}-${group.vout}-${index}`}
                  x1={placedIds[index].x}
                  y1={placedIds[index].y}
                  x2={point.x}
                  y2={point.y}
                  stroke="#fb7185"
                  strokeWidth="1.4"
                  strokeDasharray="4 3"
                />
              ));
            })}
            {(graph.edges || []).map((edge) => {
              const parent = placed.points.get(edge.parent_txid);
              const child = placed.points.get(edge.child_txid);
              if (!parent || !child) return null;
              return (
                <line
                  key={`${edge.parent_txid}-${edge.child_txid}-${edge.vout ?? "x"}`}
                  x1={parent.x}
                  y1={parent.y}
                  x2={child.x}
                  y2={child.y}
                  stroke="#57534e"
                  strokeWidth="1"
                />
              );
            })}
            {[...placed.points.values()].map(({ x, y, node }) => (
              <g key={node.txid} onClick={() => setFocus(node.txid)} style={{ cursor: "pointer" }} role="button" aria-label={`Transaction ${node.txid}`}>
                <circle cx={x} cy={y} r="6" fill={tone(node.input_status, selected.has(node.txid), conflicted.has(node.txid))} />
                <text x={x + 10} y={y + 3} fill="#e7e5e4" fontSize="10">
                  {node.txid.slice(0, 10)}
                </text>
              </g>
            ))}
          </g>
        </svg>
      </div>
      <p className="mt-2 text-[11px] text-stone-500">Green is in the selected dependency candidate. Red is in a conflict group. Amber means the input data is partial, unresolved, or unavailable. Drag to pan. Scroll to zoom.</p>
      {focusNode ? (
        <div className="mt-3 rounded-md border border-stone-800 p-3 text-sm">
          <p className="font-mono text-sky-200">{focusNode.txid}</p>
          <p className="mt-1 text-stone-300">Status: {focusNode.input_status || "unavailable"}</p>
          <p className="text-stone-400">
            Fee: {focusNode.fee_reliable && focusNode.fee_satoshis != null ? `${focusNode.fee_satoshis} satoshis` : "not reliable"}
          </p>
          <p className="text-stone-400">
            Size: {focusNode.size_reliable && focusNode.size != null ? `${focusNode.size} ${focusNode.size_unit || ""}` : "not reliable"}
          </p>
          <p className="text-stone-400">
            Fee rate: {focusNode.fee_rate_sat_per_vb != null ? `${focusNode.fee_rate_sat_per_vb.toFixed(3)} sat/vB` : "not a verified sat/vB rate"}
          </p>
          <p className="text-stone-400">Direct parents in this sample: {(focusNode.direct_parent_txids || []).join(", ") || "none in this snapshot"}</p>
          <p className="text-stone-400">
            Unresolved parents: {(focusNode.parents || []).filter((parent) => parent.role === "unresolved").map((parent) => parent.txid || "unknown parent").join(", ") || "none recorded"}
          </p>
          <p className="text-stone-400">Ancestors: {(focusNode.ancestor_txids || []).join(", ") || "none in this snapshot"}</p>
          <p className="text-stone-400">{decisionFor(focusNode.txid) || "No dependency-aware builder has recorded a decision for this transaction."}</p>
          {(graph.conflicts || []).some((group) => (group.txids || []).includes(focusNode.txid)) ? (
            <p className="text-stone-400">
              Conflict groups:{" "}
              {(graph.conflicts || [])
                .filter((group) => (group.txids || []).includes(focusNode.txid))
                .map((group) => `${group.prev_txid}:${group.vout} with ${(group.txids || []).join(", ")}`)
                .join(" · ")}
            </p>
          ) : null}
          {focusNode.input_status === "unavailable" ? (
            <p className="mt-2 text-amber-100">This transaction has no stored input list. That does not mean it has no parents.</p>
          ) : null}
        </div>
      ) : (
        <p className="mt-3 text-xs text-stone-500">Select a node to see its parents, ancestors, measurements, and any recorded selection decision.</p>
      )}
    </section>
  );
}
