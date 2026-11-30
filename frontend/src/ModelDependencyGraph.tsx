type NodeSpec = {
  id: string;
  x: number;
  y: number;
  fee: string;
  size: string;
  tone: "root" | "child" | "conflict";
};

const NODE_W = 168;
const NODE_H = 78;

const NODES: NodeSpec[] = [
  { id: "Tx A", x: 318, y: 16, fee: "8,400", size: "320", tone: "root" },
  { id: "Tx B", x: 78, y: 148, fee: "12,600", size: "280", tone: "child" },
  { id: "Tx C", x: 408, y: 148, fee: "10,200", size: "300", tone: "child" },
  { id: "Tx H", x: 728, y: 148, fee: "15,800", size: "400", tone: "conflict" },
  { id: "Tx D", x: 78, y: 286, fee: "9,300", size: "220", tone: "child" },
  { id: "Tx E", x: 408, y: 286, fee: "7,500", size: "240", tone: "child" },
  { id: "Tx F", x: 4, y: 424, fee: "6,800", size: "180", tone: "child" },
  { id: "Tx G", x: 196, y: 424, fee: "5,100", size: "160", tone: "child" },
];

const FILLS = {
  root: { fill: "#d7ebfb", stroke: "#7eb6e6" },
  child: { fill: "#dff3df", stroke: "#8dce8d" },
  conflict: { fill: "#fde2e2", stroke: "#f0a3a3" },
};

function centerTop(node: NodeSpec): [number, number] {
  return [node.x + NODE_W / 2, node.y];
}

function centerBottom(node: NodeSpec): [number, number] {
  return [node.x + NODE_W / 2, node.y + NODE_H];
}

function byId(id: string): NodeSpec {
  const node = NODES.find((item) => item.id === id);
  if (!node) throw new Error(id);
  return node;
}

function edge(from: string, to: string, fromSide: "bottom" | "bottom-left" | "bottom-right" = "bottom"): string {
  const parent = byId(from);
  const child = byId(to);
  const [x2, y2] = centerTop(child);
  let x1 = parent.x + NODE_W / 2;
  const y1 = parent.y + NODE_H;
  if (fromSide === "bottom-left") x1 -= 28;
  if (fromSide === "bottom-right") x1 += 28;
  return `M ${x1} ${y1} L ${x2} ${y2 - 2}`;
}

export function ModelDependencyGraph() {
  const conflictY = byId("Tx C").y + NODE_H / 2;
  const conflictX1 = byId("Tx C").x + NODE_W;
  const conflictX2 = byId("Tx H").x;
  const conflictMid = (conflictX1 + conflictX2) / 2;
  return (
    <section className="rounded-lg border border-slate-800 bg-slate-950/60 p-4 text-slate-100">
      <h2 className="text-sm font-medium text-slate-100">Illustrative dependency example</h2>
      <p className="mt-1 text-xs leading-5 text-slate-400">
        Example only. These transactions are not from the loaded dataset. A solid arrow means the parent must be included before the child. The dashed cross means Tx C and Tx H conflict, so only one of them can be selected.
      </p>
      <svg viewBox="0 0 910 520" role="img" aria-label="Model dependency graph from Tx A to Tx G, with a conflict between Tx C and Tx H" className="mt-3 h-auto w-full">
        <defs>
          <marker id="model-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
            <path d="M 0 1.2 L 9 5 L 0 8.8 Z" fill="#64748b" />
          </marker>
        </defs>
        <path d={edge("Tx A", "Tx B", "bottom-left")} fill="none" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#model-arrow)" />
        <path d={edge("Tx A", "Tx C", "bottom-right")} fill="none" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#model-arrow)" />
        <path d={edge("Tx B", "Tx D")} fill="none" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#model-arrow)" />
        <path d={edge("Tx C", "Tx E")} fill="none" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#model-arrow)" />
        <path d={edge("Tx D", "Tx F", "bottom-left")} fill="none" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#model-arrow)" />
        <path d={edge("Tx D", "Tx G", "bottom-right")} fill="none" stroke="#64748b" strokeWidth="1.6" markerEnd="url(#model-arrow)" />
        <line x1={conflictX1 + 8} y1={conflictY} x2={conflictX2 - 8} y2={conflictY} stroke="#e11d48" strokeWidth="1.8" strokeDasharray="6 5" />
        <g transform={`translate(${conflictMid} ${conflictY})`} aria-hidden="true">
          <circle r="11" fill="#fff" stroke="#e11d48" strokeWidth="1.6" />
          <path d="M -5 -5 L 5 5 M 5 -5 L -5 5" stroke="#e11d48" strokeWidth="1.8" />
        </g>
        {NODES.map((node) => {
          const colors = FILLS[node.tone];
          const [cx] = centerBottom(node);
          return (
            <g key={node.id}>
              <rect x={node.x} y={node.y} width={NODE_W} height={NODE_H} rx="12" fill={colors.fill} stroke={colors.stroke} strokeWidth="1.5" />
              <text x={cx} y={node.y + 24} textAnchor="middle" fontSize="15" fontWeight="650" fill="#1c1917">{node.id}</text>
              <text x={cx} y={node.y + 44} textAnchor="middle" fontSize="12" fill="#44403c">Fee: {node.fee} sats</text>
              <text x={cx} y={node.y + 62} textAnchor="middle" fontSize="12" fill="#44403c">Size: {node.size} vB</text>
            </g>
          );
        })}
      </svg>
    </section>
  );
}
