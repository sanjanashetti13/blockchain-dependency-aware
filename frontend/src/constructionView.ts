import { comparisonTable, type CompareBlock, type CompareKind } from "./freezeView.ts";

export const SYNTHETIC_DEEP_CHAIN = {
  n: 8,
  seed: 44,
  structure: "deep_chain",
  capacity_vb: 2500,
} as const;

const BUILDERS = [
  { kind: "miner" as const, label: "Miner Block", clientKind: "miner" as const },
  { kind: "dependency_ml" as const, label: "AI Block", clientKind: "dependency_ml" as const },
  { kind: "dependency_fee" as const, label: "Ancestor Fee-Rate", clientKind: "dependency_fee" as const },
];

export type BuilderKind = (typeof BUILDERS)[number]["kind"];

export function builderChoices(): { kind: BuilderKind; label: string; clientKind: "miner" | "dependency_ml" | "dependency_fee" }[] {
  return BUILDERS.map((item) => ({ ...item }));
}

export function builderCards(input: {
  snapshotId: string;
  running: BuilderKind | null;
  miner?: CompareBlock;
  ai?: CompareBlock;
  ancestor?: CompareBlock;
}): { kind: BuilderKind; label: string; fields: { label: string; value: string }[] }[] {
  const table = comparisonTable({
    snapshotId: input.snapshotId,
    running: input.running,
    miner: input.miner,
    dependency_ml: input.ai,
    dependency_fee: input.ancestor,
  });
  const cell = (metric: string, kind: CompareKind) => table.find((row) => row.metric === metric)?.[kind] ?? "—";
  return BUILDERS.map((item) => ({
    kind: item.kind,
    label: item.label,
    fields: [
      { label: "Validation status", value: cell("Status", item.kind) },
      { label: "Transactions", value: cell("Transactions selected", item.kind) },
      { label: "Block size", value: cell("Capacity used", item.kind) },
      { label: "Capacity utilization", value: cell("Capacity utilization", item.kind) },
      { label: "Valid fee revenue", value: cell("Total fees", item.kind) },
      { label: "Raw attempted fee", value: cell("Attempted raw fees", item.kind) },
    ],
  }));
}

export function exactnessNote(block: { optimal?: boolean | null; exactness?: string | null } | null | undefined): string | null {
  if (!block) return null;
  if (block.optimal === true && block.exactness === "exact") {
    return "exactness exact, optimal true. This is an exact result for that supported instance.";
  }
  if (typeof block.exactness === "string" && block.exactness.length > 0) {
    return `exactness ${block.exactness}. Not shown as an optimum.`;
  }
  if (block.optimal === false) return "optimal false. Not an exact optimum.";
  return null;
}

export function consensusNote(flag: boolean | null | undefined): string | null {
  if (flag === false) return "Prototype validation. consensus_validation is false.";
  if (flag === true) return "The response set consensus_validation to true.";
  return null;
}

export const PAPER_GAP_NOTE =
  "The paper's reported 11.34% aggregate improvement has not been reproduced by this project. It is not a metric for the snapshot compared below.";

export function capacityDisclaimer(limit: number | null | undefined, unit: string | null | undefined): string {
  const amount = limit == null || Number.isNaN(limit) ? "unavailable" : `${limit.toLocaleString("en-US")} ${unit || "vB"}`;
  return `Experimental capacity ${amount}. This is not Bitcoin's 4,000,000 weight-unit consensus limit.`;
}

function sameSnapshot(block: CompareBlock | undefined, snapshotId: string): CompareBlock | undefined {
  if (!block?.snapshot_id || block.snapshot_id !== snapshotId) return undefined;
  return block;
}

function validFeeAmount(cell: string): number | null {
  const match = /^([\d,]+(?:\.\d+)?) satoshis$/.exec(cell);
  if (!match) return null;
  const value = Number(match[1].replace(/,/g, ""));
  return Number.isFinite(value) ? value : null;
}

export function comparisonReport(input: {
  activeSnapshotId: string | null;
  capacityLimit?: number | null;
  capacityUnit?: string | null;
  miner?: CompareBlock;
  ai?: CompareBlock;
  ancestor?: CompareBlock;
}): {
  capacity: string;
  completeness: "none" | "partial" | "complete";
  staleOmitted: number;
  rows: {
    method: string;
    fields: { label: string; value: string }[];
    exactness: string | null;
    consensus: string | null;
    validFeeBar: number | null;
  }[];
  paperNote: string;
} {
  const supplied = [input.miner, input.ai, input.ancestor];
  const staleOmitted = input.activeSnapshotId
    ? supplied.filter((block) => block && block.snapshot_id && block.snapshot_id !== input.activeSnapshotId).length
    : supplied.filter((block) => block).length;
  const miner = input.activeSnapshotId ? sameSnapshot(input.miner, input.activeSnapshotId) : undefined;
  const ai = input.activeSnapshotId ? sameSnapshot(input.ai, input.activeSnapshotId) : undefined;
  const ancestor = input.activeSnapshotId ? sameSnapshot(input.ancestor, input.activeSnapshotId) : undefined;
  const table = comparisonTable({
    snapshotId: input.activeSnapshotId || "",
    running: null,
    miner,
    dependency_ml: ai,
    dependency_fee: ancestor,
  });
  const cell = (metric: string, kind: CompareKind) => table.find((row) => row.metric === metric)?.[kind] ?? "—";
  const included = BUILDERS.flatMap((item) => {
    const block = item.kind === "miner" ? miner : item.kind === "dependency_ml" ? ai : ancestor;
    if (!block) return [];
    const validFee = cell("Total fees", item.kind);
    const validation = block.validation as { consensus_validation?: boolean } | null | undefined;
    return [{
      method: item.label,
      fields: [
        { label: "Validation status", value: cell("Status", item.kind) },
        { label: "Transactions", value: cell("Transactions selected", item.kind) },
        { label: "Block size", value: cell("Capacity used", item.kind) },
        { label: "Capacity utilization", value: cell("Capacity utilization", item.kind) },
        { label: "Valid fee revenue", value: validFee },
        { label: "Raw attempted fee", value: cell("Attempted raw fees", item.kind) },
      ],
      exactness: exactnessNote(block),
      consensus: consensusNote(validation?.consensus_validation),
      validFeeBar: validFeeAmount(validFee),
    }];
  });
  return {
    capacity: capacityDisclaimer(input.capacityLimit, input.capacityUnit),
    completeness: included.length === 0 ? "none" : included.length === BUILDERS.length ? "complete" : "partial",
    staleOmitted,
    rows: included,
    paperNote: PAPER_GAP_NOTE,
  };
}
