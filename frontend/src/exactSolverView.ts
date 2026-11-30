import { blockStatus, comparisonTable, exactSolverBlocked, type CompareBlock } from "./freezeView.ts";
import { PAPER_GAP_NOTE, capacityDisclaimer, consensusNote } from "./constructionView.ts";

export type ExactResult = CompareBlock & {
  optimal?: boolean | null;
  runtime?: { total_seconds?: number | null; state_count?: number | null; dp_seconds?: number | null } | null;
};

export function solverAssociation(
  requestedSnapshotId: string,
  activeSnapshotId: string | null,
  responseSnapshotId: string | null | undefined,
): "current" | "stale" | "mismatch" {
  if (!activeSnapshotId || activeSnapshotId !== requestedSnapshotId) return "stale";
  if (responseSnapshotId !== requestedSnapshotId) return "mismatch";
  return "current";
}

function finite(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function validationStatus(block: ExactResult | undefined): string | null {
  return block?.validation_status || block?.validation?.status || null;
}

export function exactSolverReport(input: {
  activeSnapshotId: string | null;
  requestedSnapshotId: string | null;
  capacityLimit?: number | null;
  capacityUnit?: string | null;
  dataSource?: string | null;
  scope?: string | null;
  running: boolean;
  error: string | null;
  result?: ExactResult | null;
}): {
  phase: "need-snapshot" | "loading" | "idle" | "stale" | "mismatch" | "error" | "ready";
  message: string;
  status: string | null;
  exactOptimum: boolean;
  optimumFee: string | null;
  candidateFee: string | null;
  rawFee: string | null;
  runtimeSeconds: number | null;
  stateCount: number | null;
  consensus: string | null;
  limitNote: string;
  paperNote: string;
  capacity: string;
} {
  const blocked = exactSolverBlocked(input.dataSource, input.scope);
  const limitNote = blocked
    || "Exact solving is supported only for instances within the solver limits. Large historical and Sipa pools may be unsupported. This solver is not a Bitcoin consensus or script validator.";
  const base = {
    status: null,
    exactOptimum: false,
    optimumFee: null,
    candidateFee: null,
    rawFee: null,
    runtimeSeconds: null,
    stateCount: null,
    consensus: null,
    limitNote,
    paperNote: PAPER_GAP_NOTE,
    capacity: capacityDisclaimer(input.capacityLimit, input.capacityUnit),
  };
  if (!input.activeSnapshotId) {
    return { ...base, phase: "need-snapshot", message: "No snapshot is loaded. Load one on Overview. This page does not create a snapshot." };
  }
  if (input.running) {
    return { ...base, phase: "loading", message: "Running the pathwidth solver on the active snapshot." };
  }
  if (input.requestedSnapshotId && input.requestedSnapshotId !== input.activeSnapshotId) {
    return { ...base, phase: "stale", message: "The snapshot changed while the solver was running. The earlier result is not shown." };
  }
  if (input.error) {
    return { ...base, phase: "error", message: input.error };
  }
  if (!input.result) {
    return { ...base, phase: "idle", message: "The pathwidth solver has not been run for this snapshot." };
  }
  const association = solverAssociation(input.activeSnapshotId, input.activeSnapshotId, input.result.snapshot_id);
  if (association === "mismatch") {
    return { ...base, phase: "mismatch", message: "The solver response snapshot does not match the active snapshot. Its fee is not shown." };
  }
  const table = comparisonTable({
    snapshotId: input.activeSnapshotId,
    running: null,
    pathwidth_exact: input.result,
  });
  const cell = (metric: string) => table.find((row) => row.metric === metric)?.pathwidth_exact ?? "—";
  const validFee = cell("Total fees");
  const passed = validationStatus(input.result) === "pass";
  const feeText = /^[\d,]+(?:\.\d+)? satoshis$/.exec(validFee)?.[0] ?? null;
  const exactOptimum = input.result.exactness === "exact"
    && input.result.optimal === true
    && passed
    && input.result.fee_is_valid_revenue === true
    && feeText != null;
  const validation = input.result.validation as { consensus_validation?: boolean } | null | undefined;
  return {
    ...base,
    phase: "ready",
    message: input.result.error || blockStatus(input.result, false, input.activeSnapshotId),
    status: blockStatus(input.result, false, input.activeSnapshotId),
    exactOptimum,
    optimumFee: exactOptimum ? feeText : null,
    candidateFee: !exactOptimum && feeText ? feeText : null,
    rawFee: cell("Attempted raw fees"),
    runtimeSeconds: finite(input.result.runtime?.total_seconds ?? input.result.duration_seconds),
    stateCount: finite(input.result.runtime?.state_count),
    consensus: consensusNote(validation?.consensus_validation),
  };
}
