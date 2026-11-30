import type { ConstructionStatus, StageRecord } from "./api";

const TERMINAL = new Set(["success", "partial", "failed"]);

export const STAGE_ORDER = [
  "capture_snapshot",
  "prepare_features",
  "run_inference",
  "build_miner",
  "build_ai",
  "build_optimized",
  "publish_metrics",
] as const;

export type BuilderKey = "miner" | "ai" | "optimized";

export function chooseBuilder(next: BuilderKey): { builder: BuilderKey; requestsCycle: false } {
  return { builder: next, requestsCycle: false };
}

export function transactionsForBuilder<T extends { in_miner: boolean; in_ai: boolean; in_optimized: boolean }>(
  rows: T[],
  builder: BuilderKey,
): T[] {
  if (builder === "miner") return rows.filter((row) => row.in_miner);
  if (builder === "ai") return rows.filter((row) => row.in_ai);
  return rows.filter((row) => row.in_miner || row.in_ai || row.in_optimized);
}

export function optimizedRelation(row: { in_miner: boolean; in_ai: boolean; in_optimized: boolean }): string {
  const notes: string[] = [];
  if (row.in_optimized && row.in_miner) notes.push("Kept from Miner");
  if (row.in_optimized && !row.in_miner) notes.push("Added after Miner");
  if (!row.in_optimized && row.in_miner) notes.push("Removed from Miner");
  if (row.in_optimized && row.in_ai) notes.push("Also in AI");
  if (row.in_optimized && !row.in_ai) notes.push("Not in AI");
  if (!row.in_optimized && row.in_ai) notes.push("In AI only");
  return notes.join(" · ") || "—";
}

export type StageState = "pending" | "in_progress" | "completed" | "failed" | "skipped";

export type StageDisplay = {
  id: string;
  state: StageState;
  duration_seconds: number | null;
  error: string | null;
};

export function describeStages(records: StageRecord[] | undefined): StageDisplay[] {
  const byName = new Map((records ?? []).map((stage) => [stage.name, stage]));
  return STAGE_ORDER.map((id) => {
    const record = byName.get(id);
    if (!record) {
      return { id, state: "pending", duration_seconds: null, error: null };
    }
    return {
      id,
      state: stageState(record.status),
      duration_seconds: record.duration_seconds,
      error: record.error,
    };
  });
}

function stageState(status: string): StageState {
  if (status === "success") return "completed";
  if (status === "failed") return "failed";
  if (status === "skipped") return "skipped";
  if (status === "in_progress") return "in_progress";
  return "pending";
}

export type StatusRevision = { version: number };

export function stageIsInProgress(input: {
  stageId: string;
  currentStage: string | null | undefined;
  cycleActive: boolean;
  displayedStatus?: string | null;
}): boolean {
  if (!input.cycleActive) return false;
  if (input.displayedStatus && TERMINAL.has(input.displayedStatus)) return false;
  return input.currentStage === input.stageId;
}

export function noteLiveStatus(revision: StatusRevision): void {
  revision.version += 1;
}

export function acceptConstructionUpdate(
  current: Pick<ConstructionStatus, "latest_finished_at" | "cycle_active" | "current_stage" | "active_cycle"> | null,
  incoming: Pick<ConstructionStatus, "latest_finished_at" | "cycle_active" | "current_stage" | "active_cycle">,
): boolean {
  const previous = current?.latest_finished_at;
  const next = incoming.latest_finished_at;
  if (previous && next && next < previous) return false;
  const sameCycle =
    current?.cycle_active &&
    incoming.cycle_active &&
    current.active_cycle?.cycle_id &&
    current.active_cycle.cycle_id === incoming.active_cycle?.cycle_id;
  if (sameCycle) {
    const left = STAGE_ORDER.indexOf((current?.current_stage || "") as (typeof STAGE_ORDER)[number]);
    const right = STAGE_ORDER.indexOf((incoming.current_stage || "") as (typeof STAGE_ORDER)[number]);
    if (left >= 0 && right >= 0 && right < left) return false;
  }
  return true;
}

export function shouldApplyFetchedStatus(
  current: Pick<ConstructionStatus, "latest_finished_at"> | null,
  fetched: Pick<ConstructionStatus, "latest_finished_at">,
  versionNow: number,
  versionAtStart: number,
): boolean {
  if (versionNow === versionAtStart) return true;
  const previous = current?.latest_finished_at;
  const next = fetched.latest_finished_at;
  if (!previous || !next) return false;
  return next > previous;
}
