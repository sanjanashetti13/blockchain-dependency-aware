export type ViewMode = "live" | "frozen";

export const SYNTHETIC_BANNER = "Synthetic Data — Not Live Bitcoin Mempool Data";
export const DATASET_BANNER = "Historical Dataset Pool — Not Live Mempool Data and Not Necessarily One Historical Snapshot";
export const DATASET_SUBSET_BANNER = "Historical Dataset Subset — Not the Full Imported Pool";

export function simulationStatus(dataSource?: string | null, scope?: string | null): {
  mode: "live" | "simulation" | "dataset";
  banner: string | null;
} {
  if (dataSource === "synthetic") {
    return { mode: "simulation", banner: SYNTHETIC_BANNER };
  }
  if (dataSource === "historical_dataset") {
    return {
      mode: "dataset",
      banner: scope === "explicit_entry_time_subset" ? DATASET_SUBSET_BANNER : DATASET_BANNER,
    };
  }
  return { mode: "live", banner: null };
}

export function datasetIdentityLine(input: {
  name?: string | null;
  authors?: string | null;
  sourceFile?: string | null;
  imported?: number | null;
  loaded?: number | null;
  snapshotId?: string | null;
  capacity?: number | null;
  unit?: string | null;
}): string {
  const count = (value: number | null | undefined) =>
    value == null ? "unknown" : value.toLocaleString("en-US");
  return [
    input.name || "Bitcoin Memory Pool Transaction Dataset",
    input.authors || "Zening Zhao and Jinsong Wang",
    input.sourceFile || "MemoryPool.sql",
    `Imported rows ${count(input.imported)}`,
    `Loaded rows ${count(input.loaded)}`,
    `Snapshot ${input.snapshotId || "not loaded"}`,
    `Capacity ${input.capacity == null ? "unknown" : count(input.capacity)} ${input.unit || "vB"}`,
  ].join(" · ");
}

export function datasetRunLabel(fullDataset: boolean | null | undefined): string {
  if (fullDataset === true) return "Full historical log — many entry times, not one simultaneous mempool";
  if (fullDataset === false) return "Partial dataset run";
  return "Dataset scope not reported";
}

export function datasetLoadBody(entire: boolean, limit?: number): { entire: boolean; limit?: number } {
  if (entire) return { entire: true };
  return { entire: false, limit };
}

export type DatasetFacts = {
  data_source?: string | null;
  active?: boolean;
  count?: number | null;
  dataset?: {
    scope?: string | null;
    imported_transactions?: number | null;
    database_row_count?: number | null;
    loaded_transactions?: number | null;
    load_limit?: number | null;
    full_dataset?: boolean | null;
  } | null;
};

export function isFullDatasetSnapshot(snapshot: DatasetFacts | null | undefined): boolean {
  if (!snapshot || snapshot.data_source !== "historical_dataset") return false;
  if (snapshot.dataset?.full_dataset === false) return false;
  const imported = snapshot.dataset?.database_row_count ?? snapshot.dataset?.imported_transactions;
  const loaded = snapshot.dataset?.loaded_transactions ?? snapshot.count;
  return snapshot.dataset?.scope === "full_historical_dataset_pool"
    && snapshot.dataset?.load_limit == null
    && typeof imported === "number"
    && imported > 0
    && loaded === imported;
}

export function datasetStatusLine(state: {
  loading: boolean;
  building: boolean;
  failed: boolean;
  verified: boolean;
  loadedCount: number | null;
  constructionDone: boolean;
}): string {
  if (state.building) return "Building candidate blocks from the loaded dataset…";
  if (state.loading) return "Loading historical Bitcoin transaction dataset…";
  if (state.failed) return "Dataset load failed";
  if (state.verified && state.constructionDone) return "Block construction completed";
  if (state.verified && state.loadedCount != null) return `Dataset loaded: ${state.loadedCount.toLocaleString("en-US")} records`;
  return "Dataset ready to load";
}

export function visibleTransactions<T>(mode: ViewMode, liveRows: T[], frozenRows: T[]): T[] {
  return mode === "frozen" ? frozenRows : liveRows;
}

/** A stored result is shown as-is. Only a missing result asks the server to build. */
export function buildAction(hasResult: boolean): "show" | "run" {
  return hasResult ? "show" : "run";
}

export type CompareBlock = {
  status?: string;
  snapshot_id?: string;
  tx_count?: number | null;
  total_size?: number | null;
  capacity_limit?: number | null;
  capacity_unit?: string;
  fill_pct?: number | null;
  duration_seconds?: number | null;
  total_fee_satoshis?: number | null;
  total_fee_reliable?: boolean;
  raw_fee_satoshis?: number | null;
  valid_fee_satoshis?: number | null;
  fee_is_valid_revenue?: boolean;
  runtime?: {
    selection_seconds?: number | null;
    graph_seconds?: number | null;
    score_seconds?: number | null;
    validation_seconds?: number | null;
    total_seconds?: number | null;
  } | null;
  txids?: string[];
  error?: string | null;
  exactness?: string | null;
  validation_status?: string | null;
  validation?: {
    status?: string | null;
    order_violations?: unknown[] | null;
    conflicts?: unknown[] | null;
    order_violations_omitted?: number | null;
    dependency_order_violation_count?: number | null;
    missing_ancestor_count?: number | null;
    conflict_count?: number | null;
    conflict_free?: boolean | null;
  } | null;
};

export function invalidSelectionNote(validation: {
  order_violations?: unknown[] | null;
  conflicts?: unknown[] | null;
} | null | undefined): string {
  const orders = Array.isArray(validation?.order_violations) ? validation.order_violations.length : 0;
  const conflicts = Array.isArray(validation?.conflicts) ? validation.conflicts.length : 0;
  const orderLabel = orders === 1 ? "1 dependency-order violation" : `${orders} dependency-order violations`;
  const conflictLabel = conflicts === 1 ? "1 conflict" : `${conflicts} conflicts`;
  return `Prototype check failed (${orderLabel}, ${conflictLabel}). The builder's raw fee is not valid revenue.`;
}

export function timingBreakdown(runtime: {
  selection_seconds?: number | null;
  graph_seconds?: number | null;
  validation_seconds?: number | null;
  score_seconds?: number | null;
  total_seconds?: number | null;
  graph_reused?: boolean | null;
} | null | undefined): string | null {
  if (!runtime || runtime.selection_seconds == null) return null;
  const parts = [
    `Selection ${runtime.selection_seconds.toFixed(3)} s`,
    runtime.graph_seconds == null ? null : `Graph ${runtime.graph_seconds.toFixed(3)} s${runtime.graph_reused ? " (reused)" : ""}`,
    runtime.score_seconds == null ? null : `Scoring ${runtime.score_seconds.toFixed(3)} s`,
    runtime.validation_seconds == null ? null : `Validation ${runtime.validation_seconds.toFixed(3)} s`,
    runtime.total_seconds == null ? null : `Selector total ${runtime.total_seconds.toFixed(3)} s`,
  ].filter((part): part is string => part != null);
  return parts.join(" · ");
}

function showsMetrics(label: string): boolean {
  return label === "Success" || label === "Successful prototype candidate";
}

export type CompareKind = "miner" | "ai" | "optimize" | "dependency_fee" | "dependency_ml" | "pathwidth_exact" | "hybrid_repair";

export type CompareRow = {
  metric: string;
  miner: string;
  ai: string;
  optimize: string;
  dependency_fee: string;
  dependency_ml: string;
  pathwidth_exact: string;
  hybrid_repair: string;
};

function fixed(value: number | null | undefined, digits: number): string {
  if (value == null || Number.isNaN(value)) return "—";
  return value.toFixed(digits);
}

export function blockStatus(block: CompareBlock | undefined, running: boolean, snapshotId: string): string {
  if (running) return "Building";
  if (!block) return "Not built yet";
  if (block.snapshot_id && block.snapshot_id !== snapshotId) return "Different snapshot";
  const validation = block.validation_status || block.validation?.status;
  if (block.status === "invalid_selection") return "Invalid selection";
  if (block.exactness === "invalid" || block.status === "invalid") return "Invalid";
  if (block.status === "unsupported") return "Unsupported";
  if (block.status === "incomplete") return "Incomplete";
  if (block.status === "failed") {
    const error = `${block.error || ""}`.toLowerCase();
    if (error.includes("complete dependency") || error.includes("insufficient")) return "Insufficient data";
    return "Failed";
  }
  if (validation === "fail") return "Candidate invalid";
  if (block.status === "success" && validation === "pass") return "Successful prototype candidate";
  if (block.status !== "success" || block.tx_count == null) return "Unavailable";
  return "Success";
}

/** Share of the Miner transaction IDs that also appear in the other result. */
export function minerOverlap(minerIds: string[] | undefined, otherIds: string[] | undefined): string {
  if (!minerIds || !otherIds || minerIds.length === 0) return "—";
  const miner = new Set(minerIds);
  let shared = 0;
  for (const id of otherIds) {
    if (miner.has(id)) shared += 1;
  }
  return `${shared} / ${minerIds.length} (${((shared / minerIds.length) * 100).toFixed(1)}%)`;
}

function belongs(block: CompareBlock | undefined, snapshotId: string): boolean {
  return Boolean(block && (!block.snapshot_id || block.snapshot_id === snapshotId));
}

function metric(block: CompareBlock | undefined, running: boolean, snapshotId: string, value: string): string {
  if (!showsMetrics(blockStatus(block, running, snapshotId)) || !belongs(block, snapshotId)) return "—";
  return value;
}

function invalidCandidate(label: string): boolean {
  return label === "Invalid selection" || label === "Candidate invalid";
}

/** Builder fee that was attempted. Never the valid-revenue field. */
function attemptedRawFee(block: CompareBlock | undefined): number | null {
  if (!block) return null;
  if (block.raw_fee_satoshis != null) return block.raw_fee_satoshis;
  if (block.total_fee_satoshis != null) return block.total_fee_satoshis;
  return null;
}

export function invalidCandidateFields(block: CompareBlock | undefined): { label: string; value: string }[] {
  const raw = attemptedRawFee(block);
  const selection = block?.runtime?.selection_seconds;
  const total = block?.runtime?.total_seconds ?? block?.duration_seconds;
  const size = block?.total_size == null
    ? "—"
    : `${fixed(block.total_size, 0)} ${block.capacity_unit || ""}`.trim();
  return [
    { label: "Attempted transactions", value: fixed(block?.tx_count, 0) },
    { label: "Attempted size", value: size === "—" ? "—" : `${size} (unvalidated)` },
    { label: "Attempted utilization", value: block?.fill_pct == null ? "—" : `${fixed(block.fill_pct, 4)}% (unvalidated)` },
    { label: "Attempted raw fee", value: raw == null ? "Unavailable" : `${fixed(raw, 0)} satoshis (unvalidated)` },
    { label: "Valid candidate fee", value: "N/A — candidate invalid" },
    { label: "Selection runtime", value: selection == null ? "Unavailable" : `${fixed(selection, 3)} s` },
    { label: "Total construction runtime", value: total == null ? "Unavailable" : `${fixed(total, 3)} s` },
  ];
}

export function comparisonTable(input: {
  snapshotId: string;
  running: CompareKind | null;
  miner?: CompareBlock;
  ai?: CompareBlock;
  optimize?: CompareBlock;
  dependency_fee?: CompareBlock;
  dependency_ml?: CompareBlock;
  pathwidth_exact?: CompareBlock;
  hybrid_repair?: CompareBlock;
}): CompareRow[] {
  const columns: { kind: CompareKind; block?: CompareBlock }[] = [
    { kind: "miner", block: input.miner },
    { kind: "ai", block: input.ai },
    { kind: "optimize", block: input.optimize },
    { kind: "dependency_fee", block: input.dependency_fee },
    { kind: "dependency_ml", block: input.dependency_ml },
    { kind: "pathwidth_exact", block: input.pathwidth_exact },
    { kind: "hybrid_repair", block: input.hybrid_repair },
  ];
  const status = Object.fromEntries(
    columns.map((column) => [column.kind, blockStatus(column.block, input.running === column.kind, input.snapshotId)]),
  ) as Record<CompareKind, string>;

  const text = (kind: CompareKind, block: CompareBlock | undefined, value: string) =>
    metric(block, input.running === kind, input.snapshotId, value);

  const fees = (block: CompareBlock | undefined) => {
    if (!block || block.fee_is_valid_revenue === false) return "—";
    if (block.valid_fee_satoshis != null) return `${fixed(block.valid_fee_satoshis, 0)} satoshis`;
    if (block.total_fee_reliable && block.total_fee_satoshis != null) return `${fixed(block.total_fee_satoshis, 0)} satoshis`;
    return "Omitted";
  };

  const overlap = (block: CompareBlock | undefined, kind: CompareKind) => {
    if (kind === "miner") return showsMetrics(status.miner) ? "Baseline" : "—";
    if (!showsMetrics(status.miner) || !showsMetrics(status[kind])) return "—";
    if (!belongs(input.miner, input.snapshotId) || !belongs(block, input.snapshotId)) return "—";
    return minerOverlap(input.miner?.txids, block?.txids);
  };

  const cell = (kind: CompareKind, block: CompareBlock | undefined, value: string) => text(kind, block, value);
  const attempted = (kind: CompareKind, block: CompareBlock | undefined) =>
    invalidCandidate(status[kind]) && belongs(block, input.snapshotId);
  const sizeText = (block: CompareBlock | undefined) =>
    block?.total_size == null ? "—" : `${fixed(block.total_size, 0)} ${block.capacity_unit || ""}`.trim();
  const selectionTime = (block: CompareBlock | undefined) => {
    const seconds = block?.runtime?.selection_seconds;
    return seconds == null ? "Unavailable" : `${fixed(seconds, 3)} s`;
  };
  const constructionTime = (block: CompareBlock | undefined) => {
    const seconds = block?.runtime?.total_seconds ?? block?.duration_seconds;
    return seconds == null ? "Unavailable" : `${fixed(seconds, 3)} s`;
  };
  const row = (metricName: string, valueFor: (kind: CompareKind, block: CompareBlock | undefined) => string): CompareRow => ({
    metric: metricName,
    miner: valueFor("miner", input.miner),
    ai: valueFor("ai", input.ai),
    optimize: valueFor("optimize", input.optimize),
    dependency_fee: valueFor("dependency_fee", input.dependency_fee),
    dependency_ml: valueFor("dependency_ml", input.dependency_ml),
    pathwidth_exact: valueFor("pathwidth_exact", input.pathwidth_exact),
    hybrid_repair: valueFor("hybrid_repair", input.hybrid_repair),
  });
  return [
    row("Status", (kind) => status[kind]),
    row("Transactions selected", (kind, block) => (
      attempted(kind, block) ? (block?.tx_count == null ? "—" : `${fixed(block.tx_count, 0)} (attempted)`) : cell(kind, block, fixed(block?.tx_count, 0))
    )),
    row("Capacity used", (kind, block) => (
      attempted(kind, block) ? (sizeText(block) === "—" ? "—" : `${sizeText(block)} (unvalidated)`) : cell(kind, block, sizeText(block))
    )),
    row("Capacity utilization", (kind, block) => (
      attempted(kind, block)
        ? (block?.fill_pct == null ? "—" : `${fixed(block.fill_pct, 4)}% (unvalidated)`)
        : cell(kind, block, block?.fill_pct == null ? "—" : `${fixed(block.fill_pct, 4)}%`)
    )),
    row("Selection runtime", (kind, block) => (
      attempted(kind, block) ? selectionTime(block) : cell(kind, block, selectionTime(block))
    )),
    row("Total construction runtime", (kind, block) => (
      attempted(kind, block) ? constructionTime(block) : cell(kind, block, constructionTime(block))
    )),
    row("Total fees", (kind, block) => (
      attempted(kind, block) ? "N/A — candidate invalid" : cell(kind, block, fees(block))
    )),
    row("Attempted raw fees", (kind, block) => {
      if (!attempted(kind, block)) return "—";
      const raw = attemptedRawFee(block);
      return raw == null ? "Unavailable" : `${fixed(raw, 0)} satoshis (unvalidated)`;
    }),
    row("Transaction overlap with Miner", (kind, block) => overlap(block, kind)),
  ];
}

export function eligibilityWarning(eligibility?: {
  snapshot_transactions?: number | null;
  eligible_transactions?: number | null;
} | null): string | null {
  const snapshot = eligibility?.snapshot_transactions;
  const eligible = eligibility?.eligible_transactions;
  if (snapshot == null || eligible == null || snapshot <= 0) return null;
  if (eligible / snapshot >= 0.5) return null;
  const percent = ((eligible / snapshot) * 100).toFixed(1);
  return `Only ${eligible.toLocaleString()} of ${snapshot.toLocaleString()} snapshot transactions (${percent}%) are eligible. This comparison uses that eligible subset, not the whole mempool.`;
}

export function dependencyControls(input: {
  graphLoaded: boolean;
  graphError: string | null;
  reliable: boolean | null;
  limitation: string | null;
  running: boolean;
  indexStatus?: string | null;
  indexReason?: string | null;
}): { enabled: boolean; reason: string | null } {
  if (input.running) return { enabled: false, reason: null };
  if (input.graphError) return { enabled: false, reason: input.graphError };
  if (!input.graphLoaded) {
    if (input.indexStatus === "failed" || input.indexStatus === "unavailable") {
      return {
        enabled: false,
        reason: input.indexReason || "The provider mempool index is not available. Dependency coverage is still loading.",
      };
    }
    return { enabled: false, reason: "Dependency coverage is still loading." };
  }
  if (input.reliable !== true) {
    return { enabled: false, reason: input.limitation || "Dependency data is incomplete." };
  }
  return { enabled: true, reason: null };
}

export type DashboardMode = "live" | "dataset" | "simulation" | "sipa";

export const HISTORICAL_DATASET_NAME = "Historical Bitcoin Transaction Log (2021)";
export const SIPA_DATASET_NAME = "Sipa mempool cluster dump (2026-02-15)";

export type DatasetChoice = "historical" | "sipa";

export function datasetChoiceCopy(choice: DatasetChoice): {
  displayName: string;
  sourceType: string;
  description: string;
  limitation: string;
} {
  if (choice === "sipa") {
    return {
      displayName: SIPA_DATASET_NAME,
      sourceType: "public mempool cluster dump",
      description: "The first snapshot in the 2026-02-15 public cluster dump from bitcoin.sipa.be. Fees and weights come from that file.",
      limitation: "Transaction IDs and a complete conflict list are unavailable in the decoded dump. A passing prototype validation does not establish Bitcoin consensus validity and does not prove that no conflicts exist.",
    };
  }
  return {
    displayName: HISTORICAL_DATASET_NAME,
    sourceType: "historical log",
    description: "The imported 2021 Bitcoin memory-pool transaction log. Provenance, saved results, and validation stay as they are.",
    limitation: "Historical Dataset Pool — Not Live Mempool Data and Not Necessarily One Historical Snapshot",
  };
}

export function resultMatchesDataset(
  block: { snapshot_id?: string | null; dataset_id?: string | null; dataset_fingerprint?: string | null } | null | undefined,
  snapshot: { snapshot_id?: string | null; dataset?: { dataset_id?: string | null; fingerprint?: string | null } | null } | null | undefined,
): boolean {
  if (!snapshot?.snapshot_id || !block) return false;
  if (block.snapshot_id && block.snapshot_id !== snapshot.snapshot_id) return false;
  const datasetId = snapshot.dataset?.dataset_id;
  if (block.dataset_id && datasetId && block.dataset_id !== datasetId) return false;
  const fingerprint = snapshot.dataset?.fingerprint;
  if (block.dataset_fingerprint && fingerprint && block.dataset_fingerprint !== fingerprint) return false;
  return true;
}

export function toolbarMode(input: { datasetOpen: boolean; simulationOpen: boolean }): DashboardMode {
  if (input.datasetOpen) return "dataset";
  if (input.simulationOpen) return "simulation";
  return "live";
}

export type FreezeAction = "freeze_live" | "load_dataset" | "reuse_dataset" | "generate_simulation";

/** Freeze follows the selected mode and does not capture a different source. */
export function freezeAction(mode: DashboardMode, datasetReady: boolean): FreezeAction {
  if (mode === "dataset") return datasetReady ? "reuse_dataset" : "load_dataset";
  if (mode === "simulation") return "generate_simulation";
  return "freeze_live";
}

export const BUILD_ALL_KINDS = ["miner", "dependency_ml", "dependency_fee"] as const;
export type BuildAllKind = (typeof BUILD_ALL_KINDS)[number];

export function buildersToRun(input: {
  hasSnapshot: boolean;
  dependencyReady: boolean;
  builtForSnapshot: Partial<Record<BuildAllKind, boolean>>;
  inFlight: boolean;
}): { status: "need_snapshot" | "busy" | "ready"; kinds: BuildAllKind[] } {
  if (!input.hasSnapshot) return { status: "need_snapshot", kinds: [] };
  if (input.inFlight) return { status: "busy", kinds: [] };
  const wanted: BuildAllKind[] = input.dependencyReady
    ? ["miner", "dependency_ml", "dependency_fee"]
    : ["miner"];
  return { status: "ready", kinds: wanted.filter((kind) => !input.builtForSnapshot[kind]) };
}

export function exactSolverBlocked(dataSource?: string | null, scope?: string | null): string | null {
  if (dataSource === "historical_dataset" && scope === "full_historical_dataset_pool") {
    return "The exact solver is not run on the full historical pool.";
  }
  return null;
}

export function graphMatchesView(input: {
  view: DashboardMode;
  snapshotId?: string | null;
  snapshotSource?: string | null;
  graphId?: string | null;
  graphSource?: string | null;
}): boolean {
  if (!input.snapshotId || !input.graphId || input.snapshotId !== input.graphId) return false;
  if (input.graphSource && input.snapshotSource && input.graphSource !== input.snapshotSource) return false;
  if (input.view === "dataset") return input.snapshotSource === "historical_dataset";
  if (input.view === "sipa") return input.snapshotSource === "sipa_mempool_dump";
  if (input.view === "simulation") return input.snapshotSource === "synthetic";
  return input.snapshotSource === "live_mempool" || input.snapshotSource == null || input.snapshotSource === "live";
}

export function cachePresentation(input: {
  state?: "current" | "stale" | "missing" | "running" | "failed" | null;
  savedAt?: string | null;
  staleReasons?: string[];
  failedError?: string | null;
  runningBuilder?: string | null;
}): { headline: string; detail: string } {
  if (input.state === "running") {
    return {
      headline: "Recomputing",
      detail: input.runningBuilder ? `Running ${input.runningBuilder}.` : "Running the three builders.",
    };
  }
  if (input.state === "missing") {
    return {
      headline: "No saved run",
      detail: "No saved three-builder comparison is available. Recompute Results runs Miner, AI, and ancestor fee-rate on this snapshot.",
    };
  }
  if (input.state === "stale") {
    const why = (input.staleReasons || []).join("; ") || "the saved inputs no longer match";
    return {
      headline: "Saved results are stale",
      detail: `The saved comparison is not current because ${why}. The figures below are the previous run.`,
    };
  }
  if (input.state === "failed") {
    return {
      headline: "Recomputation failed",
      detail: input.failedError || "The last attempt failed. The previous saved comparison is unchanged.",
    };
  }
  return {
    headline: "Cached historical result",
    detail: input.savedAt ? `Saved ${input.savedAt}.` : "Loaded from the saved comparison.",
  };
}

export function resultBelongs(block: { snapshot_id?: string | null } | undefined, snapshotId: string | null | undefined): boolean {
  if (!snapshotId) return false;
  return Boolean(block && (!block.snapshot_id || block.snapshot_id === snapshotId));
}
