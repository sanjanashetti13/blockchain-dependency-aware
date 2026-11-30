import type { ScaleRecord } from "./performanceView";

export type LiveTx = {
  txid: string;
  fee?: number | null;
  fee_rate?: number | null;
  fee_rate_basis?: string | null;
  size?: number | null;
  vsize_vb?: number | null;
  weight?: number | null;
  value?: number | null;
  found_at?: string;
  rank_score?: number | null;
  predicted_waittime?: number | null;
  final_score?: number | null;
};

export type MempoolStats = {
  count?: number;
  vsize?: number;
  total_fee?: number;
  rolling_count?: number;
  ws_connected?: boolean;
  generation?: number;
  bootstrap_complete?: boolean;
  last_added?: number;
  max_pool?: number;
  ingest_live?: boolean;
  ingest_age_seconds?: number | null;
  filling?: boolean;
};

export type BlockPayload = {
  name: string;
  status?: string;
  error?: string | null;
  snapshot_id?: string;
  dataset_id?: string | null;
  dataset_fingerprint?: string | null;
  dataset_name?: string | null;
  captured_at?: string;
  tx_count: number | null;
  total_size: number | null;
  fill_pct: number | null;
  capacity_limit?: number;
  capacity_unit?: string;
  duration_seconds?: number | null;
  miner_incentive?: number | null;
  fee_rate_sum?: number | null;
  fee_rate_sum_label?: string;
  total_fee_satoshis?: number | null;
  raw_fee_satoshis?: number | null;
  valid_fee_satoshis?: number | null;
  fee_is_valid_revenue?: boolean;
  total_fee_reliable?: boolean;
  avg_latency?: number;
  avg_fee_rate?: number;
  preview: LiveTx[];
  preview_truncated?: boolean;
  txids?: string[];
  cached?: boolean;
  result_origin?: "cached" | "computed" | null;
  result_saved_at?: string | null;
  result_stale?: boolean;
  warnings?: string[];
  seed_source?: string;
  decisions?: { txid: string; outcome: string; reason: string; detail?: string | null }[];
  validation?: {
    status?: string;
    label?: string;
    consensus_validation?: boolean;
    order_violations?: unknown[] | null;
    conflicts?: unknown[] | null;
  } | null;
  policy?: string | null;
  optimal?: boolean;
  exactness?: string | null;
  decomposition?: {
    method?: string | null;
    width?: number | null;
    minimum_width_proven?: boolean;
    nice_bags?: number | null;
  } | null;
  runtime?: {
    graph_seconds?: number | null;
    coverage_seconds?: number | null;
    normalization_seconds?: number | null;
    selection_seconds?: number | null;
    score_seconds?: number | null;
    validation_seconds?: number | null;
    decomposition_seconds?: number | null;
    dp_seconds?: number | null;
    total_seconds?: number | null;
    state_count?: number | null;
    peak_traced_bytes?: number | null;
    graph_reused?: boolean;
  } | null;
  full_dataset?: boolean;
  dataset_run_status?: string | null;
  dataset_run?: {
    dataset_rows_available?: number | null;
    rows_examined?: number | null;
    transactions_excluded?: number | null;
    exclusion_reasons?: Record<string, number> | null;
    exclusion_note?: string | null;
    transactions_selected?: number | null;
    full_dataset?: boolean;
    dataset_scope?: string | null;
    snapshot_id?: string | null;
    capacity_limit?: number | null;
    capacity_unit?: string | null;
  } | null;
  card_metrics?: CardMetrics | null;
  knapsack?: KnapsackDiagnostics | null;
  eligibility?: {
    snapshot_transactions?: number;
    eligible_transactions?: number;
    excluded_transactions?: number;
    exclusion_reasons?: Record<string, number>;
    selected_transactions?: number;
    rejected_conflict?: number;
    rejected_capacity?: number;
    rejected_cycle?: number;
    remaining_unselected_eligible?: number;
    termination_reason?: string;
    note?: string;
  } | null;
  repair?: {
    accepted?: number;
    rejected?: number;
    stopped_reason?: string | null;
  } | null;
};

export type KnapsackDiagnostics = {
  algorithm?: string | null;
  algorithm_version?: string | null;
  exact?: boolean | null;
  exactness?: string | null;
  strategy?: string | null;
  packages_generated?: number | null;
  packages_evaluated?: number | null;
  packages_selected?: number | null;
  packages_rejected_capacity?: number | null;
  packages_rejected_dependency?: number | null;
  packages_rejected_conflict?: number | null;
  packages_rejected_overlap?: number | null;
  unresolved_parents?: number | null;
  residual_exact_attempted?: boolean | null;
  residual_exact_applied?: boolean | null;
  search_limit_reached?: boolean | null;
  alternate_greedy_considered?: string | null;
  optimization_seconds?: number | null;
};

export type FrozenSnapshot = {
  ok?: boolean;
  active: boolean;
  snapshot_id: string | null;
  count: number;
  frozen_at: string | null;
  capacity_limit?: number;
  capacity_unit?: string;
  capacity_note?: string | null;
  warning?: string | null;
  data_source?: "live_mempool" | "synthetic" | "historical_dataset" | string;
  synthetic_note?: string | null;
  dataset?: {
    dataset_name?: string | null;
    authors?: string | null;
    source_url?: string | null;
    source_file?: string | null;
    label?: string | null;
    source_note?: string | null;
    imported_transactions?: number | null;
    database_row_count?: number | null;
    manifest_imported_transactions?: number | null;
    loaded_transactions?: number | null;
    full_dataset?: boolean | null;
    load_limit?: number | null;
    scope?: string | null;
    selection_method?: string | null;
    entry_time_min?: string | null;
    entry_time_max?: string | null;
    unavailable_input_lists?: number | null;
    confirmed_external_parent_refs?: number | null;
    unresolved_parent_refs?: number | null;
    fee_rejected?: number | null;
    duplicate_txhash?: number | null;
    snapshot_reconstruction?: string | null;
    complete_inputs?: number | null;
    partial_inputs?: number | null;
    unavailable_inputs?: number | null;
    unresolved_references?: number | null;
    eligible_transactions?: number | null;
    dataset_id?: string | null;
    display_name?: string | null;
    fingerprint?: string | null;
    source_type?: string | null;
    description?: string | null;
    seed?: number | null;
    snapshot_time_utc?: string | null;
    edge_count?: number | null;
    conflicts_in_dump?: number | null;
    parsed_transactions?: number | null;
    transaction_count?: number | null;
    capacity_vb?: number | null;
    conflict_count?: number | null;
    real_bitcoin_snapshot?: boolean | null;
    real_network_throughput?: boolean | null;
  } | null;
  synthetic?: {
    seed?: number;
    transaction_count?: number;
    edge_count?: number;
    conflict_count?: number;
    capacity_vb?: number;
    structure?: string | null;
    dataset_id?: string | null;
    dependency_visibility?: number | null;
    kept_visible?: number | null;
    unresolved_parents?: number | null;
    unavailable_bodies?: number | null;
    lookup_failures?: number | null;
    confirmed_external_parents?: number | null;
    label?: string | null;
  } | null;
  provider_mempool_index?: {
    status?: string | null;
    reason?: string | null;
    count?: number | null;
    note?: string | null;
    lag_seconds?: number | null;
    duration_seconds?: number | null;
    http_status?: number | null;
    confirmation_lookups?: {
      checked?: number | null;
      confirmed?: number | null;
      unconfirmed?: number | null;
      inconclusive?: number | null;
      skipped?: number | null;
      pending_after?: number | null;
      resolved_from_cache?: number | null;
      stopped_reason?: string | null;
      parents_considered?: number | null;
    } | null;
    input_enrichment?: {
      considered?: number | null;
      checked?: number | null;
      updated?: number | null;
      failed?: number | null;
      skipped?: number | null;
      stopped_reason?: string | null;
    } | null;
  } | null;
  transactions: LiveTx[];
  displayed_count?: number;
  truncated?: boolean;
  builds: Partial<Record<"miner" | "ai" | "optimize" | "dependency_fee" | "dependency_ml" | "pathwidth_exact" | "hybrid_repair", BlockPayload>>;
  result_cache?: {
    state?: "current" | "stale" | "missing" | null;
    saved_at?: string | null;
    stale_reasons?: string[];
    snapshot_id?: string | null;
    provenance?: string | null;
    complete?: boolean;
    failed_attempt?: { error?: string | null; builder?: string | null; at?: string | null } | null;
    dataset_fingerprint?: { sha256?: string | null } | null;
  } | null;
};

export type SnapshotSummary = {
  snapshot_id: string;
  captured_at: string;
  count: number;
  capacity_limit: number;
  capacity_unit: string;
  active: boolean;
  data_source?: string;
  builders: Record<string, string | undefined>;
};

export type ConstructionStatus = {
  control: "stopped" | "paused" | "pausing" | "running" | "stopping";
  interval_seconds: number;
  cycle_active: boolean;
  current_stage: string | null;
  idle_reason: string | null;
  latest_cycle_id: string | null;
  latest_status: string | null;
  latest_finished_at: string | null;
  last_success_at: string | null;
  last_success_cycle_id: string | null;
  worker_alive: boolean;
  history_limit: number;
  block_limit: number;
  latest_snapshot_id?: string | null;
  latest_snapshot_at?: string | null;
  active_snapshot?: {
    snapshot_id: string;
    snapshot_timestamp: string;
    transaction_count: number;
    status: string;
    capacity_limit?: number | null;
    capacity_unit?: string | null;
    dependency_status?: string | null;
    schema_status?: string | null;
  } | null;
  active_cycle?: {
    cycle_id: string;
    started_at: string;
    elapsed_seconds: number;
    current_stage: string | null;
    stages: StageRecord[];
    snapshot?: ConstructionStatus["active_snapshot"];
  } | null;
};

export type StageRecord = {
  name: string;
  status: string;
  started_at: string | null;
  finished_at: string | null;
  duration_seconds: number | null;
  error: string | null;
};

export type CandidateResult = {
  name: string;
  role: string;
  status: string;
  error: string | null;
  cycle_id: string;
  snapshot_at: string;
  tx_count: number | null;
  total_size: number | null;
  capacity_limit: number;
  capacity_unit: string;
  fill_pct: number | null;
  duration_seconds: number | null;
  fee_rate_sum: number | null;
  fee_rate_sum_label: string;
  fee_rate_unit: string | null;
  total_fee_satoshis: number | null;
  total_fee_reliable: boolean;
  total_fee_label: string | null;
  mean_predicted_wait_seconds: number | null;
  txids: string[];
  selected_transaction_ids?: string[];
  selected_transaction_count?: number | null;
  runtime_ms?: number | null;
  used_capacity?: number | null;
  warnings?: string[];
};

export type ExplorerRow = {
  txid: string;
  fee_rate: number | null;
  fee_rate_unit: string;
  fee_satoshis: number | null;
  size: number | null;
  size_unit: string;
  rank_score: number | null;
  predicted_wait_seconds: number | null;
  in_miner: boolean;
  in_ai: boolean;
  in_optimized: boolean;
  dependency_status?: string;
  parents?: { txid?: string; role: string }[];
};

export type ComparisonCycle = {
  cycle_id: string;
  status: string;
  started_at: string;
  finished_at: string;
  snapshot_id?: string;
  snapshot_at: string;
  snapshot?: {
    snapshot_id: string | null;
    snapshot_timestamp: string;
    transaction_count: number;
    rows_used: number;
    data_source?: string;
    capacity_limit?: number;
    capacity_unit?: string;
    schema?: { status?: string; missing_critical?: string[]; fee_missing?: number | null };
    dependency?: { status?: string; reason?: string };
    status: string;
    frozen?: boolean;
  };
  duration_seconds: number;
  stage_duration_sum_seconds?: number;
  unassigned_seconds?: number;
  duration_note?: string;
  snapshot_count: number;
  capacity: {
    column: string;
    unit: string;
    limit: number;
    fee_rate_normalized_to_sat_per_vb: boolean;
    note: string;
  };
  coverage: {
    source: string;
    complete_network_mempool: boolean;
    stale_transaction_policy: string;
    network_mempool_count: number | null;
    rows_captured: number;
    rows_excluded_as_invalid: number;
    rows_in_snapshot: number;
    local_pool_exceeds_network_count?: boolean;
    confirmed_or_dropped_evidence?: string;
  };
  policy: {
    ai: string;
    optimized: string;
    differs_from_streamlit: boolean;
    streamlit_note: string;
    capacity_shrink: boolean;
  };
  stages: StageRecord[];
  errors: { stage: string; message: string }[];
  candidates: {
    miner?: CandidateResult;
    ai?: CandidateResult;
    optimized?: CandidateResult;
  };
  comparison: {
    miner_ai_jaccard: number | null;
    miner_optimized_jaccard: number | null;
    ai_optimized_jaccard: number | null;
    shared_all_three: number | null;
    added_by_optimization: number | null;
    removed_by_optimization: number | null;
    jaccard_empty_sets?: string;
  };
  explorer: ExplorerRow[];
};

export type LiveView = {
  showing: ComparisonCycle | null;
  showing_is_stale: boolean;
  latest_cycle: ComparisonCycle | null;
  last_success_at: string | null;
  last_success_cycle_id: string | null;
};

export type HistoryRow = {
  cycle_id: string;
  started_at: string;
  finished_at: string;
  duration_seconds: number;
  status: string;
  snapshot_count: number;
  snapshot_at: string;
  snapshot_id?: string | null;
  capacity_unit: string;
  capacity_limit: number;
  builder_status?: Record<string, string | undefined>;
};

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (body.detail != null) detail = JSON.stringify(body.detail);
      else if (body.message) detail = String(body.message);
      else detail = JSON.stringify(body);
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const getMempool = () =>
  api<{ transactions: LiveTx[]; stats: MempoolStats; frozen_count: number }>("/api/mempool?limit=200");

export const freezeSnapshot = () => api<FrozenSnapshot>("/api/freeze", { method: "POST" });

export const createSyntheticSnapshot = (body: {
  n?: number;
  seed?: number;
  capacity_vb?: number;
  max_depth?: number;
  fanout?: number;
  independent_fraction?: number;
  conflict_rate?: number;
  structure?: string;
  dependency_visibility?: number;
  missing_parent_rate?: number;
  unavailable_body_rate?: number;
  lookup_failure_rate?: number;
  confirmed_external_rate?: number;
} = {}) =>
  api<FrozenSnapshot>("/api/snapshots/synthetic", {
    method: "POST",
    body: JSON.stringify(body),
  });

export type DatasetStatus = {
  imported: boolean;
  dataset_name?: string | null;
  authors?: string | null;
  source_url?: string | null;
  source_file?: string | null;
  label?: string | null;
  source_note?: string | null;
  engine?: string | null;
  table?: string | null;
  database_row_count?: number | null;
  manifest_imported_transactions?: number | null;
  imported_transactions?: number | null;
  duplicate_txhash?: number | null;
  skipped_rows?: number | null;
  fee_rejected?: number | null;
  entry_time_min?: string | null;
  entry_time_max?: string | null;
  snapshot_reconstruction?: string | null;
  detail?: string | null;
};

export const getDatasetStatus = () => api<DatasetStatus>("/api/dataset");

export const createSipaSnapshot = () =>
  api<FrozenSnapshot>("/api/snapshots/sipa", { method: "POST", body: JSON.stringify({}) });

export const activateSnapshot = (snapshotId: string) =>
  api<FrozenSnapshot>(`/api/snapshots/${snapshotId}/activate`, { method: "POST" });

export const createDatasetSnapshot = (body: { entire?: boolean; limit?: number } = { entire: true }) =>
  api<FrozenSnapshot>("/api/snapshots/dataset", {
    method: "POST",
    body: JSON.stringify(body),
  });

export const clearFreeze = () => api<{ ok: boolean; active: boolean }>("/api/freeze/clear", { method: "POST" });

export const getFrozen = () => api<FrozenSnapshot>("/api/frozen");

export const getSnapshots = () => api<{ snapshots: SnapshotSummary[]; limit: number }>("/api/snapshots");

export const getSnapshot = (snapshotId: string) => api<FrozenSnapshot>(`/api/snapshots/${snapshotId}`);

export const recomputeResults = () =>
  api<FrozenSnapshot>("/api/blocks/recompute", { method: "POST", body: JSON.stringify({}) });

export const getRecomputeStatus = () =>
  api<{ state: string; builder: string | null; error: string | null; saved_at: string | null }>("/api/blocks/recompute");

export const compareBlocks = () =>
  api<ComparisonResult>("/api/blocks/compare", {
    method: "POST",
    body: JSON.stringify({ block_size_bytes: 1_000_000 }),
  });

export const getComparisonHistory = () =>
  api<{ runs: ComparisonHistoryRun[]; note?: string }>("/api/blocks/comparisons");

export type ComparisonResult = {
  snapshot_id: string;
  captured_at?: string;
  capacity_limit: number;
  capacity_unit?: string;
  consensus_validation: boolean;
  bitcoin_consensus_validation?: string;
  candidate_kind?: string;
  xgboost_status: string;
  xgboost_reason: string;
  ml_status?: {
    model_loaded?: boolean;
    inference_executed?: boolean;
    ranking_applied?: boolean;
    status?: string;
    fallback_reason?: string | null;
    model_version?: string | null;
    guidance_error?: string | null;
    note?: string;
  } | null;
  dependency_coverage?: {
    snapshot_transactions?: number | null;
    eligible_transactions?: number | null;
    transactions_with_complete_parent_information?: number | null;
    transactions_with_unresolved_or_partial_parents?: number | null;
    transactions_with_unavailable_inputs?: number | null;
    transactions_excluded_incomplete_dependency_information?: number | null;
    known_dependency_edges?: number | null;
    unresolved_parent_references?: number | null;
    dependency_closure_coverage_percent?: number | null;
    limitation?: string | null;
    missing_parent_policy?: string | null;
  } | null;
  graph_seconds: number;
  candidate_preparation_seconds?: number | null;
  candidate_set: {
    original_transactions: number;
    eligible_transactions: number;
    excluded_by_reason: Record<string, number>;
    limitation?: string | null;
    note: string;
  };
  strict_fee_rate: BlockPayload;
  dependency_aware_knapsack: BlockPayload;
  ancestor_fee_rate: BlockPayload;
  improved_ai: BlockPayload;
  pairwise?: {
    knapsack_versus_strict?: CardMetrics["versus_strict"];
    improved_ai_versus_strict?: CardMetrics["versus_strict"];
    improved_ai_versus_knapsack?: CardMetrics["versus_strict"];
  };
  transaction_set_differences?: {
    shared_all_three?: number | null;
    shared_all_three_fee_satoshis?: number | null;
    only_strict?: number | null;
    only_knapsack?: number | null;
    only_improved_ai?: number | null;
    strict_and_knapsack_not_ai?: number | null;
    strict_and_ai_not_knapsack?: number | null;
    knapsack_and_ai_not_strict?: number | null;
    union?: number | null;
  };
  primary_comparison?: PrimaryComparison;
  history?: ComparisonHistoryRun[];
};

export type ComparisonHistoryRun = {
  run_id?: string;
  created_at?: string;
  snapshot_id?: string;
  xgboost_status?: string | null;
  model_version?: string | null;
  strict_builder_version?: string | null;
  ai_builder_version?: string | null;
  strict_validated_fee_satoshis?: number | null;
  knapsack_validated_fee_satoshis?: number | null;
  ai_validated_fee_satoshis?: number | null;
  fee_difference_satoshis?: number | null;
  fee_difference_percent?: number | null;
  knapsack_versus_strict_satoshis?: number | null;
  strict_transaction_count?: number | null;
  knapsack_transaction_count?: number | null;
  ai_transaction_count?: number | null;
  strict_virtual_size?: number | null;
  ai_virtual_size?: number | null;
  strict_validation?: string | null;
  knapsack_validation?: string | null;
  ai_validation?: string | null;
  strict_seconds?: number | null;
  ai_seconds?: number | null;
  candidates_evaluated?: number | null;
  candidates_generated?: number | null;
  accepted_moves?: number | null;
  search_outcome?: string | null;
  same_block?: boolean | null;
};

export type PrimaryComparison = {
  algorithms: string[];
  strict_validated_fee_satoshis: number | null;
  ai_validated_fee_satoshis: number | null;
  fee_difference_satoshis: number | null;
  fee_difference_percent: number | null;
  strict_fee_per_virtual_byte: number | null;
  ai_fee_per_virtual_byte: number | null;
  fee_difference_per_extra_second: number | null;
  fee_per_extra_second_note: string;
  strict_transaction_count: number | null;
  ai_transaction_count: number | null;
  transaction_count_difference: number | null;
  virtual_size_difference: number | null;
  capacity_limit: number | null;
  strict_remaining_virtual_size: number | null;
  ai_remaining_virtual_size: number | null;
  strict_utilization_percent: number | null;
  ai_utilization_percent: number | null;
  eligible_transactions: number | null;
  strict_selection_ratio_percent: number | null;
  ai_selection_ratio_percent: number | null;
  selection_ratio_note: string;
  overlap: {
    shared: number;
    only_strict: number;
    only_ai: number;
    union: number;
    overlap_percent: number | null;
    jaccard: number | null;
    same_block: boolean;
  };
  search_outcome: string;
  runtime: Record<string, number | string | null>;
  conflict_note: string;
  consensus_validation: boolean;
};

export type CardMetrics = {
  selected_transactions?: number | null;
  duplicate_transaction_ids?: number | null;
  validated_fee_satoshis?: number | null;
  total_virtual_size?: number | null;
  capacity_limit?: number | null;
  capacity_unit?: string | null;
  remaining_virtual_size?: number | null;
  utilization_percent?: number | null;
  duration_seconds?: number | null;
  snapshot_transactions?: number | null;
  eligible_transactions?: number | null;
  excluded_from_snapshot?: number | null;
  eligible_not_selected?: number | null;
  selection_ratio_percent?: number | null;
  unresolved_dependency_exclusions?: number | null;
  complete_metadata_transactions?: number | null;
  selected_rows_missing?: number | null;
  average_fee_per_selected_transaction_satoshis?: number | null;
  aggregate_fee_rate_sat_per_vb?: number | null;
  individual_fee_rate_median_sat_per_vb?: number | null;
  individual_fee_rate_min_sat_per_vb?: number | null;
  individual_fee_rate_max_sat_per_vb?: number | null;
  individual_fee_rate_count?: number | null;
  top_fee_transactions_count?: number | null;
  top_fee_transactions_satoshis?: number | null;
  top_fee_transactions_percent?: number | null;
  top_fee_rule?: string;
  average_virtual_size?: number | null;
  min_virtual_size?: number | null;
  max_virtual_size?: number | null;
  below_size_threshold_count?: number | null;
  size_threshold_note?: string;
  packages_selected?: number | null;
  average_package_size?: number | null;
  average_package_fee_rate_sat_per_vb?: number | null;
  package_note?: string;
  parent_child_supported?: boolean;
  unique_parent_transactions_included?: number | null;
  transactions_with_parent_in_block?: number | null;
  transactions_with_child_in_block?: number | null;
  complete_ancestor_closure?: number | null;
  unresolved_ancestor_transactions?: number | null;
  missing_parent_references?: number | null;
  dependency_order_valid?: boolean | null;
  parent_ordering_violations?: number | null;
  conflict_violations?: number | null;
  known_conflict_groups?: number | null;
  undetermined_dependency_transactions?: number | null;
  verified_dependency_percent?: number | null;
  conflict_coverage_note?: string;
  consensus_validation?: boolean;
  validation_status?: string | null;
  exclusion_reasons?: Record<string, number>;
  unavailable_reasons?: Record<string, string>;
  snapshot_id?: string | null;
  captured_at?: string | null;
  data_source?: string | null;
  considered_transactions?: number | null;
  known_parent_relationships?: number | null;
  in_block_parent_child_edges?: number | null;
  versus_strict?: {
    fee_difference_satoshis?: number | null;
    fee_difference_percent?: number | null;
    transaction_count_difference?: number | null;
    virtual_size_difference?: number | null;
    utilization_difference_points?: number | null;
    shared?: number | null;
    only_strict?: number | null;
    only_ai?: number | null;
    only_knapsack?: number | null;
    only_strict_fee_satoshis?: number | null;
    only_ai_fee_satoshis?: number | null;
    only_knapsack_fee_satoshis?: number | null;
    shared_fee_satoshis?: number | null;
    added_versus_strict?: number | null;
    removed_versus_strict?: number | null;
    jaccard?: number | null;
    similarity_percent?: number | null;
    same_block?: boolean | null;
  };
  versus_knapsack?: {
    fee_difference_satoshis?: number | null;
    fee_difference_percent?: number | null;
    shared?: number | null;
    only_strict?: number | null;
    only_ai?: number | null;
    only_strict_fee_satoshis?: number | null;
    only_ai_fee_satoshis?: number | null;
    shared_fee_satoshis?: number | null;
    similarity_percent?: number | null;
    same_block?: boolean | null;
  };
};

export const buildBlock = (
  kind: "miner" | "ai" | "optimize" | "dependency_fee" | "dependency_ml" | "pathwidth_exact" | "hybrid_repair",
  blockSize: number,
) => {
  const path =
    kind === "dependency_ml"
      ? "ai"
      : kind === "ai"
        ? "legacy-ai"
        : kind === "dependency_fee"
          ? "dependency-fee"
          : kind === "pathwidth_exact"
            ? "pathwidth-exact"
            : kind === "hybrid_repair"
              ? "hybrid-repair"
              : kind;
  return api<BlockPayload>(`/api/blocks/${path}`, {
    method: "POST",
    body: JSON.stringify({ block_size_bytes: blockSize }),
  });
};

export const getSnapshotGraph = (snapshotId: string) => api<import("./GraphPanel").SnapshotGraph>(`/api/snapshots/${snapshotId}/graph`);

export const getExperiments = () => api<{ runs: import("./researchView").ExperimentRun[]; count: number }>("/api/experiments");

export type ModelStatus = {
  active_version: string;
  predictions_are_validated: boolean;
  evaluation_status: string;
  warning: string;
  feature_schema: string[];
  model_role?: string;
  feature_schema_version?: string | null;
  live_horizon_model?: null;
  horizon_task_status?: string;
  v2_available: boolean;
  v2: {
    created_at_utc?: string;
    rows_after_point_in_time_features?: number;
    test_regression?: { mae_seconds?: number; rmse_seconds?: number; baseline_train_median_mae_seconds?: number } | null;
    test_ranking?: { ndcg_at_10?: number | null; fee_rate_baseline_ndcg_at_10?: number | null } | null;
    live_inference_ready?: boolean;
    live_inference_reason?: string;
  } | null;
};

export const getModelStatus = () => api<ModelStatus>("/api/model");

export const getConstructionStatus = () => api<ConstructionStatus>("/api/live/status");

export const startConstruction = (intervalSeconds = 15) =>
  api<ConstructionStatus>("/api/live/start", {
    method: "POST",
    body: JSON.stringify({ interval_seconds: intervalSeconds }),
  });

export const pauseConstruction = () => api<ConstructionStatus>("/api/live/pause", { method: "POST" });

export const resumeConstruction = () => api<ConstructionStatus>("/api/live/resume", { method: "POST" });

export const stopConstruction = () => api<ConstructionStatus>("/api/live/stop", { method: "POST" });

export const runComparisonOnce = () => api<ComparisonCycle>("/api/live/once", { method: "POST" });

export const getLiveView = () => api<LiveView>("/api/live/latest");

export const getCycleHistory = () => api<{ cycles: HistoryRow[]; limit: number }>("/api/live/history");

export const getCycle = (cycleId: string) => api<ComparisonCycle>(`/api/live/cycles/${cycleId}`);

export type ScalabilityCatalog = {
  available: boolean;
  experiment?: string;
  dataset_type?: string;
  dataset_identity?: string;
  source_file?: string;
  capacity_vb?: number;
  plans?: string[];
  seeds?: number[];
  repetitions?: string;
  aggregation?: string;
  sizes_recorded?: number[];
  sizes_not_recorded?: number[];
  selection_seconds?: string;
  peak_memory?: string;
  throughput_definition?: string;
  reason?: string;
  rows?: ScaleRecord[];
};

export const getScalabilityBenchmark = () => api<ScalabilityCatalog>("/api/benchmarks/scalability");

export type ResearchAlgorithmRecord = {
  median_valid_fee_satoshis?: number | null;
  valid_candidates?: number | null;
  seeds?: number | null;
  median_total_seconds?: number | null;
  median_selection_seconds?: number | null;
  median_selection_throughput?: number | null;
  median_end_to_end_throughput?: number | null;
  median_peak_traced_bytes?: number | null;
  median_utilization?: number | null;
  median_average_fee_rate?: number | null;
  median_tx_count?: number | null;
  median_virtual_size?: number | null;
};

export type ResearchFindings = {
  available: boolean;
  dataset_type?: string;
  dataset_note?: string;
  independent_of_dashboard_dataset?: boolean;
  source_rows?: string;
  ablation_source?: string;
  aggregation?: string;
  memory?: string;
  throughput_note?: string;
  completed_cells?: number;
  failed_cells?: number;
  model_version?: string | null;
  ablation_model_version?: string | null;
  capacity_vb?: number | null;
  groups: {
    plan: string;
    n: number;
    seeds?: number | null;
    timing_runs?: number | null;
    algorithms: Partial<Record<"miner" | "ancestor_fee_rate" | "ai_full" | "ai_no_ml", ResearchAlgorithmRecord>>;
    median_full_vs_ancestor_fee_pct?: number | null;
    median_full_vs_no_ml_fee_pct?: number | null;
    median_runtime_ratio_vs_ancestor?: number | null;
    median_throughput_ratio_vs_ancestor?: number | null;
    median_memory_ratio_vs_ancestor?: number | null;
    seeds_rank_improves_fee?: number | null;
    seeds_rank_worsens_fee?: number | null;
    seeds_rank_ties_fee?: number | null;
  }[];
  ablation?: {
    available?: boolean;
    pool_size?: number | null;
    seeds?: number[] | null;
    capacity_vb?: number | null;
    note?: string | null;
    cells?: {
      plan?: string;
      seed?: number;
      full_fee?: number | null;
      no_ml_fee?: number | null;
      ancestor_fee?: number | null;
      full_vs_no_ml_fee_pct?: number | null;
      full_vs_ancestor_fee_pct?: number | null;
    }[];
  };
  not_run?: { plan?: string | null; n?: number | null; reason?: string | null }[];
  answers?: string[];
  tradeoff_report?: string;
  phase2_capacity_note?: string;
  held_out?: {
    available?: boolean;
    reason?: string;
    source?: string;
    experiment?: string;
    capacity_vb?: number | null;
    cells?: number | null;
    plans?: string[];
    sizes?: number[];
    held_out_seeds?: number[];
    model_version?: string | null;
    promote_to_production?: boolean;
    promoted_variant?: string | null;
    dataset_note?: string;
    objective?: string;
    counts_versus_ancestor?: Record<string, { above?: number; below?: number; tie?: number; unavailable?: number }>;
  };
};

export const getResearchFindings = () => api<ResearchFindings>("/api/research/findings");

export type MlRankedSearch = {
  method?: string;
  snapshot_id?: string | null;
  status?: string | null;
  error?: string | null;
  optimal?: boolean;
  exactness?: string | null;
  consensus_validation?: boolean;
  validation_status?: string | null;
  valid_fee_satoshis?: number | null;
  fee_is_valid_revenue?: boolean;
  candidates_generated?: number | null;
  candidates_evaluated?: number | null;
  invalid_moves?: number | null;
  inference_seconds?: number | null;
  total_seconds?: number | null;
  baseline_valid_fee_satoshis?: number | null;
  model_name?: string | null;
  model_version?: string | null;
  model_fingerprint?: string | null;
  fallback?: boolean;
  fallback_reason?: string | null;
  stop_reason?: string | null;
};

export type XgbMoveStudy = {
  available: boolean;
  reason?: string | null;
  synthetic?: boolean;
  fee_advantage_call?: string | null;
  target?: string | null;
  target_units?: string | null;
  target_definition?: string | null;
  xgb_sha256?: string | null;
  forest_sha256?: string | null;
  labels_sha256?: string | null;
  enable_by_default?: boolean;
  feedback_rate?: number | null;
  feedback_rate_reason?: string | null;
  xgboost_versus_fee_rate?: {
    compared?: number;
    improved?: number;
    tied?: number;
    degraded?: number;
    median_relative_fee_change?: number | null;
  } | null;
  random_forest_versus_fee_rate?: {
    compared?: number;
    improved?: number;
    tied?: number;
    degraded?: number;
    median_relative_fee_change?: number | null;
  } | null;
  test_pairwise_accuracy?: { xgboost?: number | null; random_forest?: number | null } | null;
};

export const getXgbMoveRanking = () => api<XgbMoveStudy>("/api/research/xgb-move-ranking");

export type ProjectDataset = {
  id: string;
  name: string;
  file: string;
  present: boolean;
  rows: number | null;
  live?: boolean;
  can_build: boolean;
  reason: string;
};

export const getProjectDatasets = () => api<{ datasets: ProjectDataset[] }>("/api/project-datasets");

export const activateProjectDataset = (datasetId: string) =>
  api<FrozenSnapshot>(`/api/project-datasets/${datasetId}/activate`, { method: "POST", body: "{}" });

export type LiveFeedProgress = {
  state: "idle" | "loading" | "stopped" | "complete" | "error" | string;
  loaded: number;
  target: number;
  provider_count: number;
  snapshot_count?: number;
  note: string | null;
  error: string | null;
  token?: number | null;
  transactions: { txid: string; fee: number | null; vsize: number | null }[];
};

export const startLiveMempool = () => api<LiveFeedProgress>("/api/live-mempool/start", { method: "POST", body: "{}" });

export const liveMempoolProgress = () => api<LiveFeedProgress>("/api/live-mempool/progress");

export const cancelLiveMempool = (token: number) =>
  api<LiveFeedProgress>("/api/live-mempool/cancel", { method: "POST", body: JSON.stringify({ token }) });

export const continueLiveMempool = () =>
  api<LiveFeedProgress>("/api/live-mempool/continue", { method: "POST", body: "{}" });

export const stopLiveMempool = () => api<FrozenSnapshot>("/api/live-mempool/stop", { method: "POST", body: "{}" });

export const getDatasetRun = (dataset: "mempoolscape" | "lifecycle") =>
  api<import("./demoView").DatasetRun>(`/api/demo/run?dataset=${dataset}`);

export const runMlRankedSearch = () => api<MlRankedSearch>("/api/blocks/ml-ranked-search", { method: "POST", body: "{}" });

export function liveSocketUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${window.location.host}/ws/live`;
}
