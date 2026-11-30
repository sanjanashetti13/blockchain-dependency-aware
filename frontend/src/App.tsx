import { useEffect, useState, type ReactNode } from "react";
import {
  cancelLiveMempool,
  compareBlocks,
  continueLiveMempool,
  getComparisonHistory,
  getProjectDatasets,
  liveMempoolProgress,
  startLiveMempool,
  stopLiveMempool,
  type CardMetrics,
  type ComparisonHistoryRun,
  type KnapsackDiagnostics,
  type LiveFeedProgress,
  type ProjectDataset,
} from "./api";

type BlockResult = {
  name?: string;
  status?: string;
  error?: string | null;
  tx_count?: number | null;
  total_size?: number | null;
  fill_pct?: number | null;
  capacity_limit?: number | null;
  capacity_unit?: string | null;
  duration_seconds?: number | null;
  total_fee_satoshis?: number | null;
  valid_fee_satoshis?: number | null;
  fee_is_valid_revenue?: boolean;
  validation?: { status?: string | null } | null;
  card_metrics?: CardMetrics | null;
  knapsack?: KnapsackDiagnostics | null;
  local_search?: {
    evaluated?: number | null;
    unique_evaluated?: number | null;
    accepted?: number | null;
    generated?: number | null;
    invalid?: number | null;
    rejected_not_strictly_better?: number | null;
    stop_reason?: string | null;
    skipped_fee_not_higher?: number | null;
    skipped_capacity?: number | null;
    skipped_dependency?: number | null;
    skipped_conflict?: number | null;
    search_seconds?: number | null;
    proposals_attempted?: number | null;
    proposals_rejected_before_evaluation?: number | null;
    initial_incumbent_fee_satoshis?: number | null;
    fee_source?: string | null;
    fee_source_note?: string | null;
    incumbent_builder?: string | null;
    incumbent_builder_version?: string | null;
    ml_status?: {
      model_loaded?: boolean | null;
      inference_executed?: boolean | null;
      ranking_applied?: boolean | null;
      status?: string | null;
      model_version?: string | null;
      fallback_reason?: string | null;
    } | null;
  } | null;
  prototype_validation?: { label?: string | null; status?: string | null } | null;
  bitcoin_consensus_validation?: string | null;
  eligibility?: {
    rejected_capacity?: number;
    rejected_conflict?: number;
    remaining_unselected_eligible?: number;
    termination_reason?: string;
  } | null;
  validation_errors?: string[];
};

type CompareMeta = {
  snapshot_id?: string;
  captured_at?: string;
  original_transactions?: number | null;
  eligible_transactions?: number | null;
  capacity_limit?: number | null;
  capacity_unit?: string | null;
  dependency_coverage?: {
    unresolved_parent_references?: number | null;
    transactions_with_unresolved_or_partial_parents?: number | null;
    known_dependency_edges?: number | null;
    dependency_closure_coverage_percent?: number | null;
  } | null;
  set_diffs?: {
    shared_all_three?: number | null;
    only_strict?: number | null;
    only_knapsack?: number | null;
    only_improved_ai?: number | null;
  } | null;
};

function formatCount(value: number | null | undefined): string {
  if (value == null || Number.isNaN(value)) return "N/A";
  return value.toLocaleString("en-US");
}

function formatSeconds(value: number | null | undefined): string {
  if (value == null || Number.isNaN(value)) return "N/A";
  return `${value.toFixed(2)} s`;
}

function formatPct(value: number | null | undefined, signed = false): string {
  if (value == null || Number.isNaN(value)) return "N/A";
  const prefix = signed && value > 0 ? "+" : "";
  return `${prefix}${value.toLocaleString("en-US", { maximumFractionDigits: 2 })}%`;
}

function formatRate(value: number | null | undefined): string {
  if (value == null || Number.isNaN(value)) return "N/A";
  return `${value.toLocaleString("en-US", { maximumFractionDigits: 4 })} sat/vB`;
}

function formatSigned(value: number | null | undefined, suffix = ""): string {
  if (value == null || Number.isNaN(value)) return "N/A";
  return `${value > 0 ? "+" : ""}${value.toLocaleString("en-US", { maximumFractionDigits: 2 })}${suffix}`;
}

function validatedFee(block: BlockResult | null): number | null {
  if (!block?.fee_is_valid_revenue || block.valid_fee_satoshis == null) return null;
  return block.valid_fee_satoshis;
}

function shownFee(block: BlockResult | null): string {
  const fee = validatedFee(block);
  if (fee == null) return "N/A";
  return `${formatCount(fee)} sats`;
}

function yesNo(value: boolean | null | undefined): string {
  if (value == null) return "N/A";
  return value ? "Yes" : "No";
}

function countOrZero(value: number | null | undefined): string {
  if (value == null || Number.isNaN(value)) return "N/A";
  return formatCount(value);
}

function Metric({ label, value, emphasize = false }: { label: string; value: string; emphasize?: boolean }) {
  return (
    <div>
      <dt className="text-xs text-slate-500">{label}</dt>
      <dd className={`figure mt-0.5 ${emphasize ? "text-base font-semibold text-slate-950" : "text-sm font-medium text-slate-900"}`}>
        {value}
      </dd>
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <details className="mt-3 rounded-md border border-slate-200 bg-slate-50 px-3 py-2">
      <summary className="cursor-pointer text-sm font-medium text-slate-800">{title}</summary>
      <dl className="mt-2 grid gap-2 text-xs sm:grid-cols-2">{children}</dl>
    </details>
  );
}

function utilizationOf(block: BlockResult): number | null {
  const stats = block.card_metrics;
  if (stats?.utilization_percent != null) return stats.utilization_percent;
  if (block.fill_pct != null) return block.fill_pct;
  if (block.total_size != null && block.capacity_limit != null && block.capacity_limit > 0) {
    return (100 * block.total_size) / block.capacity_limit;
  }
  return null;
}

function remainingOf(block: BlockResult): number | null {
  const stats = block.card_metrics;
  if (stats?.remaining_virtual_size != null) return stats.remaining_virtual_size;
  if (block.capacity_limit != null && block.total_size != null) return block.capacity_limit - block.total_size;
  return null;
}

function BlockCard({
  title,
  detail,
  block,
  variant,
  meta,
  baseline,
  highlightBest,
}: {
  title: string;
  detail: string;
  block: BlockResult | null;
  variant: "strict" | "knapsack" | "ai";
  meta: CompareMeta | null;
  baseline?: BlockResult | null;
  highlightBest: boolean;
}) {
  return (
    <section className={`flex h-full flex-col rounded-xl border bg-white p-4 shadow-sm ${highlightBest ? "border-emerald-500 ring-1 ring-emerald-200" : "border-slate-200"}`}>
      <div className="flex items-start justify-between gap-2">
        <h2 className="text-base font-semibold text-slate-950">{title}</h2>
        {highlightBest ? <span className="rounded bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-800">Highest fee</span> : null}
      </div>
      <p className="mt-1 text-xs leading-5 text-slate-600">{detail}</p>
      {!block ? (
        <p className="mt-4 text-sm text-slate-500">Not built yet.</p>
      ) : (
        <CardBody block={block} variant={variant} meta={meta} baseline={baseline} emphasizeFee={highlightBest} />
      )}
      <p className="mt-auto pt-3 text-[11px] text-slate-500">Prototype validation is not Bitcoin consensus validation.</p>
      {block?.error ? <p className="mt-2 text-sm text-red-800">{block.error}</p> : null}
      {block?.validation_errors?.length ? <p className="mt-2 text-sm text-red-800">{block.validation_errors.join(" ")}</p> : null}
    </section>
  );
}

function CardBody({
  block,
  variant,
  meta,
  baseline,
  emphasizeFee,
}: {
  block: BlockResult;
  variant: "strict" | "knapsack" | "ai";
  meta: CompareMeta | null;
  baseline?: BlockResult | null;
  emphasizeFee: boolean;
}) {
  const stats = block.card_metrics;
  const search = block.local_search;
  const knapsack = block.knapsack;
  const versus = stats?.versus_strict;
  const unit = stats?.capacity_unit || block.capacity_unit || "vB";
  const baselineFee = validatedFee(baseline ?? null);
  const fee = validatedFee(block);
  const feeDelta =
    variant !== "strict" && versus?.fee_difference_satoshis == null && baselineFee != null && fee != null
      ? { absolute: fee - baselineFee, percent: baselineFee === 0 ? null : (100 * (fee - baselineFee)) / baselineFee }
      : { absolute: versus?.fee_difference_satoshis ?? null, percent: versus?.fee_difference_percent ?? null };

  const uniqueCount =
    variant === "strict"
      ? meta?.set_diffs?.only_strict
      : variant === "knapsack"
        ? versus?.only_knapsack ?? meta?.set_diffs?.only_knapsack
        : versus?.only_ai ?? meta?.set_diffs?.only_improved_ai;
  const sharedCount =
    variant === "strict"
      ? meta?.set_diffs?.shared_all_three
      : versus?.shared ?? null;

  const rejectedMoves =
    search == null
      ? null
      : (search.invalid ?? 0) +
        (search.rejected_not_strictly_better ?? search.skipped_fee_not_higher ?? 0) +
        (search.proposals_rejected_before_evaluation ?? 0);

  return (
    <>
      <dl className="mt-4 grid gap-3 sm:grid-cols-2">
        <Metric
          label="Prototype validation"
          value={(block.prototype_validation?.label || String(stats?.validation_status || block.validation?.status || "N/A")).toUpperCase()}
        />
        <Metric label="Total validated fee" value={shownFee(block)} emphasize={emphasizeFee} />
        <Metric label="Transactions selected" value={formatCount(stats?.selected_transactions ?? block.tx_count)} emphasize />
        <Metric label="Virtual size" value={`${formatCount(stats?.total_virtual_size ?? block.total_size)} ${unit}`} />
        <Metric label="Block capacity" value={`${formatCount(stats?.capacity_limit ?? block.capacity_limit ?? meta?.capacity_limit)} ${unit}`} />
        <Metric label="Remaining capacity" value={`${formatCount(remainingOf(block))} ${unit}`} />
        <Metric label="Block utilization" value={formatPct(utilizationOf(block))} />
        <Metric label="Construction runtime" value={formatSeconds(stats?.duration_seconds ?? block.duration_seconds)} />
        <Metric label="Average fee per transaction" value={stats?.average_fee_per_selected_transaction_satoshis == null ? "N/A" : `${formatCount(stats.average_fee_per_selected_transaction_satoshis)} sats`} />
        <Metric label="Aggregate fee rate" value={formatRate(stats?.aggregate_fee_rate_sat_per_vb)} />
        {variant !== "strict" ? (
          <Metric label="Fee vs Strict" value={`${formatSigned(feeDelta.absolute, " sats")} (${formatPct(feeDelta.percent, true)})`} />
        ) : null}
      </dl>

      <Section title="Fee Efficiency">
        <Metric label="Median individual fee rate" value={formatRate(stats?.individual_fee_rate_median_sat_per_vb)} />
        <Metric label="Maximum individual fee rate" value={formatRate(stats?.individual_fee_rate_max_sat_per_vb)} />
        <Metric label="Minimum individual fee rate" value={formatRate(stats?.individual_fee_rate_min_sat_per_vb)} />
        <Metric label="Top 10% fee contribution" value={stats?.top_fee_transactions_satoshis == null ? "N/A" : `${formatCount(stats.top_fee_transactions_satoshis)} sats`} />
        <Metric label="Top 10% fee share" value={formatPct(stats?.top_fee_transactions_percent)} />
      </Section>

      <Section title="Block Composition and Dependency Integrity">
        <Metric label="Shared transactions" value={countOrZero(sharedCount)} />
        <Metric label="Transactions unique to this algorithm" value={countOrZero(uniqueCount)} />
        <Metric label="Parent-child dependency coverage" value={formatPct(meta?.dependency_coverage?.dependency_closure_coverage_percent)} />
        <Metric label="Known parent relationships" value={countOrZero(stats?.known_parent_relationships ?? meta?.dependency_coverage?.known_dependency_edges)} />
        <Metric label="Parents / children in block" value={stats?.parent_child_supported === false ? "N/A" : `${countOrZero(stats?.transactions_with_parent_in_block)} / ${countOrZero(stats?.transactions_with_child_in_block)}`} />
        <Metric label="Unresolved parents" value={countOrZero(stats?.unresolved_ancestor_transactions ?? meta?.dependency_coverage?.transactions_with_unresolved_or_partial_parents)} />
        <Metric label="Dependency violations" value={countOrZero(stats?.parent_ordering_violations)} />
        <Metric label="Conflict violations" value={countOrZero(stats?.conflict_violations)} />
      </Section>

      {variant === "strict" ? (
        <Section title="Algorithm Diagnostics">
          <Metric label="Policy" value="Individual fee-rate with ancestor closure" />
          <Metric label="Capacity rejections" value={countOrZero(block.eligibility?.rejected_capacity)} />
          <Metric label="Conflict rejections" value={countOrZero(block.eligibility?.rejected_conflict)} />
          <Metric label="Remaining eligible unselected" value={countOrZero(block.eligibility?.remaining_unselected_eligible)} />
          <Metric label="Termination" value={block.eligibility?.termination_reason || "N/A"} />
        </Section>
      ) : null}

      {variant === "knapsack" ? (
        <Section title="Algorithm Diagnostics">
          <Metric label="Algorithm" value={knapsack?.algorithm || "dependency_aware_knapsack"} />
          <Metric label="Version" value={knapsack?.algorithm_version || "N/A"} />
          <Metric label="Exact or heuristic" value={knapsack?.exact ? `Exact (${knapsack.exactness || "exact"})` : knapsack?.exactness || "heuristic"} />
          <Metric label="Strategy" value={knapsack?.strategy || "N/A"} />
          <Metric label="Packages generated" value={countOrZero(knapsack?.packages_generated)} />
          <Metric label="Packages evaluated" value={countOrZero(knapsack?.packages_evaluated)} />
          <Metric label="Packages selected" value={countOrZero(knapsack?.packages_selected)} />
          <Metric label="Capacity rejections" value={countOrZero(knapsack?.packages_rejected_capacity)} />
          <Metric label="Conflict rejections" value={countOrZero(knapsack?.packages_rejected_conflict)} />
          <Metric label="Optimization runtime" value={formatSeconds(knapsack?.optimization_seconds)} />
        </Section>
      ) : null}

      {variant === "ai" ? (
        <Section title="Algorithm Diagnostics">
          <Metric label="Model loaded" value={yesNo(search?.ml_status?.model_loaded)} />
          <Metric label="Inference executed" value={yesNo(search?.ml_status?.inference_executed)} />
          <Metric label="XGBoost ranking applied" value={yesNo(search?.ml_status?.ranking_applied)} />
          <Metric label="Model version" value={search?.ml_status?.model_version || "N/A"} />
          <Metric label="Fee source" value={search?.fee_source || "N/A"} />
          <Metric label="Incumbent" value={search?.incumbent_builder_version || search?.incumbent_builder || "N/A"} />
          <Metric label="Initial incumbent fee" value={search?.initial_incumbent_fee_satoshis == null ? "N/A" : `${formatCount(search.initial_incumbent_fee_satoshis)} sats`} />
          <Metric label="Final validated fee" value={shownFee(block)} />
          <Metric label="Candidate proposals" value={countOrZero(search?.proposals_attempted ?? search?.generated)} />
          <Metric label="Candidates evaluated" value={countOrZero(search?.unique_evaluated ?? search?.evaluated)} />
          <Metric label="Accepted moves" value={countOrZero(search?.accepted)} />
          <Metric label="Rejected moves" value={countOrZero(rejectedMoves)} />
          <Metric label="Search runtime" value={formatSeconds(search?.search_seconds)} />
          <Metric label="Search stop reason" value={search?.stop_reason || "N/A"} />
          {search?.fee_source_note ? <p className="sm:col-span-2 text-slate-500">{search.fee_source_note}</p> : null}
        </Section>
      ) : null}
    </>
  );
}

function ComparisonSummary({
  meta,
  strict,
  knapsack,
  ai,
  capacityLimit,
}: {
  meta: CompareMeta | null;
  strict: BlockResult | null;
  knapsack: BlockResult | null;
  ai: BlockResult | null;
  capacityLimit: number | null;
}) {
  const fees = [
    { name: "Strict Fee-Rate", fee: validatedFee(strict) },
    { name: "Dependency-Aware Knapsack", fee: validatedFee(knapsack) },
    { name: "Improved Dependency-Aware AI", fee: validatedFee(ai) },
  ];
  const available = fees.filter((row) => row.fee != null) as { name: string; fee: number }[];
  const best = available.length ? available.reduce((a, b) => (b.fee > a.fee ? b : a)) : null;
  const strictFee = validatedFee(strict);
  const knapFee = validatedFee(knapsack);
  const aiFee = validatedFee(ai);
  const knapDelta = strictFee != null && knapFee != null ? knapFee - strictFee : null;
  const knapPct = strictFee != null && knapFee != null && strictFee !== 0 ? (100 * (knapFee - strictFee)) / strictFee : null;
  const aiDelta = strictFee != null && aiFee != null ? aiFee - strictFee : null;
  const aiPct = strictFee != null && aiFee != null && strictFee !== 0 ? (100 * (aiFee - strictFee)) / strictFee : null;

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <h2 className="text-sm font-semibold text-slate-950">Comparison summary</h2>
      <dl className="mt-3 grid gap-3 text-sm sm:grid-cols-2 lg:grid-cols-3">
        <Metric label="Active dataset" value="Live Bitcoin Mempool" />
        <Metric label="Snapshot timestamp" value={meta?.captured_at || "N/A"} />
        <Metric label="Snapshot transactions" value={formatCount(meta?.original_transactions)} />
        <Metric label="Eligible transactions" value={formatCount(meta?.eligible_transactions)} />
        <Metric label="Block capacity" value={`${formatCount(capacityLimit ?? meta?.capacity_limit)} vB`} />
        <Metric
          label="Best validated fee"
          value={best ? `${formatCount(best.fee)} sats (${best.name})` : "N/A"}
          emphasize
        />
        <Metric label="Knapsack vs Strict" value={`${formatSigned(knapDelta, " sats")} (${formatPct(knapPct, true)})`} />
        <Metric label="Improved AI vs Strict" value={`${formatSigned(aiDelta, " sats")} (${formatPct(aiPct, true)})`} />
      </dl>
      {!best || available.filter((row) => row.fee === best.fee).length > 1 ? (
        <p className="mt-2 text-xs text-slate-500">No single winner is declared when fees tie or validated fees are unavailable.</p>
      ) : null}
    </section>
  );
}

const BUILDER_COLORS = {
  strict: "#334155",
  knapsack: "#0369a1",
  ai: "#047857",
} as const;

type ChartBar = {
  key: "strict" | "knapsack" | "ai";
  label: string;
  value: number | null;
  color: string;
};

function formatChartValue(value: number, kind: "int" | "float" | "pct" | "signed"): string {
  if (kind === "pct") return `${value.toFixed(2)}%`;
  if (kind === "signed") return `${value > 0 ? "+" : ""}${value.toLocaleString("en-US", { maximumFractionDigits: 0 })}`;
  if (kind === "float") return value.toLocaleString("en-US", { maximumFractionDigits: 3 });
  return value.toLocaleString("en-US", { maximumFractionDigits: 0 });
}

function GroupedBarChart({
  title,
  unit,
  bars,
  format = "int",
  note,
}: {
  title: string;
  unit: string;
  bars: ChartBar[];
  format?: "int" | "float" | "pct";
  note?: string;
}) {
  const width = 420;
  const height = 210;
  const plotTop = 28;
  const plotBottom = 160;
  const plotHeight = plotBottom - plotTop;
  const values = bars.map((bar) => bar.value).filter((value): value is number => value != null);
  const max = values.length ? Math.max(...values, 0) : 0;
  const span = max > 0 ? max : 1;
  return (
    <figure className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <figcaption className="text-sm font-semibold text-slate-950">{title}</figcaption>
      <p className="mt-0.5 text-[11px] text-slate-500">{unit}</p>
      <svg viewBox={`0 0 ${width} ${height}`} className="mt-2 w-full" role="img" aria-label={title}>
        <line x1="48" y1={plotBottom} x2="400" y2={plotBottom} stroke="#cbd5e1" strokeWidth="1" />
        {bars.map((bar, index) => {
          const x = 70 + index * 110;
          const value = bar.value;
          const available = value != null;
          const h = available ? (Math.max(value, 0) / span) * plotHeight : 0;
          const y = plotBottom - h;
          return (
            <g key={bar.key}>
              <rect x={x} y={y} width="56" height={Math.max(h, available ? 1 : 0)} fill={available ? bar.color : "#e2e8f0"} />
              <text x={x + 28} y={y - 6} textAnchor="middle" fill="#0f172a" fontSize="10" className="figure">
                {available ? formatChartValue(value, format) : "N/A"}
              </text>
              <text x={x + 28} y={plotBottom + 18} textAnchor="middle" fill="#64748b" fontSize="11">
                {bar.label}
              </text>
            </g>
          );
        })}
      </svg>
      {note ? <p className="mt-1 text-[11px] text-slate-500">{note}</p> : null}
    </figure>
  );
}

function SignedBarChart({
  title,
  unit,
  bars,
  note,
}: {
  title: string;
  unit: string;
  bars: ChartBar[];
  note?: string;
}) {
  const width = 420;
  const height = 210;
  const mid = 110;
  const maxAbs = Math.max(1, ...bars.map((bar) => (bar.value == null ? 0 : Math.abs(bar.value))));
  return (
    <figure className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <figcaption className="text-sm font-semibold text-slate-950">{title}</figcaption>
      <p className="mt-0.5 text-[11px] text-slate-500">{unit}</p>
      <svg viewBox={`0 0 ${width} ${height}`} className="mt-2 w-full" role="img" aria-label={title}>
        <line x1="48" y1={mid} x2="400" y2={mid} stroke="#94a3b8" strokeWidth="1" />
        {bars.map((bar, index) => {
          const x = 110 + index * 130;
          if (bar.value == null) {
            return (
              <g key={bar.key}>
                <text x={x + 28} y={mid - 8} textAnchor="middle" fill="#94a3b8" fontSize="10">N/A</text>
                <text x={x + 28} y={mid + 28} textAnchor="middle" fill="#64748b" fontSize="11">{bar.label}</text>
              </g>
            );
          }
          const h = (Math.abs(bar.value) / maxAbs) * 70;
          const y = bar.value >= 0 ? mid - h : mid;
          return (
            <g key={bar.key}>
              <rect x={x} y={y} width="56" height={Math.max(h, 1)} fill={bar.color} />
              <text x={x + 28} y={bar.value >= 0 ? y - 6 : y + h + 12} textAnchor="middle" fill="#0f172a" fontSize="10" className="figure">
                {formatChartValue(bar.value, "signed")}
              </text>
              <text x={x + 28} y={mid + 40} textAnchor="middle" fill="#64748b" fontSize="11">{bar.label}</text>
            </g>
          );
        })}
      </svg>
      {note ? <p className="mt-1 text-[11px] text-slate-500">{note}</p> : null}
    </figure>
  );
}

function CompositionChart({
  title,
  parts,
  note,
}: {
  title: string;
  parts: { label: string; value: number | null; color: string }[];
  note?: string;
}) {
  const known = parts.filter((part) => part.value != null && part.value >= 0) as { label: string; value: number; color: string }[];
  const total = known.reduce((sum, part) => sum + part.value, 0);
  let cursor = 48;
  return (
    <figure className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:col-span-2">
      <figcaption className="text-sm font-semibold text-slate-950">{title}</figcaption>
      <p className="mt-0.5 text-[11px] text-slate-500">Transaction-set partition on the same freeze (counts)</p>
      <svg viewBox="0 0 640 120" className="mt-3 w-full" role="img" aria-label={title}>
        <rect x="48" y="28" width="544" height="28" fill="#f1f5f9" rx="4" />
        {total <= 0
          ? <text x="320" y="48" textAnchor="middle" fill="#94a3b8" fontSize="12">Unavailable</text>
          : known.map((part) => {
              const width = Math.max(2, (part.value / total) * 544);
              const x = cursor;
              cursor += width;
              return (
                <g key={part.label}>
                  <rect x={x} y="28" width={width} height="28" fill={part.color} />
                </g>
              );
            })}
      </svg>
      <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-700">
        {parts.map((part) => (
          <li key={part.label} className="flex items-center gap-2">
            <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: part.color }} />
            <span>{part.label}: {part.value == null ? "N/A" : formatCount(part.value)}</span>
          </li>
        ))}
      </ul>
      {note ? <p className="mt-2 text-[11px] text-slate-500">{note}</p> : null}
    </figure>
  );
}

function HistoryFeeChart({ runs }: { runs: ComparisonHistoryRun[] }) {
  const rows = [...runs].slice(0, 8).reverse().filter((run) =>
    run.strict_validated_fee_satoshis != null || run.ai_validated_fee_satoshis != null || run.knapsack_validated_fee_satoshis != null
  );
  if (rows.length < 2) return null;
  const width = 640;
  const height = 220;
  const left = 56;
  const right = 620;
  const top = 24;
  const bottom = 170;
  const fees = rows.flatMap((run) => [
    run.strict_validated_fee_satoshis,
    run.knapsack_validated_fee_satoshis,
    run.ai_validated_fee_satoshis,
  ]).filter((value): value is number => value != null);
  const min = Math.min(...fees);
  const max = Math.max(...fees);
  const span = max - min || 1;
  const xAt = (index: number) => left + (rows.length === 1 ? 0 : (index / (rows.length - 1)) * (right - left));
  const yAt = (value: number) => bottom - ((value - min) / span) * (bottom - top);
  const series = [
    { key: "strict", color: BUILDER_COLORS.strict, label: "Strict", pick: (run: ComparisonHistoryRun) => run.strict_validated_fee_satoshis },
    { key: "knapsack", color: BUILDER_COLORS.knapsack, label: "Knapsack", pick: (run: ComparisonHistoryRun) => run.knapsack_validated_fee_satoshis },
    { key: "ai", color: BUILDER_COLORS.ai, label: "AI", pick: (run: ComparisonHistoryRun) => run.ai_validated_fee_satoshis },
  ];
  return (
    <figure className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm sm:col-span-2">
      <figcaption className="text-sm font-semibold text-slate-950">Validated fee across recent freezes</figcaption>
      <p className="mt-0.5 text-[11px] text-slate-500">Sats · each point is a separate snapshot; do not treat this as one controlled experiment</p>
      <svg viewBox={`0 0 ${width} ${height}`} className="mt-2 w-full" role="img" aria-label="Validated fee across recent freezes">
        <line x1={left} y1={bottom} x2={right} y2={bottom} stroke="#cbd5e1" />
        <line x1={left} y1={top} x2={left} y2={bottom} stroke="#cbd5e1" />
        {series.map((line) => {
          const points = rows
            .map((run, index) => {
              const value = line.pick(run);
              return value == null ? null : `${xAt(index)},${yAt(value)}`;
            })
            .filter((point): point is string => point != null);
          if (points.length < 2) return null;
          return <polyline key={line.key} fill="none" stroke={line.color} strokeWidth="2" points={points.join(" ")} />;
        })}
        {series.map((line) =>
          rows.map((run, index) => {
            const value = line.pick(run);
            if (value == null) return null;
            return <circle key={`${line.key}-${index}`} cx={xAt(index)} cy={yAt(value)} r="3" fill={line.color} />;
          })
        )}
      </svg>
      <ul className="mt-1 flex flex-wrap gap-4 text-xs text-slate-700">
        {series.map((line) => (
          <li key={line.key} className="flex items-center gap-2">
            <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: line.color }} />
            {line.label}
          </li>
        ))}
      </ul>
    </figure>
  );
}

function ResultCharts({
  strict,
  knapsack,
  ai,
  meta,
  history,
}: {
  strict: BlockResult | null;
  knapsack: BlockResult | null;
  ai: BlockResult | null;
  meta: CompareMeta | null;
  history: ComparisonHistoryRun[];
}) {
  const strictFee = validatedFee(strict);
  const knapFee = validatedFee(knapsack);
  const aiFee = validatedFee(ai);
  const feeBars: ChartBar[] = [
    { key: "strict", label: "Strict", value: strictFee, color: BUILDER_COLORS.strict },
    { key: "knapsack", label: "Knapsack", value: knapFee, color: BUILDER_COLORS.knapsack },
    { key: "ai", label: "AI", value: aiFee, color: BUILDER_COLORS.ai },
  ];
  const deltaBars: ChartBar[] = [
    {
      key: "knapsack",
      label: "Knapsack",
      value: strictFee != null && knapFee != null ? knapFee - strictFee : null,
      color: BUILDER_COLORS.knapsack,
    },
    {
      key: "ai",
      label: "AI",
      value: strictFee != null && aiFee != null ? aiFee - strictFee : null,
      color: BUILDER_COLORS.ai,
    },
  ];
  const txBars: ChartBar[] = [
    { key: "strict", label: "Strict", value: strict?.card_metrics?.selected_transactions ?? strict?.tx_count ?? null, color: BUILDER_COLORS.strict },
    { key: "knapsack", label: "Knapsack", value: knapsack?.card_metrics?.selected_transactions ?? knapsack?.tx_count ?? null, color: BUILDER_COLORS.knapsack },
    { key: "ai", label: "AI", value: ai?.card_metrics?.selected_transactions ?? ai?.tx_count ?? null, color: BUILDER_COLORS.ai },
  ];
  const utilBars: ChartBar[] = [
    { key: "strict", label: "Strict", value: strict ? utilizationOf(strict) : null, color: BUILDER_COLORS.strict },
    { key: "knapsack", label: "Knapsack", value: knapsack ? utilizationOf(knapsack) : null, color: BUILDER_COLORS.knapsack },
    { key: "ai", label: "AI", value: ai ? utilizationOf(ai) : null, color: BUILDER_COLORS.ai },
  ];
  const rateBars: ChartBar[] = [
    { key: "strict", label: "Strict", value: strict?.card_metrics?.aggregate_fee_rate_sat_per_vb ?? null, color: BUILDER_COLORS.strict },
    { key: "knapsack", label: "Knapsack", value: knapsack?.card_metrics?.aggregate_fee_rate_sat_per_vb ?? null, color: BUILDER_COLORS.knapsack },
    { key: "ai", label: "AI", value: ai?.card_metrics?.aggregate_fee_rate_sat_per_vb ?? null, color: BUILDER_COLORS.ai },
  ];
  const runtimeBars: ChartBar[] = [
    { key: "strict", label: "Strict", value: strict?.card_metrics?.duration_seconds ?? strict?.duration_seconds ?? null, color: BUILDER_COLORS.strict },
    { key: "knapsack", label: "Knapsack", value: knapsack?.card_metrics?.duration_seconds ?? knapsack?.duration_seconds ?? null, color: BUILDER_COLORS.knapsack },
    { key: "ai", label: "AI", value: ai?.card_metrics?.duration_seconds ?? ai?.duration_seconds ?? null, color: BUILDER_COLORS.ai },
  ];
  return (
    <section className="space-y-3">
      <div>
        <h2 className="text-sm font-semibold text-slate-950">Research comparison charts</h2>
        <p className="mt-1 text-xs text-slate-600">
          Charts use prototype-validated metrics from the same frozen live snapshot.
          Missing values are shown as N/A and are not drawn as zero.
        </p>
      </div>
      <div className="grid gap-4 sm:grid-cols-2">
        <GroupedBarChart
          title="Validated fee revenue"
          unit="satoshis"
          bars={feeBars}
          note={meta?.snapshot_id ? `Snapshot ${meta.snapshot_id}` : undefined}
        />
        <SignedBarChart
          title="Fee difference versus Strict Fee-Rate"
          unit="satoshis (positive = above Strict)"
          bars={deltaBars}
          note="Knapsack and AI are compared only against Strict on this freeze."
        />
        <GroupedBarChart title="Transactions selected" unit="count" bars={txBars} />
        <GroupedBarChart title="Block capacity utilization" unit="percent" bars={utilBars} format="pct" />
        <GroupedBarChart title="Aggregate fee rate" unit="sat/vB" bars={rateBars} format="float" />
        <GroupedBarChart title="Construction runtime" unit="seconds" bars={runtimeBars} format="float" />
        <CompositionChart
          title="Transaction-set overlap"
          parts={[
            { label: "Shared by all three", value: meta?.set_diffs?.shared_all_three ?? null, color: "#0f766e" },
            { label: "Only Strict", value: meta?.set_diffs?.only_strict ?? null, color: BUILDER_COLORS.strict },
            { label: "Only Knapsack", value: meta?.set_diffs?.only_knapsack ?? null, color: BUILDER_COLORS.knapsack },
            { label: "Only AI", value: meta?.set_diffs?.only_improved_ai ?? null, color: BUILDER_COLORS.ai },
          ]}
          note="Useful for discussing selection disagreement in the paper; not a fee ranking."
        />
        <HistoryFeeChart runs={history} />
      </div>
    </section>
  );
}

function HistoryTable({ runs }: { runs: ComparisonHistoryRun[] }) {
  if (runs.length === 0) return null;
  return (
    <details className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      <summary className="cursor-pointer text-sm font-semibold text-slate-950">Recent comparison history</summary>
      <p className="mt-1 text-xs text-slate-500">Each row is one freeze. Do not mix fees across snapshots.</p>
      <div className="mt-3 overflow-auto">
        <table className="w-full text-left text-xs">
          <thead className="text-slate-500">
            <tr>
              <th className="py-1 pr-3">When</th>
              <th className="py-1 pr-3">Strict</th>
              <th className="py-1 pr-3">Knapsack</th>
              <th className="py-1 pr-3">AI</th>
              <th className="py-1">AI − Strict</th>
            </tr>
          </thead>
          <tbody>
            {runs.slice(0, 8).map((run) => (
              <tr key={run.run_id || `${run.snapshot_id}-${run.created_at}`} className="border-t border-slate-100 text-slate-800">
                <td className="py-1 pr-3">{run.created_at || "N/A"}</td>
                <td className="py-1 pr-3 figure">{formatCount(run.strict_validated_fee_satoshis)}</td>
                <td className="py-1 pr-3 figure">{formatCount(run.knapsack_validated_fee_satoshis)}</td>
                <td className="py-1 pr-3 figure">{formatCount(run.ai_validated_fee_satoshis)}</td>
                <td className="py-1 figure">{formatSigned(run.fee_difference_satoshis)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

export default function App() {
  const [datasets, setDatasets] = useState<ProjectDataset[]>([]);
  const [listError, setListError] = useState<string | null>(null);
  const [runError, setRunError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [loadedCount, setLoadedCount] = useState<number | null>(null);
  const [loadedNote, setLoadedNote] = useState<string | null>(null);
  const [strict, setStrict] = useState<BlockResult | null>(null);
  const [knapsack, setKnapsack] = useState<BlockResult | null>(null);
  const [ai, setAi] = useState<BlockResult | null>(null);
  const [history, setHistory] = useState<ComparisonHistoryRun[]>([]);
  const [compareMeta, setCompareMeta] = useState<CompareMeta | null>(null);
  const [live, setLive] = useState<LiveFeedProgress | null>(null);

  useEffect(() => {
    getProjectDatasets()
      .then((payload) => setDatasets(payload.datasets))
      .catch((err: Error) => setListError(err.message));
    getComparisonHistory()
      .then((payload) => setHistory(payload.runs))
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    let closed = false;
    let token: number | null = null;
    startLiveMempool()
      .then((row) => {
        token = row.token ?? null;
        if (!closed) setLive(row);
      })
      .catch((err: Error) => {
        if (!closed) setRunError(err.message);
      });
    const timer = window.setInterval(() => {
      liveMempoolProgress()
        .then((row) => {
          if (!closed) setLive(row);
        })
        .catch((err: Error) => {
          if (!closed) setRunError(err.message);
        });
    }, 1000);
    return () => {
      closed = true;
      window.clearInterval(timer);
      if (token != null) void cancelLiveMempool(token).catch(() => undefined);
    };
  }, []);

  const liveDataset = datasets.find((item) => item.id === "live_esplora") ?? datasets[0] ?? null;
  const paused = Boolean(live && live.state !== "loading" && ((live.loaded ?? 0) > 0 || (live.provider_count ?? 0) > 0));
  const feeRows = [
    { key: "strict" as const, fee: validatedFee(strict) },
    { key: "knapsack" as const, fee: validatedFee(knapsack) },
    { key: "ai" as const, fee: validatedFee(ai) },
  ];
  const bestFee = (() => {
    const values = feeRows.map((row) => row.fee).filter((value): value is number => value != null);
    return values.length ? Math.max(...values) : null;
  })();
  const uniqueBestKey =
    bestFee == null
      ? null
      : feeRows.filter((row) => row.fee === bestFee).length === 1
        ? feeRows.find((row) => row.fee === bestFee)?.key ?? null
        : null;

  async function continueLive() {
    setRunError(null);
    try {
      setLive(await continueLiveMempool());
    } catch (err) {
      setRunError(err instanceof Error ? err.message : String(err));
    }
  }

  async function build() {
    if (!liveDataset?.can_build || busy) return;
    setBusy(true);
    setRunError(null);
    setLoadedNote(null);
    setStrict(null);
    setKnapsack(null);
    setAi(null);
    setCompareMeta(null);
    try {
      if (live?.state !== "stopped") {
        const snapshot = await stopLiveMempool();
        setLoadedCount(snapshot.dataset?.loaded_transactions ?? snapshot.count ?? null);
        setLoadedNote(snapshot.warning ?? null);
      } else {
        setLoadedCount(live?.loaded ?? loadedCount);
      }
      const compared = await compareBlocks();
      setStrict(compared.strict_fee_rate);
      setKnapsack(compared.dependency_aware_knapsack);
      setAi(compared.improved_ai);
      if (compared.history) setHistory(compared.history);
      setCompareMeta({
        snapshot_id: compared.snapshot_id,
        captured_at: compared.captured_at,
        original_transactions: compared.candidate_set.eligible_transactions != null ? compared.candidate_set.original_transactions : compared.candidate_set.original_transactions,
        eligible_transactions: compared.candidate_set.eligible_transactions,
        capacity_limit: compared.capacity_limit ?? null,
        capacity_unit: compared.capacity_unit ?? "vB",
        dependency_coverage: compared.dependency_coverage ?? null,
        set_diffs: compared.transaction_set_differences ?? null,
      });
    } catch (err) {
      setRunError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="min-h-screen bg-slate-100 text-slate-900">
      <header className="border-b border-slate-200 bg-slate-950 px-6 py-5 text-white">
        <p className="text-lg font-semibold tracking-tight">BLOCKChaiN</p>
        <p className="mt-1 max-w-3xl text-sm text-slate-300">
          Live Bitcoin mempool comparison of Strict Fee-Rate, Dependency-Aware Knapsack, and Improved Dependency-Aware AI on one frozen snapshot.
        </p>
      </header>

      <main className="mx-auto grid max-w-7xl gap-6 px-4 py-6 lg:grid-cols-[300px_minmax(0,1fr)]">
        <aside className="space-y-4">
          <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
            <h1 className="text-sm font-semibold text-slate-950">Live Bitcoin Mempool</h1>
            <p className="mt-2 text-xs leading-5 text-slate-600">
              {liveDataset?.reason || "Fetching the current Blockstream Esplora mempool."}
            </p>
            {listError ? <p className="mt-3 text-sm text-red-800">{listError}</p> : null}
            <dl className="mt-4 grid gap-2 text-sm">
              <Metric label="Feed state" value={live?.state || "starting"} />
              <Metric label="Loaded transactions" value={formatCount(live?.loaded)} />
              <Metric label="Provider listing" value={formatCount(live?.provider_count)} />
            </dl>
            {live?.note ? <p className="mt-3 text-xs text-amber-800">{live.note}</p> : null}
            {live?.error ? <p className="mt-3 text-sm text-red-800">{live.error}</p> : null}
            {paused ? (
              <div className="mt-4 grid grid-cols-1 gap-2">
                <button type="button" disabled={busy} onClick={() => void continueLive()} className="rounded-md border border-slate-900 px-3 py-2 text-sm font-medium text-slate-950 disabled:opacity-50">
                  Continue collecting
                </button>
                <button type="button" disabled={busy} onClick={() => void build()} className="rounded-md bg-sky-700 px-3 py-2 text-sm font-medium text-white disabled:opacity-50">
                  {busy ? "Building…" : "Freeze and compare"}
                </button>
              </div>
            ) : (
              <button type="button" disabled={!liveDataset?.can_build || busy} onClick={() => void build()} className="mt-4 w-full rounded-md bg-sky-700 px-3 py-2 text-sm font-medium text-white disabled:opacity-50">
                {busy ? "Building three blocks…" : "Stop and compare"}
              </button>
            )}
            {runError ? <p className="mt-3 text-sm text-red-800">{runError}</p> : null}
            {loadedNote ? <p className="mt-3 text-xs text-slate-600">{loadedNote}</p> : null}
            {loadedCount != null ? <p className="mt-2 text-xs text-slate-500">Last freeze: {loadedCount.toLocaleString("en-US")} transactions.</p> : null}
          </section>
        </aside>

        <div className="space-y-4">
          {(strict || knapsack || ai) ? (
            <ComparisonSummary
              meta={compareMeta}
              strict={strict}
              knapsack={knapsack}
              ai={ai}
              capacityLimit={compareMeta?.capacity_limit ?? strict?.capacity_limit ?? null}
            />
          ) : (
            <section className="rounded-xl border border-dashed border-slate-300 bg-white/70 p-4 text-sm text-slate-600">
              Collect live mempool transactions, then freeze one snapshot. All three algorithms run on that exact freeze.
            </section>
          )}

          <div className="grid gap-4 xl:grid-cols-3">
            <BlockCard
              title="Strict Fee-Rate"
              detail="Selects transactions based on individual fee rate while respecting required parent dependencies."
              block={strict}
              variant="strict"
              meta={compareMeta}
              highlightBest={uniqueBestKey === "strict"}
            />
            <BlockCard
              title="Dependency-Aware Knapsack"
              detail="Optimizes transaction package selection using dependency closure while respecting block capacity."
              block={knapsack}
              variant="knapsack"
              meta={compareMeta}
              baseline={strict}
              highlightBest={uniqueBestKey === "knapsack"}
            />
            <BlockCard
              title="Improved Dependency-Aware AI"
              detail="Uses dependency-aware block construction, local search and optional XGBoost candidate ranking to improve validated fee revenue. Seeded from the better of ancestor fee-rate and Strict; XGBoost reorders candidates and is not credited unless ranking produces an accepted improving move."
              block={ai}
              variant="ai"
              meta={compareMeta}
              baseline={strict}
              highlightBest={uniqueBestKey === "ai"}
            />
          </div>

          {(strict || knapsack || ai) ? (
            <ResultCharts
              strict={strict}
              knapsack={knapsack}
              ai={ai}
              meta={compareMeta}
              history={history}
            />
          ) : null}

          <HistoryTable runs={history} />
        </div>
      </main>
    </div>
  );
}
