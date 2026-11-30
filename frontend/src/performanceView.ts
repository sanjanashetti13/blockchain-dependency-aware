import type { CompareBlock } from "./freezeView.ts";

const SATS_PER_BTC = 100_000_000;

export type PerformanceRow = {
  metric: string;
  hint: string;
  group: "primary" | "technical";
  miner: string;
  ancestor: string;
  ai: string;
};

function finite(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function candidateValid(block: CompareBlock | undefined): boolean {
  if (!block) return false;
  if (block.status === "failed" || block.status === "unsupported" || block.status === "incomplete") return false;
  if (block.fee_is_valid_revenue === false || block.status === "invalid_selection" || block.validation?.status === "fail") return false;
  return block.status === "success" || block.validation?.status === "pass" || block.validation?.status === "empty";
}

export function validFeeSats(block: CompareBlock | undefined): number | null {
  if (!candidateValid(block)) return null;
  if (finite(block?.valid_fee_satoshis) != null) return finite(block?.valid_fee_satoshis);
  if (block?.total_fee_reliable !== false && finite(block?.total_fee_satoshis) != null) return finite(block?.total_fee_satoshis);
  return null;
}

export function rawFeeSats(block: CompareBlock | undefined): number | null {
  if (!block) return null;
  if (finite(block.raw_fee_satoshis) != null) return finite(block.raw_fee_satoshis);
  if (finite(block.total_fee_satoshis) != null) return finite(block.total_fee_satoshis);
  return null;
}

export function selectionSeconds(block: CompareBlock | undefined): number | null {
  const value = finite(block?.runtime?.selection_seconds);
  return value != null && value > 0 ? value : null;
}

export function totalSeconds(block: CompareBlock | undefined): number | null {
  const value = finite(block?.runtime?.total_seconds) ?? finite(block?.duration_seconds);
  return value != null && value > 0 ? value : null;
}

/** Transactions selected divided by a positive duration from the same result. */
export function throughput(transactions: number | null | undefined, seconds: number | null): number | null {
  const count = finite(transactions);
  if (count == null || count < 0 || seconds == null || seconds <= 0) return null;
  return count / seconds;
}

export function averageFeeRate(block: CompareBlock | undefined): number | null {
  const fee = validFeeSats(block);
  const size = finite(block?.total_size);
  if (fee == null || size == null || size <= 0) return null;
  return fee / size;
}

export function percentDifference(value: number | null, baseline: number | null): number | null {
  if (value == null || baseline == null || baseline === 0) return null;
  return ((value - baseline) / baseline) * 100;
}

export function ratio(value: number | null, baseline: number | null): number | null {
  if (value == null || baseline == null || baseline === 0) return null;
  return value / baseline;
}

function money(value: number | null, digits: number): string {
  if (value == null) return "N/A";
  return value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

function countText(block: CompareBlock | undefined): string {
  if (!block || block.tx_count == null) return "N/A";
  const suffix = candidateValid(block) ? "" : " (attempted)";
  return `${block.tx_count.toLocaleString("en-US")}${suffix}`;
}

function diagnostics(block: CompareBlock | undefined): string {
  if (!block) return "N/A";
  if (block.status === "failed" || block.status === "unsupported") return block.error || "No candidate was built.";
  const validation = block.validation;
  const status = validation?.status;
  if (status !== "pass" && status !== "fail" && status !== "empty") return "Validation status was not reported.";
  const listed = Array.isArray(validation?.order_violations) ? validation.order_violations : null;
  const missingFromList = listed == null ? null : listed.filter((row) => !!row && typeof row === "object" && (row as { missing?: boolean }).missing === true).length;
  const ordersFromList = listed == null || missingFromList == null ? null : listed.length - missingFromList;
  const orders = finite(validation?.dependency_order_violation_count) ?? ordersFromList;
  const missing = finite(validation?.missing_ancestor_count) ?? missingFromList;
  const conflicts = finite(validation?.conflict_count) ?? (Array.isArray(validation?.conflicts) ? validation.conflicts.length : null);
  const combined = finite(validation?.order_violations_omitted);
  const parts = [
    status === "fail" ? "FAIL" : "PASS",
    orders != null
      ? `${orders} dependency-order violation${orders === 1 ? "" : "s"}`
      : combined != null
        ? `${combined} combined dependency-order records. Order violations and missing ancestors were not stored separately`
        : "Dependency-order violation count: Unavailable",
    missing != null ? `${missing} missing ancestor${missing === 1 ? "" : "s"}` : "Missing-ancestor count: Unavailable",
    conflicts != null ? `${conflicts} known conflict${conflicts === 1 ? "" : "s"}` : "Conflict count: Unavailable",
  ];
  return parts.join(" · ");
}

function cell(block: CompareBlock | undefined, metric: string): string {
  if (!block) return "Not run";
  if (metric === "Candidate validity") return diagnostics(block);
  if (metric === "Valid candidate fee (sats)") return candidateValid(block) ? money(validFeeSats(block), 0) : "N/A";
  if (metric === "Valid candidate fee (BTC)") {
    const sats = validFeeSats(block);
    return sats == null ? "N/A" : money(sats / SATS_PER_BTC, 8);
  }
  if (metric === "Attempted raw fee (sats)") {
    if (candidateValid(block)) return "—";
    const raw = rawFeeSats(block);
    return raw == null ? "N/A" : `${money(raw, 0)} unvalidated`;
  }
  if (metric === "Transactions selected") return countText(block);
  if (metric === "Selected virtual size (vB)") {
    const size = finite(block?.total_size);
    if (size == null) return "N/A";
    return `${money(size, 0)}${candidateValid(block) ? "" : " unvalidated"}`;
  }
  if (metric === "Capacity utilization (%)") {
    const fill = finite(block?.fill_pct);
    if (fill == null) return "N/A";
    const text = fill.toLocaleString("en-US", { minimumFractionDigits: 4, maximumFractionDigits: 4 });
    return `${text}${candidateValid(block) ? "" : " unvalidated"}`;
  }
  if (metric === "Average selected fee rate (sats/vB)") {
    const rate = averageFeeRate(block);
    return rate == null ? "N/A" : rate.toLocaleString("en-US", { maximumFractionDigits: 4 });
  }
  if (metric === "Selection time (s)") {
    const seconds = selectionSeconds(block);
    return seconds == null ? "N/A" : seconds.toLocaleString("en-US", { maximumFractionDigits: 6 });
  }
  if (metric === "Total construction time (s)") {
    const seconds = totalSeconds(block);
    return seconds == null ? "N/A" : seconds.toLocaleString("en-US", { maximumFractionDigits: 6 });
  }
  if (metric === "Selection throughput (tx/s)") {
    const value = throughput(block?.tx_count, selectionSeconds(block));
    return value == null ? "N/A" : value.toLocaleString("en-US", { maximumFractionDigits: 3 });
  }
  return "N/A";
}

const METRICS: { metric: string; hint: string; group: "primary" | "technical" }[] = [
  { metric: "Candidate validity", hint: "Prototype check on this candidate. This is not Bitcoin consensus validation.", group: "primary" },
  { metric: "Valid candidate fee (sats)", hint: "Fee revenue only when the prototype check passed.", group: "primary" },
  { metric: "Attempted raw fee (sats)", hint: "Shown for an invalid candidate only. Unvalidated, and not valid revenue.", group: "primary" },
  { metric: "Transactions selected", hint: "Count of transactions placed in the candidate. A larger count is not a higher fee.", group: "primary" },
  { metric: "Capacity utilization (%)", hint: "Share of the experimental capacity filled. This measures space, not computational scalability.", group: "primary" },
  { metric: "Total construction time (s)", hint: "Total construction time recorded on the same result.", group: "primary" },
  { metric: "Valid candidate fee (BTC)", hint: "The same valid fee divided by 100,000,000.", group: "technical" },
  { metric: "Selected virtual size (vB)", hint: "Virtual size of the selected transactions.", group: "technical" },
  { metric: "Average selected fee rate (sats/vB)", hint: "Valid fee divided by selected virtual size. A fee-density measure.", group: "technical" },
  { metric: "Selection time (s)", hint: "Time spent choosing transactions, when that interval was recorded on this result.", group: "technical" },
  { metric: "Selection throughput (tx/s)", hint: "Transactions selected divided by selection time. N/A when selection time was not recorded.", group: "technical" },
];

export function performanceRows(miner?: CompareBlock, ancestor?: CompareBlock, ai?: CompareBlock): PerformanceRow[] {
  return METRICS.map((item) => ({
    metric: item.metric,
    hint: item.hint,
    group: item.group,
    miner: cell(miner, item.metric),
    ancestor: cell(ancestor, item.metric),
    ai: cell(ai, item.metric),
  }));
}

export function feeInterpretation(ancestor?: CompareBlock, ai?: CompareBlock): {
  feeDifferencePct: number | null;
  runtimeRatio: number | null;
  selectionThroughputRatio: number | null;
  endToEndThroughputRatio: number | null;
  text: string;
} {
  const feeDifferencePct = percentDifference(validFeeSats(ai), validFeeSats(ancestor));
  const runtimeRatio = ratio(totalSeconds(ai), totalSeconds(ancestor));
  const selectionThroughputRatio = ratio(
    throughput(ai?.tx_count, selectionSeconds(ai)),
    throughput(ancestor?.tx_count, selectionSeconds(ancestor)),
  );
  const endToEndThroughputRatio = ratio(
    throughput(ai?.tx_count, totalSeconds(ai)),
    throughput(ancestor?.tx_count, totalSeconds(ancestor)),
  );
  let text = "The fee-revenue difference is N/A because a valid fee is missing for AI Block or Ancestor Fee-Rate, or the ancestor fee is zero.";
  if (feeDifferencePct != null && feeDifferencePct < 0) {
    text = `On this run, AI Block valid fee revenue is ${Math.abs(feeDifferencePct).toFixed(2)}% lower than Ancestor Fee-Rate.`;
  } else if (feeDifferencePct != null && feeDifferencePct > 0) {
    text = `On this run, AI Block valid fee revenue is ${feeDifferencePct.toFixed(2)}% higher than Ancestor Fee-Rate.`;
  } else if (feeDifferencePct === 0) {
    text = "On this run, AI Block and Ancestor Fee-Rate have the same valid fee revenue.";
  }
  return { feeDifferencePct, runtimeRatio, selectionThroughputRatio, endToEndThroughputRatio, text };
}

export const MEASUREMENT_NOTES = [
  "Capacity utilization measures space filled inside the experimental capacity. It is not computational scalability.",
  "Fee revenue is the candidate's potential miner revenue when the prototype check passed.",
  "Average fee rate in sats/vB is valid fee divided by selected virtual size.",
  "Selection throughput is transactions selected divided by selection time, when that time was recorded.",
  "Network-wide scalability would also need propagation, confirmation, and other system measurements. This project does not collect those.",
];

export type ScaleStrategy = "miner" | "ancestor_fee_rate" | "ai";

export type ScaleStrategyRecord = {
  status?: string | null;
  validation_status?: string | null;
  tx_count?: number | null;
  total_fee_satoshis?: number | null;
  reported_fee_satoshis?: number | null;
  total_size?: number | null;
  capacity_utilization?: number | null;
  selection_seconds?: number | null;
  end_to_end_seconds?: number | null;
  peak_traced_bytes?: number | null;
  rss_after_bytes?: number | null;
  input_per_second_pool_over_call?: number | null;
};

export type ScaleRecord = {
  plan?: string | null;
  n?: number | null;
  seed?: number | null;
  capacity_vb?: number | null;
  status?: string | null;
  graph_seconds?: number | null;
  strategies?: Partial<Record<ScaleStrategy, ScaleStrategyRecord>>;
};

export type ScaleMetric = "end_to_end_seconds" | "builder_throughput" | "peak_traced_bytes" | "valid_fee" | "utilization_pct";

export type ScalePoint = {
  n: number;
  median: number | null;
  min: number | null;
  max: number | null;
  included: number;
  seeds: number;
  invalid: number;
  failed: number;
  unavailable: number;
};

function median(values: number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((left, right) => left - right);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid];
  return (sorted[mid - 1] + sorted[mid]) / 2;
}

function measured(record: ScaleStrategyRecord | undefined, metric: ScaleMetric): { value: number | null; kind: "measured" | "invalid" | "failed" | "unavailable" } {
  if (!record || record.status === "failed") return { value: null, kind: "failed" };
  if (metric === "valid_fee") {
    const fee = finite(record.total_fee_satoshis);
    if (record.validation_status === "pass" || record.validation_status === "empty") {
      return fee == null ? { value: null, kind: "unavailable" } : { value: fee, kind: "measured" };
    }
    if (record.validation_status === "fail" || record.status === "invalid_selection") return { value: null, kind: "invalid" };
    return { value: null, kind: "unavailable" };
  }
  if (metric === "utilization_pct") {
    const fraction = finite(record.capacity_utilization);
    if (fraction == null) return { value: null, kind: "unavailable" };
    return { value: fraction * 100, kind: "measured" };
  }
  if (metric === "builder_throughput") {
    const value = throughput(record.tx_count, finite(record.end_to_end_seconds));
    return value == null ? { value: null, kind: "unavailable" } : { value, kind: "measured" };
  }
  if (metric === "peak_traced_bytes") {
    const value = finite(record.peak_traced_bytes);
    return value == null ? { value: null, kind: "unavailable" } : { value, kind: "measured" };
  }
  const value = finite(record.end_to_end_seconds);
  return value == null || value <= 0 ? { value: null, kind: "unavailable" } : { value, kind: "measured" };
}

/** Median and min/max for one plan and strategy. Missing pool sizes are omitted, not interpolated. */
export function scaleSeries(rows: ScaleRecord[], plan: string, strategy: ScaleStrategy, metric: ScaleMetric): ScalePoint[] {
  const sizes = [...new Set(rows.filter((row) => row.plan === plan && typeof row.n === "number").map((row) => row.n as number))].sort((left, right) => left - right);
  return sizes.map((n) => {
    const group = rows.filter((row) => row.plan === plan && row.n === n);
    const outcomes = group.map((row) => measured(row.strategies?.[strategy], metric));
    const values = outcomes.filter((item) => item.kind === "measured" && item.value != null).map((item) => item.value as number);
    const invalidCandidates = group.filter((row) => {
      const item = row.strategies?.[strategy];
      return item?.validation_status === "fail" || item?.status === "invalid_selection";
    }).length;
    return {
      n,
      median: median(values),
      min: values.length ? Math.min(...values) : null,
      max: values.length ? Math.max(...values) : null,
      included: values.length,
      seeds: group.length,
      invalid: metric === "valid_fee" ? outcomes.filter((item) => item.kind === "invalid").length : invalidCandidates,
      failed: outcomes.filter((item) => item.kind === "failed").length,
      unavailable: outcomes.filter((item) => item.kind === "unavailable").length,
    };
  });
}

export function builderThroughput(record: ScaleStrategyRecord | undefined): number | null {
  return throughput(record?.tx_count, finite(record?.end_to_end_seconds));
}

export function selectionThroughput(record: ScaleStrategyRecord | undefined): number | null {
  return throughput(record?.tx_count, finite(record?.selection_seconds));
}
