export type ResearchAlgorithmKey = "miner" | "ancestor_fee_rate" | "ai_full" | "ai_no_ml";

export type ResearchAlgorithm = {
  median_valid_fee_satoshis?: number | null;
  valid_candidates?: number | null;
  seeds?: number | null;
  median_tx_count?: number | null;
  median_virtual_size?: number | null;
  median_utilization?: number | null;
  median_average_fee_rate?: number | null;
  median_total_seconds?: number | null;
  median_selection_seconds?: number | null;
  median_selection_throughput?: number | null;
  median_end_to_end_throughput?: number | null;
  median_peak_traced_bytes?: number | null;
};

export type ResearchGroup = {
  plan: string;
  n: number;
  seeds?: number | null;
  timing_runs?: number | null;
  algorithms: Partial<Record<ResearchAlgorithmKey, ResearchAlgorithm>>;
  median_full_vs_ancestor_fee_pct?: number | null;
  median_full_vs_no_ml_fee_pct?: number | null;
  median_runtime_ratio_vs_ancestor?: number | null;
  median_throughput_ratio_vs_ancestor?: number | null;
  median_memory_ratio_vs_ancestor?: number | null;
  seeds_rank_improves_fee?: number | null;
  seeds_rank_worsens_fee?: number | null;
  seeds_rank_ties_fee?: number | null;
  seeds_ai_fee_above_ancestor?: number | null;
  seeds_ai_fee_below_ancestor?: number | null;
  seeds_ai_fee_tie_ancestor?: number | null;
};

export const RESEARCH_ALGORITHMS: { id: ResearchAlgorithmKey; label: string; color: string }[] = [
  { id: "miner", label: "Miner Block", color: "#fbbf24" },
  { id: "ancestor_fee_rate", label: "Ancestor Fee-Rate", color: "#34d399" },
  { id: "ai_full", label: "Full AI", color: "#22d3ee" },
  { id: "ai_no_ml", label: "AI without learned ranking", color: "#a78bfa" },
];

export function finite(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

export function formatNumber(value: unknown, digits = 0): string {
  const number = finite(value);
  if (number == null) return "N/A";
  return number.toLocaleString("en-US", { maximumFractionDigits: digits });
}

export function formatSignedPercent(value: unknown): string {
  const number = finite(value);
  if (number == null) return "N/A";
  const sign = number > 0 ? "+" : "";
  return `${sign}${number.toLocaleString("en-US", { maximumFractionDigits: 2 })}%`;
}

/** Read a pre-aggregated median. Missing measurements stay missing. */
export function seriesFor(
  groups: ResearchGroup[],
  plan: string,
  algorithm: ResearchAlgorithmKey,
  metric: keyof ResearchAlgorithm,
): { n: number; value: number | null }[] {
  return groups
    .filter((group) => group.plan === plan && typeof group.n === "number")
    .sort((left, right) => left.n - right.n)
    .map((group) => ({ n: group.n, value: finite(group.algorithms[algorithm]?.[metric]) }));
}
