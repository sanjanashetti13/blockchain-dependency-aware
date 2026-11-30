export type ExperimentRun = {
  run_id: string;
  builder: string;
  status?: string;
  source?: string;
  congestion?: string | null;
  snapshot_transactions?: number | null;
  total_fee_satoshis?: number | null;
  total_fee_reliable?: boolean;
  fill_pct?: number | null;
  duration_seconds?: number | null;
  peak_memory_bytes?: number | null;
  tx_count?: number | null;
  experiment_id?: string;
  complete_inputs?: number | null;
  partial_inputs?: number | null;
  unavailable_inputs?: number | null;
};

export type Quartiles = { min: number; q1: number; median: number; q3: number; max: number };

export function percentChange(candidate: number | null | undefined, baseline: number | null | undefined): number | null {
  if (candidate == null || baseline == null || baseline === 0 || Number.isNaN(candidate) || Number.isNaN(baseline)) return null;
  return ((candidate - baseline) / baseline) * 100;
}

export function numericRuns(runs: ExperimentRun[], metric: keyof ExperimentRun, builder: string): number[] {
  return runs
    .filter((run) => run.builder === builder && run.status === "success")
    .map((run) => run[metric])
    .filter((value): value is number => typeof value === "number" && !Number.isNaN(value));
}

export function mean(values: number[]): number | null {
  if (!values.length) return null;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

export function quartiles(values: number[]): Quartiles | null {
  if (!values.length) return null;
  const sorted = [...values].sort((left, right) => left - right);
  const at = (quantile: number) => {
    const position = (sorted.length - 1) * quantile;
    const lower = Math.floor(position);
    const upper = Math.ceil(position);
    if (lower === upper) return sorted[lower];
    return sorted[lower] * (upper - position) + sorted[upper] * (position - lower);
  };
  return { min: sorted[0], q1: at(0.25), median: at(0.5), q3: at(0.75), max: sorted[sorted.length - 1] };
}

export const BUILDER_ORDER = ["miner", "ai", "optimize", "dependency_fee", "dependency_ml"] as const;

export function feeBars(runs: ExperimentRun[]): { builder: string; value: number | null; n: number }[] {
  return BUILDER_ORDER.map((builder) => {
    const amounts = runs
      .filter((run) => run.builder === builder && run.status === "success" && run.total_fee_reliable && typeof run.total_fee_satoshis === "number")
      .map((run) => run.total_fee_satoshis as number);
    return { builder, value: mean(amounts), n: amounts.length };
  });
}
