export type PackResult = {
  selected_shown: Record<string, string | number | boolean | null>[];
  selected_count_shown: number;
  total_fee: number;
  total_size: number;
  capacity: number;
};

export type DatasetRun = {
  dataset: "mempoolscape" | "lifecycle";
  name: string;
  model: string;
  target: string;
  rows_read: number;
  rows_trained: number;
  rows_scored: number;
  metric_name: string;
  metric_value: number;
  columns: string[];
  preview: Record<string, string | number | boolean | null>[];
  ml_pack: PackResult;
  fee_rate_pack: PackResult;
  note: string;
};

export function formatCount(value: number | null | undefined): string {
  if (value == null || Number.isNaN(value)) return "Unavailable";
  return value.toLocaleString("en-US");
}

export function packWinner(run: DatasetRun): string {
  const ml = run.ml_pack.total_fee;
  const fee = run.fee_rate_pack.total_fee;
  if (ml > fee) return `${run.model} packs ${formatCount(ml)} fee against ${formatCount(fee)} for fee-rate order.`;
  if (fee > ml) return `Fee-rate order packs ${formatCount(fee)} fee against ${formatCount(ml)} for ${run.model}.`;
  return `Both packs collect ${formatCount(ml)} fee on this sample.`;
}
