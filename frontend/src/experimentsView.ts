export function experimentFrame(): {
  separation: string;
  localSearch: string;
  unadopted: string[];
  paper: string;
  localLog: string;
  generationLimit: string;
} {
  return {
    separation: "These sections are saved studies. They are not measurements of the snapshot loaded in Overview, and changing that snapshot does not change these records.",
    localSearch: "Fee-improving local search is not one of the three Block Construction builders. Experiments can run the opt-in XGBoost ordering on a small loaded snapshot. Pair removal stays off.",
    generationLimit: "On the two recorded residual gaps, the exact block replaces three transactions and is not among the generated moves. XGBoost ordering cannot select a block the generator does not propose. An extension-action study can name those two blocks, but on held-out seeds it tied local search and is not the default.",
    unadopted: [
      "Pair removal remains unadopted. It is not a Block Construction method.",
      "Two-family exchange remains research-only and is not a Block Construction method.",
      "Extension actions remain unadopted. They are not a Block Construction method.",
      "XGBoost search-effort ordering remains unadopted. It did not reduce validations to an exact fee on the untouched seeds.",
    ],
    paper: "The paper's reported 11.34% aggregate improvement has not been reproduced by this project. It is not a result in these charts.",
    localLog: "The append-only builder log is not charted here. Those rows are not the phase-2 study or the scalability grid.",
  };
}

/** The local experiment log is not the audited chart source. */
export function chartLocalExperimentLog(): false {
  return false;
}

export function mlSearchView(input: {
  activeSnapshotId: string | null;
  requestedSnapshotId: string | null;
  running: boolean;
  error: string | null;
  result?: {
    snapshot_id?: string | null;
    status?: string | null;
    error?: string | null;
    fallback?: boolean;
    fallback_reason?: string | null;
    model_name?: string | null;
    model_version?: string | null;
    valid_fee_satoshis?: number | null;
    fee_is_valid_revenue?: boolean;
    baseline_valid_fee_satoshis?: number | null;
    candidates_evaluated?: number | null;
    candidates_generated?: number | null;
    inference_seconds?: number | null;
    total_seconds?: number | null;
    validation_status?: string | null;
  } | null;
}): {
  phase: "need-snapshot" | "loading" | "idle" | "stale" | "error" | "ready";
  message: string;
  validFee: string;
  baselineFee: string;
  inference: string | null;
  runtime: string | null;
  evaluated: string | null;
  model: string;
} {
  const blank = { validFee: "Unavailable", baselineFee: "Unavailable", inference: null, runtime: null, evaluated: null, model: "Not invoked" };
  if (!input.activeSnapshotId) {
    return { ...blank, phase: "need-snapshot", message: "No snapshot is loaded. This page does not create one." };
  }
  if (input.running) {
    return { ...blank, phase: "loading", message: "Running XGBoost-ranked local search on the active snapshot." };
  }
  if (input.requestedSnapshotId && input.requestedSnapshotId !== input.activeSnapshotId) {
    return { ...blank, phase: "stale", message: "The snapshot changed while the search was running. That result is not shown." };
  }
  if (input.error) return { ...blank, phase: "error", message: input.error };
  if (!input.result) return { ...blank, phase: "idle", message: "XGBoost ranking has not been run for this snapshot." };
  if (input.result.snapshot_id !== input.activeSnapshotId) {
    return { ...blank, phase: "stale", message: "The response snapshot does not match the active snapshot." };
  }
  const fee = input.result.fee_is_valid_revenue && typeof input.result.valid_fee_satoshis === "number"
    ? `${input.result.valid_fee_satoshis.toLocaleString("en-US")} satoshis`
    : "Unavailable";
  const baseline = typeof input.result.baseline_valid_fee_satoshis === "number"
    ? `${input.result.baseline_valid_fee_satoshis.toLocaleString("en-US")} satoshis`
    : "Unavailable";
  return {
    phase: "ready",
    message: input.result.error || input.result.status || "Finished",
    validFee: fee,
    baselineFee: baseline,
    inference: typeof input.result.inference_seconds === "number" ? `${input.result.inference_seconds.toFixed(3)} s` : null,
    runtime: typeof input.result.total_seconds === "number" ? `${input.result.total_seconds.toFixed(3)} s` : null,
    evaluated: typeof input.result.candidates_evaluated === "number" ? String(input.result.candidates_evaluated) : null,
    model: input.result.fallback
      ? `Fallback to fee-rate order. ${input.result.fallback_reason || "The model did not rank this batch."}`
      : `${input.result.model_name || "xgboost"} ${input.result.model_version || ""}`.trim(),
  };
}
