import {
  comparisonTable,
  invalidCandidateFields,
  invalidSelectionNote,
  type CompareBlock,
  type CompareKind,
} from "./freezeView.ts";

export type DashboardPage = "overview" | "scalability" | "findings" | "comparison" | "ai" | "explorer";

export const DASHBOARD_PAGES: { id: DashboardPage; label: string }[] = [
  { id: "overview", label: "Overview" },
  { id: "scalability", label: "Scalability Benchmark" },
  { id: "findings", label: "Research results" },
  { id: "comparison", label: "Comparison" },
  { id: "ai", label: "AI Block" },
  { id: "explorer", label: "Dependency Explorer" },
];

export const RESEARCH_OBJECTIVE =
  "Compare AI-assisted, dependency-aware Bitcoin candidate-block construction with ancestor fee-rate on valid fee revenue.";

export function benchmarkTable(input: {
  snapshotId: string;
  running: CompareKind | null;
  miner?: CompareBlock;
  dependency_fee?: CompareBlock;
  dependency_ml?: CompareBlock;
  pathwidth_exact?: CompareBlock;
}) {
  return comparisonTable(input);
}

export type MethodBar = {
  name: "Miner" | "AI Block";
  value: number | null;
  caption: string;
  availability: "measured" | "unavailable" | "not_run";
  verdict?: "PASS" | "FAIL" | null;
  validFeeText?: string;
  rawFeeText?: string;
  /** Attempted raw fee. Graphed only when the candidate has no valid fee. */
  rawValue?: number | null;
};

export type ComparisonChart = {
  id: string;
  title: string;
  definition: string;
  unit: string;
  display: "bars" | "status" | "fees";
  section: "primary" | "technical";
  bars: MethodBar[];
};

function candidateState(block: CompareBlock | undefined): "missing" | "failed" | "invalid" | "valid" {
  if (!block) return "missing";
  if (block.status === "failed" || block.status === "unsupported" || block.status === "incomplete") return "failed";
  if (block.fee_is_valid_revenue === false || block.status === "invalid_selection" || block.validation?.status === "fail") return "invalid";
  return "valid";
}

function attemptedFee(block: CompareBlock | undefined): { value: number | null; valid: boolean } {
  if (candidateState(block) !== "valid") return { value: null, valid: false };
  if (block?.valid_fee_satoshis != null) return { value: block.valid_fee_satoshis, valid: true };
  if (block?.total_fee_reliable !== false && block?.total_fee_satoshis != null) return { value: block.total_fee_satoshis, valid: true };
  return { value: null, valid: false };
}

function feeCaption(block: CompareBlock | undefined, validText: string, invalidText: string): string {
  const state = candidateState(block);
  if (state === "failed") return block?.error || "No candidate was built.";
  if (state === "missing") return "This builder did not run.";
  if (state === "invalid") {
    const raw = block?.raw_fee_satoshis ?? block?.total_fee_satoshis;
    const attempted = raw == null ? "" : ` Attempted raw fee ${raw} satoshis.`;
    return `${invalidText}${attempted}`;
  }
  return validText;
}

function positiveDuration(value: number | null | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

function selectionSeconds(block: CompareBlock | undefined): number | null {
  return positiveDuration(block?.runtime?.selection_seconds);
}

function totalRuntime(block: CompareBlock | undefined): number | null {
  return positiveDuration(block?.runtime?.total_seconds ?? block?.duration_seconds);
}

function localRate(count: number | null | undefined, seconds: number | null): number | null {
  if (typeof count !== "number" || !Number.isFinite(count) || count < 0 || seconds == null) return null;
  return count / seconds;
}

function countRows(rows: unknown[] | null | undefined): number | null {
  return Array.isArray(rows) ? rows.length : null;
}

function missingAncestors(rows: unknown[] | null | undefined): number | null {
  if (!Array.isArray(rows)) return null;
  return rows.filter((row) => !!row && typeof row === "object" && (row as { missing?: boolean }).missing === true).length;
}

function finiteCount(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function validityOf(block: CompareBlock | undefined): { verdict: "PASS" | "FAIL" | null; caption: string } {
  if (candidateState(block) === "failed") {
    return { verdict: null, caption: block?.error || "No candidate was built, so the prototype check did not run." };
  }
  if (candidateState(block) === "missing") {
    return { verdict: null, caption: "This builder did not run." };
  }
  const validation = block?.validation;
  const status = validation?.status;
  if (status !== "pass" && status !== "fail" && status !== "empty") {
    return { verdict: null, caption: "The prototype check was not reported." };
  }
  const verdict = status === "fail" ? "FAIL" : "PASS";
  const listed = Array.isArray(validation?.order_violations) ? validation.order_violations : null;
  const missingFromList = missingAncestors(listed);
  const ordersFromList = listed == null || missingFromList == null ? null : listed.length - missingFromList;
  const conflictsFromList = countRows(validation?.conflicts);
  const orders = finiteCount(validation?.dependency_order_violation_count) ?? ordersFromList;
  const missing = finiteCount(validation?.missing_ancestor_count) ?? missingFromList;
  const conflicts = finiteCount(validation?.conflict_count) ?? conflictsFromList;
  const combined = finiteCount(validation?.order_violations_omitted);
  const parts = [
    orders != null
      ? `${orders} dependency-order violation${orders === 1 ? "" : "s"}`
      : combined != null
        ? `${combined} combined dependency-order records. Order violations and missing ancestors were not stored separately`
        : "Dependency-order violation count: Unavailable",
    missing != null ? `${missing} missing ancestor${missing === 1 ? "" : "s"}` : "Missing-ancestor count: Unavailable",
    conflicts != null ? `${conflicts} known conflict${conflicts === 1 ? "" : "s"}` : "Conflict count: Unavailable",
  ];
  return { verdict, caption: parts.join(" · ") };
}

function present(block: CompareBlock | undefined): boolean {
  const state = candidateState(block);
  return state !== "missing" && state !== "failed";
}

function marked(name: MethodBar["name"], block: CompareBlock | undefined, value: number | null, caption: string, extra: Partial<MethodBar> = {}): MethodBar {
  if (candidateState(block) === "missing") {
    return { name, value: null, caption: "Not run", availability: "not_run", validFeeText: "Not run", rawFeeText: "Not run" };
  }
  const hasRaw = extra.rawValue != null;
  return {
    name,
    value,
    caption,
    availability: value == null && !hasRaw ? "unavailable" : "measured",
    ...extra,
  };
}

/** Miner and AI Block for one snapshot. A missing block stays "Not run". */
export function minerAiCharts(miner?: CompareBlock, ai?: CompareBlock): ComparisonChart[] {
  const rawAmount = (block: CompareBlock | undefined) => {
    if (!present(block)) return null;
    const raw = block?.raw_fee_satoshis ?? block?.total_fee_satoshis;
    return raw == null ? null : raw;
  };
  const feeCaptionFor = (block: CompareBlock | undefined) => feeCaption(block, "Valid revenue for this candidate.", "N/A — candidate invalid");
  const validText = (block: CompareBlock | undefined) => {
    const state = candidateState(block);
    if (state === "valid" && attemptedFee(block).value != null) return `Valid candidate fee: ${attemptedFee(block).value} satoshis`;
    if (state === "invalid") return "Valid candidate fee: N/A — candidate invalid";
    if (state === "failed") return block?.error || "No candidate was built.";
    return "Valid candidate fee: N/A";
  };
  const rawText = (block: CompareBlock | undefined) => {
    if (candidateState(block) === "valid") return "Attempted raw fee is the same figure only when the candidate passed.";
    const raw = rawAmount(block);
    return raw == null ? "Attempted raw fee: Unavailable" : `Attempted raw fee: ${raw} satoshis, unvalidated`;
  };
  const columns: { name: MethodBar["name"]; block?: CompareBlock }[] = [
    { name: "Miner", block: miner },
    { name: "AI Block", block: ai },
  ];
  const triple = (valueFor: (block: CompareBlock | undefined) => number | null, captionFor: (block: CompareBlock | undefined) => string, extraFor?: (block: CompareBlock | undefined) => Partial<MethodBar>): MethodBar[] =>
    columns.map((item) => marked(item.name, item.block, present(item.block) ? valueFor(item.block) : null, captionFor(item.block), extraFor?.(item.block)));
  const chart = (id: string, title: string, definition: string, unit: string, display: ComparisonChart["display"], section: ComparisonChart["section"], rows: MethodBar[]): ComparisonChart =>
    ({ id, title, definition, unit, display, section, bars: rows });
  return [
    chart("fee", "Valid candidate fee", "Solid bars are valid candidate fees. An outlined bar is the attempted raw fee of an invalid candidate and is not valid revenue.", "satoshis", "fees", "primary", triple(
      (block) => attemptedFee(block).value,
      feeCaptionFor,
      (block) => ({ rawValue: rawAmount(block), validFeeText: validText(block), rawFeeText: rawText(block) }),
    )),
    chart("transactions", "Transactions selected", "Count of transactions placed in the candidate. A larger count is not a higher fee.", "tx", "bars", "primary", triple(
      (block) => block?.tx_count ?? null,
      (block) => candidateState(block) === "invalid" ? "Attempted count. This is not valid revenue." : "Transactions placed in this candidate.",
    )),
    chart("size", "Virtual size", "Virtual size of the transactions placed in the candidate, including an invalid candidate.", "vB", "bars", "technical", triple(
      (block) => block?.total_size ?? null,
      (block) => candidateState(block) === "invalid" ? "Attempted size. Unvalidated." : "Selected virtual size.",
    )),
    chart("utilization", "Capacity utilization", "Share of the experimental capacity. Bars are drawn against 100% of that capacity, and a fill below 100% is not rounded up to 100%.", "%", "bars", "primary", triple(
      (block) => block?.fill_pct ?? null,
      (block) => candidateState(block) === "invalid" ? "Unvalidated fill." : "Share of this run's capacity.",
    )),
    chart("validity", "Candidate validity", "Prototype check only: parent order, in-snapshot ancestors, and known conflicts. A pass is not Bitcoin consensus validity. When the conflict count is unavailable, a pass does not prove that no conflicts exist.", "", "status", "primary", columns.map((item) => {
      const validity = validityOf(item.block);
      return marked(item.name, item.block, null, validity.caption, { verdict: validity.verdict });
    })),
    chart("selection", "Selection time", "Time spent choosing transactions. Zero, missing, or unrecorded durations stay N/A. This is not total construction time.", "s", "bars", "technical", triple(
      selectionSeconds,
      (block) => selectionSeconds(block) == null ? "Selection time: N/A" : "Recorded selection interval.",
    )),
    chart("runtime", "Total construction time", "Recorded total for this builder on this snapshot. A missing or nonpositive duration is N/A.", "s", "bars", "primary", triple(
      totalRuntime,
      (block) => totalRuntime(block) == null ? "Total construction time: N/A" : "Recorded construction interval.",
    )),
    chart("selection-throughput", "Selection throughput", "Selected transaction count divided by selection duration. N/A when the count or a positive selection duration is missing.", "tx/s", "bars", "technical", triple(
      (block) => localRate(block?.tx_count, selectionSeconds(block)),
      (block) => localRate(block?.tx_count, selectionSeconds(block)) == null ? "Selection throughput: N/A" : "Recorded selection throughput.",
    )),
  ];
}

export type OverviewCard = { label: string; value: string; detail: string };

export function overviewCards(input: {
  snapshotId: string;
  ancestor?: CompareBlock;
  ai?: CompareBlock;
}): OverviewCard[] {
  const rows = comparisonTable({
    snapshotId: input.snapshotId,
    running: null,
    dependency_fee: input.ancestor,
    dependency_ml: input.ai,
  });
  const cell = (metric: string, kind: "dependency_fee" | "dependency_ml") =>
    rows.find((row) => row.metric === metric)?.[kind] ?? "—";
  const pair = (metric: string) => `Ancestor ${cell(metric, "dependency_fee")} · AI ${cell(metric, "dependency_ml")}`;
  const ancestorSelection = input.ancestor?.runtime?.selection_seconds;
  const aiSelection = input.ai?.runtime?.selection_seconds;
  const clock = (value: number | null | undefined) => (value == null ? "—" : `${value.toFixed(3)} s`);
  return [
    { label: "Valid fee revenue", value: pair("Total fees"), detail: "Unavailable when the prototype check did not pass." },
    { label: "Selected transactions", value: pair("Transactions selected"), detail: "Attempted counts on an invalid candidate are not included here." },
    { label: "Selection runtime", value: `Ancestor ${clock(ancestorSelection)} · AI ${clock(aiSelection)}`, detail: "Selection only. Graph construction and scoring are separate." },
    { label: "Utilization", value: pair("Capacity utilization"), detail: "Share of the experimental capacity, not a consensus weight fill." },
  ];
}

export function violationLine(validation: {
  status?: string | null;
  order_violations?: unknown[] | null;
  conflicts?: unknown[] | null;
} | null | undefined): string | null {
  if (!validation || validation.status === "pass" || validation.status === "empty") return null;
  if (validation.status !== "fail") return null;
  return invalidSelectionNote(validation);
}

export function attemptedSummary(block: CompareBlock | undefined, invalid: boolean): { label: string; value: string }[] {
  if (!invalid || !block) return [];
  return invalidCandidateFields(block);
}

export function modelFeatureNote(featureSchema: string[] | null | undefined): { importance: "unavailable"; features: string[]; note: string } {
  return {
    importance: "unavailable",
    features: Array.isArray(featureSchema) ? featureSchema.filter((name) => name) : [],
    note: "Feature importance weights are not in the model status response. Only the feature names returned by the API are listed.",
  };
}

export type PaperComparisonRow = { topic: string; paper: string; implementation: string };

export const PAPER_CITATION =
  "Mohsen Alambardar Meybodi, Amir Goharshady, Mohammad Reza Hooshmandasl, and Ali Shakiba, Journal of Combinatorial Optimization 49, Article 15. DOI 10.1007/s10878-024-01249-0.";

/** Side-by-side description. The paper's fee gap stays labeled as theirs. */
export function paperComparison(): PaperComparisonRow[] {
  return [
    {
      topic: "Objective",
      paper: "Maximum fee in one block. Dependencies and conflicts are hard constraints. The problem is the dependency-conflict knapsack.",
      implementation: "The dependency and AI builders use those constraints. The miner builder sorts by fee rate and does not close ancestors.",
    },
    {
      topic: "Algorithm",
      paper: "Exact dynamic programs for pathwidth, treewidth, and treedepth.",
      implementation: "Ancestor fee-rate greedy, and the same greedy with a hybrid score. The pathwidth program follows their Theorem 5 only: leaf, introduce, and forget. It has no join bags.",
    },
    {
      topic: "Baseline",
      paper: "Fee of the block that was mined.",
      implementation: "Ancestor fee-rate on the loaded pool. This is not a mined-block fee.",
    },
    {
      topic: "Data",
      paper: "Live Blockstream snapshots, including blocks 747,429–752,075.",
      implementation: "The loaded historical log, which has many entry times, and synthetic pools. These are not their snapshots.",
    },
    {
      topic: "Capacity",
      paper: "k = 10^6 on their Bitcoin instances.",
      implementation: "Experimental limit of 1,000,000 vB. This is not Bitcoin's consensus weight limit.",
    },
    {
      topic: "Optimality",
      paper: "Exact when the parameterized program finishes.",
      implementation: "optimal is true only when the pathwidth program finishes. The greedy selections are not optimal. The large historical pool is refused by that solver.",
    },
    {
      topic: "Code",
      paper: "C++ with OpenMP. Decompositions from SageMath.",
      implementation: "Python. The dashboard runs the existing builders and does not retrain a model.",
    },
    {
      topic: "Fee result",
      paper: "On their month-long set, their solver collected 11.34% more than the mined blocks, measured on the sum. The median per-block improvement was 1.16%. Those figures are theirs.",
      implementation: "No matched fee gap against their solver or against mined blocks. Ancestor fee-rate and the AI block are compared only on this dataset.",
    },
  ];
}

export function selectionTrace<T>(decisions: T[] | null | undefined, limit = 12): { shown: T[]; hidden: number } {
  const rows = Array.isArray(decisions) ? decisions : [];
  return { shown: rows.slice(0, limit), hidden: Math.max(0, rows.length - limit) };
}
