import { useEffect, useState } from "react";
import { getResearchFindings, type ResearchFindings } from "./api";
import {
  RESEARCH_ALGORITHMS,
  formatNumber,
  formatSignedPercent,
  seriesFor,
  type ResearchAlgorithm,
} from "./researchFindings";

const CHARTS: { metric: keyof ResearchAlgorithm; title: string; unit: string; digits: number; note: string }[] = [
  { metric: "median_valid_fee_satoshis", title: "Pool size vs valid fee revenue", unit: "sats", digits: 0, note: "Median valid fee across seeds. Invalid candidates are gaps." },
  { metric: "median_total_seconds", title: "Pool size vs end-to-end construction time", unit: "s", digits: 3, note: "Median of each seed's untraced timing median." },
  { metric: "median_end_to_end_throughput", title: "Pool size vs local builder throughput", unit: "tx/s", digits: 1, note: "Selected transactions divided by end-to-end construction time. This is not Bitcoin network TPS." },
  { metric: "median_selection_seconds", title: "Pool size vs selection time", unit: "s", digits: 3, note: "Shown only where a selection interval was recorded. Miner has no selection split." },
  { metric: "median_selection_throughput", title: "Pool size vs selection throughput", unit: "tx/s", digits: 1, note: "Selected transactions divided by selection time, when both values exist." },
  { metric: "median_peak_traced_bytes", title: "Pool size vs Python-traced memory", unit: "bytes", digits: 0, note: "tracemalloc peak of one extra call. This is not process RSS." },
  { metric: "median_utilization", title: "Pool size vs capacity utilization", unit: "fraction", digits: 4, note: "Valid candidates only. A missing point means no valid candidate contributed." },
  { metric: "median_average_fee_rate", title: "Pool size vs average fee rate", unit: "sat/vB", digits: 3, note: "Valid fee divided by selected virtual size, when both were recorded." },
];

function LineChart({
  groups,
  plan,
  metric,
  title,
  unit,
  digits,
  note,
}: {
  groups: ResearchFindings["groups"];
  plan: string;
  metric: keyof ResearchAlgorithm;
  title: string;
  unit: string;
  digits: number;
  note: string;
}) {
  const width = 680;
  const height = 220;
  const pad = { left: 58, right: 12, top: 16, bottom: 32 };
  const series = RESEARCH_ALGORITHMS.map((item) => ({ ...item, points: seriesFor(groups, plan, item.id, metric) }));
  const sizes = series[0]?.points.map((point) => point.n) ?? [];
  const values = series.flatMap((item) => item.points.map((point) => point.value)).filter((value): value is number => value != null);
  const yMax = Math.max(1e-9, ...values);
  const xAt = (n: number) => {
    const index = Math.max(0, sizes.indexOf(n));
    const span = Math.max(1, sizes.length - 1);
    return pad.left + (index / span) * (width - pad.left - pad.right);
  };
  const yAt = (value: number) => pad.top + (1 - value / yMax) * (height - pad.top - pad.bottom);
  return (
    <article className="rounded-lg border border-slate-200 bg-slate-50 p-4">
      <h3 className="text-sm font-medium text-slate-900">{title}</h3>
      <p className="mt-1 text-[11px] leading-4 text-slate-600">{note} Plan {plan}. Values are the recorded medians, not a new calculation.</p>
      {sizes.length === 0 ? <p className="mt-3 text-sm text-slate-600">No measured rows for this plan.</p> : (
        <svg viewBox={`0 0 ${width} ${height}`} className="mt-3 w-full" role="img" aria-label={title}>
          <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} stroke="#334155" />
          <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} stroke="#334155" />
          <text x={8} y={16} fill="#94a3b8" fontSize="10">{unit}</text>
          {sizes.map((n) => <text key={n} x={xAt(n)} y={height - 10} fill="#94a3b8" fontSize="10" textAnchor="middle">{n}</text>)}
          {series.map((item) => {
            const commands: string[] = [];
            let drawing = false;
            item.points.forEach((point) => {
              if (point.value == null) {
                drawing = false;
                return;
              }
              commands.push(`${drawing ? "L" : "M"}${xAt(point.n)},${yAt(point.value)}`);
              drawing = true;
            });
            return (
              <g key={item.id}>
                <path d={commands.join(" ")} fill="none" stroke={item.color} strokeWidth="2" />
                {item.points.map((point) => point.value == null ? (
                  <text key={`${item.id}-${point.n}`} x={xAt(point.n)} y={yAt(0) - 6} fill="#fda4af" fontSize="9" textAnchor="middle">N/A</text>
                ) : (
                  <circle key={`${item.id}-${point.n}`} cx={xAt(point.n)} cy={yAt(point.value)} r="3.5" fill={item.color}>
                    <title>{`${item.label}, n=${point.n}: ${formatNumber(point.value, digits)} ${unit}`}</title>
                  </circle>
                ))}
              </g>
            );
          })}
        </svg>
      )}
    </article>
  );
}

function validity(algorithm: ResearchAlgorithm | undefined): string {
  if (algorithm?.valid_candidates == null || algorithm.seeds == null) return "N/A";
  return `${algorithm.valid_candidates}/${algorithm.seeds}`;
}

export function ResearchPanel() {
  const [catalog, setCatalog] = useState<ResearchFindings | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [plan, setPlan] = useState("independent");
  useEffect(() => {
    let closed = false;
    getResearchFindings()
      .then((next) => {
        if (closed) return;
        setCatalog(next);
        const plans = [...new Set((next.groups || []).map((group) => group.plan))];
        if (plans.includes("independent")) setPlan("independent");
        else if (plans.length) setPlan(plans[0]);
      })
      .catch((reason: unknown) => {
        if (!closed) setError(reason instanceof Error ? reason.message : "The research records could not be loaded.");
      });
    return () => {
      closed = true;
    };
  }, []);
  const plans = [...new Set((catalog?.groups || []).map((group) => group.plan))];
  return (
    <section className="space-y-4">
      <p className="text-sm font-medium text-slate-900">Phase-2 scalability: 50,000 vB experiment</p>
      <p className="max-w-3xl text-sm leading-6 text-slate-600">
        {catalog?.phase2_capacity_note || "Phase-2 scalability uses a 50,000 vB capacity. It is not the 1,000,000 vB Scalability Benchmark."}
        {" "}{catalog?.dataset_note || "These charts are the recorded phase-2 experiment. They are not the 2021 historical log and not the Sipa mempool dump."}
        {" "}The historical log is not a simultaneous mempool snapshot. The Sipa dump has no network transaction IDs and no complete conflict list. A passing prototype check is not Bitcoin consensus validation. These records stay the same when the dataset selector changes.
      </p>
      {error ? <p className="text-sm text-rose-800" role="alert">{error}</p> : null}
      {!catalog && !error ? <p className="text-sm text-slate-600" role="status">Loading the recorded research results.</p> : null}
      {catalog && !catalog.available ? <p className="text-sm text-amber-900">No completed phase-2 cells were found in the recorded rows.</p> : null}
      {catalog?.available ? (
        <>
          <p className="text-xs leading-5 text-slate-600">
            Source {catalog.source_rows}. Model {catalog.model_version || "not recorded"}. Capacity {formatNumber(catalog.capacity_vb, 0)} vB.
            {" "}Completed cells {catalog.completed_cells ?? "N/A"}. Failed cells {catalog.failed_cells ?? "N/A"}.
            {" "}{catalog.aggregation} {catalog.memory} {catalog.throughput_note}
          </p>
          <label className="block text-sm text-slate-700">
            Graph structure
            <select className="ml-2 rounded-md border border-slate-300 bg-white px-2 py-1" value={plan} onChange={(event) => setPlan(event.target.value)}>
              {plans.map((item) => <option key={item} value={item}>{item}</option>)}
            </select>
          </label>
          <div className="grid gap-3">
            {CHARTS.map((chart) => (
              <LineChart key={chart.metric} groups={catalog.groups} plan={plan} metric={chart.metric} title={chart.title} unit={chart.unit} digits={chart.digits} note={chart.note} />
            ))}
          </div>
          <h2 className="text-sm font-medium text-slate-900">Trade-off versus Ancestor Fee-Rate, 50,000 vB</h2>
          <p className="text-xs leading-5 text-slate-600">
            Ancestor Fee-Rate is the BLOCKChaiN fee baseline in this table. Full AI is the production hybrid score. A negative AI-versus-ancestor percent means the ancestor baseline collected more valid fee. This table is not the 1,000,000 vB Scalability Benchmark and not the published base-paper fee gap. Recorded report {catalog.tradeoff_report || "experiment_outputs/tradeoff_analysis/REPORT.md"}.
          </p>
          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="w-full min-w-[76rem] text-left text-xs">
              <thead className="bg-slate-50 uppercase tracking-wide text-slate-600">
                <tr>
                  {["Plan", "Pool", "Runs", "Miner fee", "Ancestor fee", "Full AI fee", "No-ML fee", "AI vs ancestor", "AI vs no ML", "Time ratio", "Throughput ratio", "Traced-memory ratio", "Miner valid", "Ancestor valid", "Full AI valid"].map((heading) => (
                    <th key={heading} className="px-2 py-2 font-medium">{heading}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {catalog.groups.map((group) => (
                  <tr key={`${group.plan}-${group.n}`} className="border-t border-slate-200">
                    <td className="px-2 py-2">{group.plan}</td>
                    <td className="px-2 py-2 font-mono">{group.n}</td>
                    <td className="px-2 py-2 font-mono">{formatNumber(group.timing_runs, 0)}</td>
                    <td className="px-2 py-2 font-mono">{formatNumber(group.algorithms.miner?.median_valid_fee_satoshis, 0)}</td>
                    <td className="px-2 py-2 font-mono">{formatNumber(group.algorithms.ancestor_fee_rate?.median_valid_fee_satoshis, 0)}</td>
                    <td className="px-2 py-2 font-mono">{formatNumber(group.algorithms.ai_full?.median_valid_fee_satoshis, 0)}</td>
                    <td className="px-2 py-2 font-mono">{formatNumber(group.algorithms.ai_no_ml?.median_valid_fee_satoshis, 0)}</td>
                    <td className="px-2 py-2 font-mono">{formatSignedPercent(group.median_full_vs_ancestor_fee_pct)}</td>
                    <td className="px-2 py-2 font-mono">{formatSignedPercent(group.median_full_vs_no_ml_fee_pct)}</td>
                    <td className="px-2 py-2 font-mono">{formatNumber(group.median_runtime_ratio_vs_ancestor, 3)}</td>
                    <td className="px-2 py-2 font-mono">{formatNumber(group.median_throughput_ratio_vs_ancestor, 3)}</td>
                    <td className="px-2 py-2 font-mono">{formatNumber(group.median_memory_ratio_vs_ancestor, 3)}</td>
                    <td className="px-2 py-2 font-mono">{validity(group.algorithms.miner)}</td>
                    <td className="px-2 py-2 font-mono">{validity(group.algorithms.ancestor_fee_rate)}</td>
                    <td className="px-2 py-2 font-mono">{validity(group.algorithms.ai_full)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <article className="rounded-lg border border-slate-200 bg-slate-50 p-4 text-sm leading-6 text-slate-700">
            <h2 className="text-sm font-medium text-slate-900">Learned ranking, from the same matched cells</h2>
            <p className="mt-2 text-xs text-slate-600">A positive AI-versus-no-ML percent means the rank term raised valid fee on the median seed. Both arms still run the ranker, so the time ratio is not an inference-cost measurement.</p>
            <ul className="mt-2 space-y-1 text-xs">
              {catalog.groups.map((group) => (
                <li key={`rank-${group.plan}-${group.n}`}>
                  {group.plan} {group.n}: helps {formatNumber(group.seeds_rank_improves_fee, 0)}, hurts {formatNumber(group.seeds_rank_worsens_fee, 0)}, ties {formatNumber(group.seeds_rank_ties_fee, 0)}.
                </li>
              ))}
            </ul>
          </article>
          <article className="rounded-lg border border-slate-200 p-4 text-sm leading-6 text-slate-700">
            <h2 className="text-sm font-medium text-slate-900">Held-out fee experiment, kept separate</h2>
            {catalog.held_out?.available ? (
              <>
                <p className="mt-2 text-xs text-slate-600">
                  {catalog.held_out.dataset_note} Capacity {formatNumber(catalog.held_out.capacity_vb, 0)} vB. Cells {formatNumber(catalog.held_out.cells, 0)}. Seeds {(catalog.held_out.held_out_seeds || []).join(", ") || "not recorded"}. Model {catalog.held_out.model_version || "not recorded"}. Source {catalog.held_out.source}.
                </p>
                <p className="mt-2 text-xs text-slate-700">{catalog.held_out.reason}</p>
                <p className="mt-2 text-xs text-slate-600">Production promotion {catalog.held_out.promote_to_production ? "recorded as true" : "recorded as false"}. Promoted variant {catalog.held_out.promoted_variant || "none"}.</p>
                <ul className="mt-2 space-y-1 text-xs">
                  {Object.entries(catalog.held_out.counts_versus_ancestor || {}).map(([name, counts]) => (
                    <li key={name}>{name} versus Ancestor Fee-Rate: above {formatNumber(counts.above, 0)}, below {formatNumber(counts.below, 0)}, tie {formatNumber(counts.tie, 0)}, unavailable {formatNumber(counts.unavailable, 0)}.</li>
                  ))}
                </ul>
              </>
            ) : <p className="mt-2">{catalog.held_out?.reason || "The held-out summary was not available."}</p>}
          </article>
          <article className="rounded-lg border border-slate-200 p-4 text-sm leading-6 text-slate-700">
            <h2 className="text-sm font-medium text-slate-900">ML ablation, kept separate</h2>
            {catalog.ablation?.available ? (
              <>
                <p className="mt-2 text-xs text-slate-600">
                  {catalog.ablation.note} Pool {formatNumber(catalog.ablation.pool_size, 0)}. Capacity {formatNumber(catalog.ablation.capacity_vb, 0)} vB. Model {catalog.ablation_model_version || "not recorded"}. Source {catalog.ablation_source}.
                </p>
                <div className="mt-3 overflow-x-auto">
                  <table className="w-full min-w-[40rem] text-left text-xs">
                    <thead className="uppercase tracking-wide text-slate-600">
                      <tr>
                        {["Plan", "Seed", "Full AI fee", "No-ML fee", "Ancestor fee", "AI vs no ML", "AI vs ancestor"].map((heading) => (
                          <th key={heading} className="px-2 py-2 font-medium">{heading}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {(catalog.ablation.cells || []).map((cell) => (
                        <tr key={`${cell.plan}-${cell.seed}`} className="border-t border-slate-200">
                          <td className="px-2 py-2">{cell.plan}</td>
                          <td className="px-2 py-2 font-mono">{cell.seed}</td>
                          <td className="px-2 py-2 font-mono">{formatNumber(cell.full_fee, 0)}</td>
                          <td className="px-2 py-2 font-mono">{formatNumber(cell.no_ml_fee, 0)}</td>
                          <td className="px-2 py-2 font-mono">{formatNumber(cell.ancestor_fee, 0)}</td>
                          <td className="px-2 py-2 font-mono">{formatSignedPercent(cell.full_vs_no_ml_fee_pct)}</td>
                          <td className="px-2 py-2 font-mono">{formatSignedPercent(cell.full_vs_ancestor_fee_pct)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            ) : <p className="mt-2">The ablation summary was not available.</p>}
          </article>
          {(catalog.not_run || []).map((item) => (
            <p key={`${item.plan}-${item.n}`} className="text-xs leading-5 text-amber-900">Not measured: {item.plan} at {item.n} transactions. {item.reason}</p>
          ))}
          <article className="rounded-lg border border-slate-200 p-4">
            <h2 className="text-sm font-medium text-slate-900">What these records support</h2>
            <ol className="mt-2 list-decimal space-y-2 pl-5 text-sm leading-6 text-slate-700">
              {(catalog.answers || []).map((answer) => <li key={answer}>{answer}</li>)}
            </ol>
          </article>
        </>
      ) : null}
    </section>
  );
}
