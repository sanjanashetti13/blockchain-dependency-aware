import { useEffect, useState } from "react";
import { getScalabilityBenchmark, type ScalabilityCatalog } from "./api";
import {
  builderThroughput,
  scaleSeries,
  selectionThroughput,
  type ScaleMetric,
  type ScalePoint,
  type ScaleRecord,
  type ScaleStrategy,
} from "./performanceView";

const STRATEGIES: { id: ScaleStrategy; label: string; color: string }[] = [
  { id: "miner", label: "Miner Block", color: "#fbbf24" },
  { id: "ancestor_fee_rate", label: "Ancestor Fee-Rate", color: "#34d399" },
  { id: "ai", label: "AI Block", color: "#22d3ee" },
];

const CHARTS: { metric: ScaleMetric; title: string; unit: string; note: string }[] = [
  { metric: "end_to_end_seconds", title: "Input pool size vs total construction time", unit: "s", note: "Median of end_to_end_seconds for the strategy call. The shared graph build is recorded separately and is not added here." },
  { metric: "builder_throughput", title: "Input pool size vs builder throughput", unit: "tx/s", note: "Transactions selected divided by end_to_end_seconds. This is not Bitcoin network TPS, and it is not the stored pool-size-per-second field." },
  { metric: "peak_traced_bytes", title: "Input pool size vs peak memory", unit: "bytes", note: "Median tracemalloc peak for that strategy call. Process RSS was not recorded on these rows." },
  { metric: "valid_fee", title: "Input pool size vs valid candidate fee revenue", unit: "sats", note: "Median of valid fees only. Invalid candidates are gaps, not raw-fee points." },
  { metric: "utilization_pct", title: "Input pool size vs capacity utilization", unit: "%", note: "Share of the 1,000,000 vB capacity. A dashed Miner line means at least one seed in that point was an invalid candidate." },
];

function LineChart({
  title,
  unit,
  note,
  plan,
  rows,
  metric,
}: {
  title: string;
  unit: string;
  note: string;
  plan: string;
  rows: ScaleRecord[];
  metric: ScaleMetric;
}) {
  const width = 640;
  const height = 240;
  const pad = { left: 56, right: 12, top: 16, bottom: 32 };
  const series = STRATEGIES.map((item) => ({ ...item, points: scaleSeries(rows, plan, item.id, metric) }));
  const sizes = series[0]?.points.map((point) => point.n) ?? [];
  const values = series.flatMap((item) => item.points.flatMap((point) => [point.min, point.max, point.median]).filter((value): value is number => value != null));
  const yMax = Math.max(1, ...values);
  const xAt = (n: number) => {
    const index = Math.max(0, sizes.indexOf(n));
    const span = Math.max(1, sizes.length - 1);
    return pad.left + (index / span) * (width - pad.left - pad.right);
  };
  const yAt = (value: number) => pad.top + (1 - value / yMax) * (height - pad.top - pad.bottom);
  return (
    <article className="rounded-lg border border-slate-200 bg-slate-50 p-4">
      <h3 className="text-sm font-medium text-slate-900">{title}</h3>
      <p className="mt-1 text-[11px] leading-4 text-slate-600">{note} Dataset: synthetic controlled workload, plan {plan}. Aggregation: median, with minimum and maximum whiskers.</p>
      {sizes.length === 0 ? <p className="mt-3 text-sm text-slate-600">No measured rows for this plan.</p> : (
        <svg viewBox={`0 0 ${width} ${height}`} className="mt-3 w-full" role="img" aria-label={title}>
          <line x1={pad.left} y1={height - pad.bottom} x2={width - pad.right} y2={height - pad.bottom} stroke="#334155" />
          <line x1={pad.left} y1={pad.top} x2={pad.left} y2={height - pad.bottom} stroke="#334155" />
          <text x={8} y={16} fill="#94a3b8" fontSize="10">{unit}</text>
          {sizes.map((n) => (
            <text key={n} x={xAt(n)} y={height - 10} fill="#94a3b8" fontSize="10" textAnchor="middle">{n / 1000}k</text>
          ))}
          {series.map((item) => {
            const commands: string[] = [];
            let drawing = false;
            item.points.forEach((point) => {
              if (point.median == null) {
                drawing = false;
                return;
              }
              const dashedFeeGap = metric === "valid_fee" && point.invalid > 0 && point.included < point.seeds;
              if (dashedFeeGap) drawing = false;
              commands.push(`${drawing ? "L" : "M"}${xAt(point.n)},${yAt(point.median)}`);
              drawing = !dashedFeeGap;
            });
            const minerInvalid = item.id === "miner" && metric === "utilization_pct" && item.points.some((point) => point.invalid > 0);
            return (
              <g key={item.id}>
                <path d={commands.join(" ")} fill="none" stroke={item.color} strokeWidth="2" strokeDasharray={minerInvalid ? "5 4" : undefined} />
                {item.points.map((point) => point.median == null ? (
                  <text key={`${item.id}-${point.n}-gap`} x={xAt(point.n)} y={height - pad.bottom - 8} fill="#fda4af" fontSize="9" textAnchor="middle">{point.invalid > 0 ? "invalid" : point.failed > 0 ? "failed" : "N/A"}</text>
                ) : (
                  <g key={`${item.id}-${point.n}`}>
                    {point.min != null && point.max != null ? <line x1={xAt(point.n)} y1={yAt(point.min)} x2={xAt(point.n)} y2={yAt(point.max)} stroke={item.color} strokeOpacity="0.7" /> : null}
                    <circle cx={xAt(point.n)} cy={yAt(point.median)} r="3.5" fill={point.invalid > 0 && metric === "valid_fee" ? "none" : item.color} stroke={item.color}>
                      <title>{`${item.label}, n=${point.n}: median ${point.median} ${unit}; min ${point.min}; max ${point.max}; ${point.included} of ${point.seeds} measured; invalid ${point.invalid}; failed ${point.failed}; unavailable ${point.unavailable}`}</title>
                    </circle>
                  </g>
                ))}
              </g>
            );
          })}
        </svg>
      )}
      <p className="mt-2 flex flex-wrap gap-3 text-[11px] text-slate-600">
        {STRATEGIES.map((item) => <span key={item.id} style={{ color: item.color }}>{item.label}</span>)}
      </p>
    </article>
  );
}

function cell(value: number | null | undefined, digits = 3): string {
  if (value == null || Number.isNaN(value)) return "N/A";
  return value.toLocaleString("en-US", { maximumFractionDigits: digits });
}

export function ScalabilityPanel() {
  const [catalog, setCatalog] = useState<ScalabilityCatalog | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [plan, setPlan] = useState("mixed");
  useEffect(() => {
    let closed = false;
    getScalabilityBenchmark()
      .then((next) => {
        if (closed) return;
        setCatalog(next);
        if (next.plans?.includes("mixed")) setPlan("mixed");
        else if (next.plans?.length) setPlan(next.plans[0]);
      })
      .catch((reason: unknown) => {
        if (!closed) setError(reason instanceof Error ? reason.message : "The scalability records could not be loaded.");
      });
    return () => {
      closed = true;
    };
  }, []);
  const rows = (catalog?.rows || []).filter((row) => row.plan === plan);
  return (
    <section className="space-y-4">
      <p className="text-sm font-medium text-slate-900">Scalability Benchmark: 1,000,000 vB grid</p>
      <p className="max-w-3xl text-sm leading-6 text-slate-600">{catalog?.dataset_identity || "These charts use the recorded hybrid scalability grid only. Capacity for this grid is 1,000,000 vB. They are not the historical log and not the Sipa mempool dump."} Phase-2 scalability is a separate 50,000 vB experiment on Research results. The two grids are not combined. This page does not follow the dataset selector.</p>
      {error ? <p className="text-sm text-rose-800" role="alert">{error}</p> : null}
      {!catalog && !error ? <p className="text-sm text-slate-600" role="status">Loading the recorded scalability grid.</p> : null}
      {catalog && !catalog.available ? <p className="text-sm text-amber-900">{catalog.reason}</p> : null}
      {catalog?.available ? (
        <>
          <p className="text-xs leading-5 text-slate-600">
            Source {catalog.source_file}. Capacity {catalog.capacity_vb?.toLocaleString("en-US")} vB.
            {" "}Seeds {catalog.seeds?.join(", ") || "not recorded"}.
            {" "}Recorded pool sizes {catalog.sizes_recorded?.join(", ")}.
            {" "}Not in this experiment: {catalog.sizes_not_recorded?.length ? catalog.sizes_not_recorded.join(", ") : "none of the requested sizes"}.
            {" "}{catalog.repetitions} {catalog.aggregation} {catalog.selection_seconds} {catalog.peak_memory}
          </p>
          <label className="block text-sm text-slate-700">
            Graph structure
            <select className="ml-2 rounded-md border border-slate-300 bg-white px-2 py-1" value={plan} onChange={(event) => setPlan(event.target.value)}>
              {(catalog.plans || []).map((item) => <option key={item} value={item}>{item}</option>)}
            </select>
          </label>
          <div className="grid gap-3">
            {CHARTS.map((chart) => (
              <LineChart key={chart.metric} title={chart.title} unit={chart.unit} note={chart.note} plan={plan} rows={catalog.rows || []} metric={chart.metric} />
            ))}
          </div>
          <div className="overflow-x-auto rounded-lg border border-slate-200">
            <table className="w-full min-w-[72rem] text-left text-xs">
              <thead className="bg-slate-50 uppercase tracking-wide text-slate-600">
                <tr>
                  {["Plan", "Pool", "Seed", "Capacity", "Run", "Algorithm", "Validation", "Tx", "vB", "Utilization", "Valid fee", "Attempted raw fee", "Selection s", "Construction s", "Selection tx/s", "Builder tx/s", "Tracemalloc peak", "RSS"].map((heading) => (
                    <th key={heading} className="px-2 py-2 font-medium">{heading}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.flatMap((row) => STRATEGIES.map((strategy) => {
                  const item = row.strategies?.[strategy.id];
                  const invalid = item?.validation_status === "fail" || item?.status === "invalid_selection";
                  return (
                    <tr key={`${row.plan}-${row.n}-${row.seed}-${strategy.id}`} className="border-t border-slate-200">
                      <td className="px-2 py-2">{row.plan}</td>
                      <td className="px-2 py-2 font-mono">{row.n}</td>
                      <td className="px-2 py-2 font-mono">{row.seed}</td>
                      <td className="px-2 py-2 font-mono">{row.capacity_vb}</td>
                      <td className="px-2 py-2">{row.status}</td>
                      <td className="px-2 py-2" style={{ color: strategy.color }}>{strategy.label}</td>
                      <td className="px-2 py-2">{item?.status === "failed" ? "failed" : item?.validation_status || "N/A"}</td>
                      <td className="px-2 py-2 font-mono">{cell(item?.tx_count, 0)}</td>
                      <td className="px-2 py-2 font-mono">{cell(item?.total_size, 0)}</td>
                      <td className="px-2 py-2 font-mono">{item?.capacity_utilization == null ? "N/A" : `${(item.capacity_utilization * 100).toFixed(4)}%${invalid ? " unvalidated" : ""}`}</td>
                      <td className="px-2 py-2 font-mono">{invalid ? "N/A" : cell(item?.total_fee_satoshis, 0)}</td>
                      <td className="px-2 py-2 font-mono">{invalid ? `${cell(item?.reported_fee_satoshis, 0)} unvalidated` : "—"}</td>
                      <td className="px-2 py-2 font-mono">{cell(item?.selection_seconds, 6)}</td>
                      <td className="px-2 py-2 font-mono">{cell(item?.end_to_end_seconds, 6)}</td>
                      <td className="px-2 py-2 font-mono">{cell(selectionThroughput(item), 3)}</td>
                      <td className="px-2 py-2 font-mono">{cell(builderThroughput(item), 3)}</td>
                      <td className="px-2 py-2 font-mono">{cell(item?.peak_traced_bytes, 0)}</td>
                      <td className="px-2 py-2 font-mono">{cell(item?.rss_after_bytes, 0)}</td>
                    </tr>
                  );
                }))}
              </tbody>
            </table>
          </div>
        </>
      ) : null}
    </section>
  );
}

export type { ScalePoint };
