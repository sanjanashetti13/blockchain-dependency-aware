import { BUILDER_ORDER, feeBars, mean, numericRuns, percentChange, quartiles, type ExperimentRun } from "./researchView";

const LABELS: Record<string, string> = {
  miner: "Miner",
  ai: "Legacy AI",
  optimize: "Optimized",
  dependency_fee: "Dep. fee",
  dependency_ml: "Dep. AI",
};

const COLORS = ["#38bdf8", "#a78bfa", "#fbbf24", "#86efac", "#fb7185"];

function BarChart({ title, rows, note }: { title: string; rows: { label: string; value: number | null; n: number }[]; note?: string }) {
  const width = 560;
  const height = 180;
  const max = Math.max(1, ...rows.map((row) => row.value || 0));
  return (
    <figure className="rounded-md border border-stone-800 p-3">
      <figcaption className="text-xs text-stone-400">{title}</figcaption>
      <svg viewBox={`0 0 ${width} ${height}`} className="mt-2 w-full">
        {rows.map((row, index) => {
          const bar = row.value == null ? 0 : (row.value / max) * 120;
          const x = 20 + index * 108;
          return (
            <g key={row.label}>
              <rect x={x} y={140 - bar} width="48" height={bar} fill={row.value == null ? "#44403c" : COLORS[index] || "#38bdf8"} />
              <text x={x} y="158" fill="#a8a29e" fontSize="9">
                {row.label}
              </text>
              <text x={x} y={132 - bar} fill="#e7e5e4" fontSize="9">
                {row.value == null ? "n/a" : row.value.toFixed(1)}
              </text>
            </g>
          );
        })}
      </svg>
      <p className="text-[11px] text-stone-500">
        {note || `Runs used: ${rows.map((row) => `${row.label} ${row.n}`).join(" · ")}. Missing or unreliable values are omitted, not drawn as zero.`}
      </p>
    </figure>
  );
}

function scale(value: number, min: number, max: number, start: number, span: number): number {
  if (max === min) return start + span / 2;
  return start + ((value - min) / (max - min)) * span;
}

function SourceCharts({ title, note, runs }: { title: string; note: string; runs: ExperimentRun[] }) {
  const fees = feeBars(runs);
  const utilization = BUILDER_ORDER.map((builder) => {
    const values = numericRuns(runs, "fill_pct", builder);
    return { label: LABELS[builder], value: mean(values), n: values.length };
  });
  const runtime = BUILDER_ORDER.map((builder) => {
    const values = numericRuns(runs, "duration_seconds", builder);
    return { label: LABELS[builder], value: mean(values), n: values.length };
  });
  const minerFee = fees.find((row) => row.builder === "miner")?.value ?? null;
  const feeMax = Math.max(1, ...fees.map((row) => row.value || 0));
  const timeMax = Math.max(1e-9, ...runtime.map((row) => row.value || 0));
  const sizes = [...new Set(runs.map((run) => run.snapshot_transactions).filter((value): value is number => typeof value === "number"))].sort((a, b) => a - b);
  const runtimeSeries = BUILDER_ORDER.map((builder) => ({
    builder,
    points: sizes
      .map((size) => ({ x: size, y: mean(numericRuns(runs.filter((run) => run.snapshot_transactions === size), "duration_seconds", builder)) }))
      .filter((point): point is { x: number; y: number } => point.y != null),
  }));
  const memorySeries = BUILDER_ORDER.map((builder) => ({
    builder,
    points: sizes
      .map((size) => ({ x: size, y: mean(numericRuns(runs.filter((run) => run.snapshot_transactions === size), "peak_memory_bytes", builder)) }))
      .filter((point): point is { x: number; y: number } => point.y != null),
  }));
  const boxes = BUILDER_ORDER.map((builder) => {
    const values = runs
      .filter((run) => run.builder === builder && run.status === "success" && run.total_fee_reliable && typeof run.total_fee_satoshis === "number")
      .map((run) => run.total_fee_satoshis as number);
    return { label: LABELS[builder], stats: quartiles(values), n: values.length };
  });
  const tradeoff = runs.filter(
    (run) => run.status === "success" && run.total_fee_reliable && typeof run.total_fee_satoshis === "number" && typeof run.duration_seconds === "number",
  );
  const coverageRuns = [...runs.reduce((map, run) => {
    const key = run.experiment_id || run.run_id;
    if (!map.has(key) && typeof run.complete_inputs === "number") map.set(key, run);
    return map;
  }, new Map<string, ExperimentRun>()).values()];
  const runtimeYs = runtimeSeries.flatMap((series) => series.points.map((point) => point.y));
  const memoryYs = memorySeries.flatMap((series) => series.points.map((point) => point.y));
  const boxMax = Math.max(1, ...boxes.flatMap((row) => (row.stats ? [row.stats.max] : [])));
  const tradeX = tradeoff.map((run) => run.duration_seconds as number);
  const tradeY = tradeoff.map((run) => run.total_fee_satoshis as number);

  return (
    <section className="space-y-3 rounded-lg border border-stone-800 p-4">
      <div>
        <h2 className="text-sm font-medium text-stone-200">{title}</h2>
        <p className="mt-1 text-xs text-stone-500">
          {note} {runs.length} run{runs.length === 1 ? "" : "s"}. Sample counts are on each chart. A missing measurement is omitted.
        </p>
      </div>
      {runs.length === 0 ? <p className="text-sm text-stone-500">No experiment runs have been saved yet.</p> : null}
      <div className="grid gap-3 lg:grid-cols-2">
        <BarChart title="Mean total fees (satoshis)" rows={fees.map((row) => ({ label: LABELS[row.builder], value: row.value, n: row.n }))} />
        <BarChart title="Mean capacity utilization (%)" rows={utilization} />
        <figure className="rounded-md border border-stone-800 p-3">
          <figcaption className="text-xs text-stone-400">Fees and runtime, each scaled to its own series</figcaption>
          <svg viewBox="0 0 560 180" className="mt-2 w-full">
            {fees.map((row, index) => {
              const feeBar = row.value == null ? 0 : (row.value / feeMax) * 100;
              const timeBar = runtime[index].value == null ? 0 : ((runtime[index].value || 0) / timeMax) * 100;
              const x = 24 + index * 108;
              return (
                <g key={row.builder}>
                  <rect x={x} y={130 - feeBar} width="22" height={feeBar} fill="#38bdf8" />
                  <rect x={x + 26} y={130 - timeBar} width="22" height={timeBar} fill="#fbbf24" />
                  <text x={x} y="150" fill="#a8a29e" fontSize="9">{LABELS[row.builder]}</text>
                </g>
              );
            })}
          </svg>
          <p className="text-[11px] text-stone-500">Blue is mean fee and amber is mean runtime. The two bars do not share a unit, so bar height is each series divided by its own maximum.</p>
        </figure>
        <figure className="rounded-md border border-stone-800 p-3">
          <figcaption className="text-xs text-stone-400">Mean runtime versus snapshot transaction count</figcaption>
          <svg viewBox="0 0 560 180" className="mt-2 w-full">
            {runtimeSeries.map((series, index) => (
              <polyline
                key={series.builder}
                fill="none"
                stroke={COLORS[index]}
                strokeWidth="2"
                points={series.points.map((point) => `${scale(point.x, sizes[0] || 0, sizes[sizes.length - 1] || 1, 36, 490)},${scale(point.y, 0, Math.max(...runtimeYs, 1), 140, -110)}`).join(" ")}
              />
            ))}
          </svg>
          <p className="text-[11px] text-stone-500">{runtimeYs.length ? `${sizes.length} snapshot sizes.` : "No successful runs have both a size and a runtime."} This is not a fitted scalability law.</p>
        </figure>
        <figure className="rounded-md border border-stone-800 p-3">
          <figcaption className="text-xs text-stone-400">Mean peak memory versus snapshot transaction count</figcaption>
          <svg viewBox="0 0 560 180" className="mt-2 w-full">
            {memorySeries.map((series, index) => (
              <polyline
                key={series.builder}
                fill="none"
                stroke={COLORS[index]}
                strokeWidth="2"
                points={series.points.map((point) => `${scale(point.x, sizes[0] || 0, sizes[sizes.length - 1] || 1, 36, 490)},${scale(point.y, 0, Math.max(...memoryYs, 1), 140, -110)}`).join(" ")}
              />
            ))}
          </svg>
          <p className="text-[11px] text-stone-500">{memoryYs.length ? "Bytes from tracemalloc while that builder ran." : "No saved run has a peak-memory measurement."} Builders without a measurement are omitted.</p>
        </figure>
        <figure className="rounded-md border border-stone-800 p-3">
          <figcaption className="text-xs text-stone-400">Fee distribution across saved runs</figcaption>
          <svg viewBox="0 0 560 180" className="mt-2 w-full">
            {boxes.map((row, index) => {
              if (!row.stats) return null;
              const x = 40 + index * 108;
              const y = (value: number) => 150 - (value / boxMax) * 120;
              return (
                <g key={row.label}>
                  <line x1={x + 16} y1={y(row.stats.min)} x2={x + 16} y2={y(row.stats.max)} stroke="#a8a29e" />
                  <rect x={x} y={y(row.stats.q3)} width="32" height={Math.max(1, y(row.stats.q1) - y(row.stats.q3))} fill={COLORS[index]} opacity="0.8" />
                  <line x1={x} y1={y(row.stats.median)} x2={x + 32} y2={y(row.stats.median)} stroke="#e7e5e4" />
                  <text x={x} y="168" fill="#a8a29e" fontSize="9">{row.label} n={row.n}</text>
                </g>
              );
            })}
          </svg>
          <p className="text-[11px] text-stone-500">Whiskers are the minimum and maximum reliable fee. The box is the first and third quartile. A missing box means that builder has no reliable fee in the saved runs.</p>
        </figure>
        <figure className="rounded-md border border-stone-800 p-3">
          <figcaption className="text-xs text-stone-400">Fee revenue versus construction runtime</figcaption>
          <svg viewBox="0 0 560 180" className="mt-2 w-full">
            {tradeoff.map((run) => (
              <circle
                key={run.run_id}
                cx={scale(run.duration_seconds as number, Math.min(...tradeX, 0), Math.max(...tradeX, 1), 36, 490)}
                cy={scale(run.total_fee_satoshis as number, 0, Math.max(...tradeY, 1), 140, -110)}
                r="3.5"
                fill={COLORS[BUILDER_ORDER.indexOf(run.builder as (typeof BUILDER_ORDER)[number])] || "#a8a29e"}
              />
            ))}
          </svg>
          <p className="text-[11px] text-stone-500">{tradeoff.length} successful runs with a reliable fee and a runtime. Each point is one saved run.</p>
        </figure>
        <figure className="rounded-md border border-stone-800 p-3">
          <figcaption className="text-xs text-stone-400">Dependency input coverage by experiment</figcaption>
          <svg viewBox="0 0 560 180" className="mt-2 w-full">
            {coverageRuns.slice(0, 12).map((run, index) => {
              if (typeof run.partial_inputs !== "number" || typeof run.unavailable_inputs !== "number") return null;
              const complete = run.complete_inputs as number;
              const partial = run.partial_inputs;
              const unavailable = run.unavailable_inputs;
              const total = Math.max(1, complete + partial + unavailable);
              const x = 16 + index * 44;
              return (
                <g key={run.experiment_id || run.run_id}>
                  <rect x={x} y={140 - (complete / total) * 110} width="16" height={(complete / total) * 110} fill="#86efac" />
                  <rect x={x + 16} y={140 - (partial / total) * 110} width="12" height={(partial / total) * 110} fill="#fbbf24" />
                  <rect x={x + 28} y={140 - (unavailable / total) * 110} width="12" height={(unavailable / total) * 110} fill="#78716c" />
                </g>
              );
            })}
          </svg>
          <p className="text-[11px] text-stone-500">{coverageRuns.length} experiments with coverage counts. Green, amber, and gray are complete, partial, and unavailable. One experiment is counted once.</p>
        </figure>
      </div>
      <div className="overflow-x-auto">
        <table className="min-w-full text-left text-sm">
          <thead className="text-xs text-stone-500">
            <tr>
              <th className="px-2 py-1">Builder</th>
              <th className="px-2 py-1">Mean fee</th>
              <th className="px-2 py-1">Runs</th>
              <th className="px-2 py-1">Change vs Miner</th>
            </tr>
          </thead>
          <tbody>
            {fees.map((row) => (
              <tr key={row.builder} className="border-t border-stone-800">
                <td className="px-2 py-1">{LABELS[row.builder]}</td>
                <td className="px-2 py-1 font-mono">{row.value == null ? "—" : row.value.toFixed(1)}</td>
                <td className="px-2 py-1">{row.n}</td>
                <td className="px-2 py-1 font-mono">
                  {row.builder === "miner" ? "Baseline" : percentChange(row.value, minerFee) == null ? "—" : `${percentChange(row.value, minerFee)?.toFixed(1)}%`}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}

export function ExperimentPanel({ runs }: { runs: ExperimentRun[] }) {
  const real = runs.filter((run) => run.source === "frozen_snapshot" || run.source === "real");
  const synthetic = runs.filter((run) => run.source === "synthetic");
  const known = new Set([...real, ...synthetic]);
  const other = runs.filter((run) => !known.has(run));
  const groups = [
    real.length
      ? { title: "Frozen snapshots", note: "Captured from the live pool. These are not synthetic results.", rows: real }
      : null,
    synthetic.length
      ? { title: "Synthetic workloads", note: "Generated frames. These are not live mempool observations.", rows: synthetic }
      : null,
    other.length
      ? { title: "Unlabeled source", note: "These rows have no recognized source and are kept separate.", rows: other }
      : null,
  ].filter((group): group is { title: string; note: string; rows: ExperimentRun[] } => group != null);
  return (
    <section className="space-y-4">
      <div>
        <h2 className="text-sm font-medium text-stone-200">Saved experiment results</h2>
        <p className="mt-1 text-xs text-stone-500">
          {runs.length} stored run{runs.length === 1 ? "" : "s"}. Real snapshots and synthetic workloads are charted separately.
        </p>
      </div>
      {groups.length === 0 ? <p className="text-sm text-stone-500">No experiment runs have been saved yet.</p> : null}
      {groups.map((group) => (
        <SourceCharts key={group.title} title={group.title} note={group.note} runs={group.rows} />
      ))}
    </section>
  );
}
