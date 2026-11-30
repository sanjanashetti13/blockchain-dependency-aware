import { useState } from "react";
import { getDatasetRun } from "./api";
import { formatCount, packWinner, type DatasetRun } from "./demoView";

const DATASETS = [
  { id: "mempoolscape", label: "MempoolScape" },
  { id: "lifecycle", label: "Mempool Lifecycle" },
] as const;

function Cell({ value }: { value: string | number | boolean | null }) {
  if (typeof value === "number") return <>{formatCount(value)}</>;
  if (value == null) return <>Unavailable</>;
  const text = String(value);
  return <>{text.length > 18 ? `${text.slice(0, 8)}…${text.slice(-6)}` : text}</>;
}

function Table({ columns, rows }: { columns: string[]; rows: Record<string, string | number | boolean | null>[] }) {
  if (!rows.length) return <p className="text-sm text-slate-600">No rows in this result.</p>;
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[640px] text-left text-sm">
        <thead className="text-xs uppercase tracking-wide text-slate-500">
          <tr>
            {columns.map((column) => <th key={column} className="py-2 pr-3 font-medium">{column}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={index} className="border-t border-slate-100">
              {columns.map((column) => <td key={column} className="py-2 pr-3 text-slate-800"><Cell value={row[column] ?? null} /></td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function DemoPanel() {
  const [active, setActive] = useState<(typeof DATASETS)[number]["id"]>("mempoolscape");
  const [result, setResult] = useState<DatasetRun | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [running, setRunning] = useState(false);

  async function run(dataset: (typeof DATASETS)[number]["id"]) {
    setActive(dataset);
    setRunning(true);
    setError(null);
    setResult(null);
    try {
      setResult(await getDatasetRun(dataset));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunning(false);
    }
  }

  const mlColumns = result ? Object.keys(result.ml_pack.selected_shown[0] ?? {}) : [];
  const feeColumns = result ? Object.keys(result.fee_rate_pack.selected_shown[0] ?? {}) : [];

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap gap-2">
        {DATASETS.map((item) => (
          <button
            key={item.id}
            type="button"
            className={`rounded-md px-3 py-2 text-sm ${active === item.id ? "bg-slate-900 text-white" : "bg-white text-slate-800 ring-1 ring-slate-200"}`}
            disabled={running}
            onClick={() => void run(item.id)}
          >
            {item.label}
          </button>
        ))}
      </div>
      {running ? <p className="text-sm text-slate-600" role="status">Training XGBoost on a sample and packing a block.</p> : null}
      {error ? <p className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-900" role="alert">{error}</p> : null}
      {!result && !running && !error ? <p className="text-sm text-slate-600">Choose a dataset. The run reads a sample, trains XGBoost, and packs that sample into 100,000 size units.</p> : null}
      {result ? (
        <>
          <section className="grid gap-3 sm:grid-cols-3">
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <p className="text-xs uppercase tracking-wide text-slate-500">{result.model}</p>
              <p className="mt-1 text-lg font-semibold text-slate-950">{result.metric_value.toLocaleString("en-US")}</p>
              <p className="text-xs text-slate-600">{result.metric_name}</p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <p className="text-xs uppercase tracking-wide text-slate-500">XGBoost pack fee</p>
              <p className="mt-1 text-lg font-semibold text-slate-950">{formatCount(result.ml_pack.total_fee)}</p>
              <p className="text-xs text-slate-600">{formatCount(result.ml_pack.total_size)} of {formatCount(result.ml_pack.capacity)} size</p>
            </div>
            <div className="rounded-lg border border-slate-200 bg-white p-4">
              <p className="text-xs uppercase tracking-wide text-slate-500">Fee-rate pack fee</p>
              <p className="mt-1 text-lg font-semibold text-slate-950">{formatCount(result.fee_rate_pack.total_fee)}</p>
              <p className="text-xs text-slate-600">{formatCount(result.fee_rate_pack.total_size)} of {formatCount(result.fee_rate_pack.capacity)} size</p>
            </div>
          </section>
          <p className="text-sm text-slate-700">{packWinner(result)} Trained on {formatCount(result.rows_trained)} rows, scored {formatCount(result.rows_scored)}.</p>
          <section className="rounded-lg border border-slate-200 bg-white p-4">
            <h2 className="text-sm font-medium text-slate-900">Scored rows</h2>
            <div className="mt-3"><Table columns={result.columns} rows={result.preview} /></div>
          </section>
          <section className="rounded-lg border border-slate-200 bg-white p-4">
            <h2 className="text-sm font-medium text-slate-900">XGBoost selection</h2>
            <div className="mt-3"><Table columns={mlColumns} rows={result.ml_pack.selected_shown} /></div>
          </section>
          <section className="rounded-lg border border-slate-200 bg-white p-4">
            <h2 className="text-sm font-medium text-slate-900">Fee-rate selection</h2>
            <div className="mt-3"><Table columns={feeColumns} rows={result.fee_rate_pack.selected_shown} /></div>
          </section>
        </>
      ) : null}
    </div>
  );
}
