import type { CompareBlock } from "./freezeView";
import { MEASUREMENT_NOTES, performanceRows } from "./performanceView";

export function PerformancePanel({
  datasetLabel,
  datasetDetail,
  limitation,
  miner,
  ai,
}: {
  datasetLabel: string;
  datasetDetail: string;
  limitation?: string | null;
  miner?: CompareBlock;
  ai?: CompareBlock;
}) {
  const rows = performanceRows(miner, undefined, ai);
  const primary = rows.filter((row) => row.group === "primary");
  const technical = rows.filter((row) => row.group === "technical");
  return (
    <section className="space-y-4">
      <p className="text-sm font-medium text-slate-100">{datasetLabel}</p>
      <p className="max-w-3xl text-sm leading-6 text-slate-400">{datasetDetail}</p>
      {limitation ? <p className="max-w-3xl text-sm leading-6 text-amber-100">{limitation}</p> : null}
      <div className="overflow-x-auto rounded-lg border border-slate-800">
        <table className="w-full min-w-[52rem] text-left text-sm">
          <thead className="bg-[#0c1a33] text-xs uppercase tracking-wide text-slate-400">
            <tr>
              <th className="px-3 py-2 font-medium">Metric</th>
              <th className="px-3 py-2 font-medium text-amber-200">Miner Block</th>
              <th className="px-3 py-2 font-medium text-cyan-200">AI Block</th>
            </tr>
          </thead>
          <tbody>
            {primary.map((row) => (
              <tr key={row.metric} className="border-t border-slate-800 align-top">
                <th className="px-3 py-3 text-left font-medium text-slate-100" title={row.hint}>{row.metric}</th>
                <td className="px-3 py-3 font-mono text-slate-200">{row.miner}</td>
                <td className="px-3 py-3 font-mono text-slate-200">{row.ai}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <details className="rounded-lg border border-slate-800 bg-[#0c1a33] p-4 text-sm leading-6 text-slate-300">
        <summary className="cursor-pointer font-medium text-slate-50">Technical diagnostics</summary>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full min-w-[52rem] text-left text-sm">
            <tbody>
              {technical.map((row) => (
                <tr key={row.metric} className="border-t border-slate-800 align-top">
                  <th className="px-3 py-3 text-left font-medium text-slate-100" title={row.hint}>{row.metric}</th>
                  <td className="px-3 py-3 font-mono text-slate-200">{row.miner}</td>
                  <td className="px-3 py-3 font-mono text-slate-200">{row.ai}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-slate-400">Python-traced memory is not recorded on these dashboard builds.</p>
        <ul className="mt-3 list-disc space-y-1 pl-5 text-xs text-slate-400">
          {MEASUREMENT_NOTES.map((note) => <li key={note}>{note}</li>)}
        </ul>
      </details>
    </section>
  );
}
