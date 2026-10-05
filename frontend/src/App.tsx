import { useCallback, useEffect, useMemo, useState } from "react";
import {
  buildBlock,
  clearFreeze,
  freezeSnapshot,
  getFrozen,
  getMempool,
  liveSocketUrl,
  type BlockPayload,
  type LiveTx,
  type MempoolStats,
} from "./api";

function fmt(n: number | null | undefined, digits = 2): string {
  if (n == null || Number.isNaN(n)) return "—";
  return n.toLocaleString(undefined, { maximumFractionDigits: digits });
}

function shortTx(txid: string): string {
  if (!txid) return "—";
  if (txid.length <= 16) return txid;
  return `${txid.slice(0, 8)}…${txid.slice(-6)}`;
}

function ageLabel(iso?: string): string {
  if (!iso) return "just now";
  const t = Date.parse(iso);
  if (Number.isNaN(t)) return "just now";
  const sec = Math.max(0, (Date.now() - t) / 1000);
  if (sec < 2) return "now";
  if (sec < 60) return `${sec.toFixed(0)}s`;
  return `${(sec / 60).toFixed(1)}m`;
}

export default function App() {
  const [txs, setTxs] = useState<LiveTx[]>([]);
  const [stats, setStats] = useState<MempoolStats>({});
  const [pool, setPool] = useState(0);
  const [wsOk, setWsOk] = useState(false);
  const [socketLive, setSocketLive] = useState(false);
  const [frozenCount, setFrozenCount] = useState(0);
  const [frozenAt, setFrozenAt] = useState<string | null>(null);
  const [blockSize, setBlockSize] = useState(1_000_000);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [blocks, setBlocks] = useState<Record<string, BlockPayload>>({});
  const [query, setQuery] = useState("");

  const applySnapshot = useCallback((payload: {
    transactions?: LiveTx[];
    stats?: MempoolStats;
    pool?: number;
    ws_connected?: boolean;
  }) => {
    if (payload.transactions) setTxs(payload.transactions);
    if (payload.stats) setStats(payload.stats);
    if (typeof payload.pool === "number") setPool(payload.pool);
    else if (payload.stats?.rolling_count != null) setPool(payload.stats.rolling_count);
    if (typeof payload.ws_connected === "boolean") setWsOk(payload.ws_connected);
  }, []);

  useEffect(() => {
    let closed = false;
    getMempool()
      .then((data) => {
        if (closed) return;
        applySnapshot({
          transactions: data.transactions,
          stats: data.stats,
          pool: data.stats.rolling_count,
          ws_connected: data.stats.ws_connected,
        });
        setFrozenCount(data.frozen_count);
      })
      .catch((err: Error) => setError(err.message));

    getFrozen()
      .then((f) => {
        setFrozenCount(f.count);
        setFrozenAt(f.frozen_at);
      })
      .catch(() => undefined);

    let sock: WebSocket | null = null;
    let retries = 0;
    let reconnectTimer: number | undefined;

    const connect = () => {
      if (closed) return;
      sock = new WebSocket(liveSocketUrl());
      sock.onopen = () => {
        retries = 0;
        setSocketLive(true);
      };
      sock.onclose = () => {
        setSocketLive(false);
        if (closed) return;
        const wait = Math.min(8000, 400 * 2 ** retries);
        retries += 1;
        reconnectTimer = window.setTimeout(connect, wait);
      };
      sock.onerror = () => {
        sock?.close();
      };
      sock.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          applySnapshot(msg);
        } catch {
          /* ignore */
        }
      };
    };
    connect();

    const poll = window.setInterval(() => {
      if (sock && sock.readyState === WebSocket.OPEN) return;
      getMempool()
        .then((data) =>
          applySnapshot({
            transactions: data.transactions,
            stats: data.stats,
            pool: data.stats.rolling_count,
            ws_connected: data.stats.ws_connected,
          }),
        )
        .catch(() => undefined);
    }, 1500);

    return () => {
      closed = true;
      if (reconnectTimer) window.clearTimeout(reconnectTimer);
      sock?.close();
      window.clearInterval(poll);
    };
  }, [applySnapshot]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return txs;
    return txs.filter((tx) => (tx.txid || "").toLowerCase().includes(q));
  }, [txs, query]);

  async function run(label: string, fn: () => Promise<void>) {
    setBusy(label);
    setError(null);
    try {
      await fn();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  }

  return (
    <div className="mx-auto max-w-7xl px-4 py-6 space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-xs uppercase tracking-[0.2em] text-cyan-300/80">Block construction</p>
          <h1 className="mt-1 text-3xl font-semibold text-white">Live Bitcoin mempool</h1>
          <p className="mt-1 text-sm text-slate-400">
            Freeze your pool, then build miner / AI / optimized blocks from that freeze.
          </p>
        </div>
        <div className="flex items-center gap-3 text-sm">
          <StatusDot ok={socketLive} label={socketLive ? "UI socket" : "UI reconnecting"} />
          <StatusDot
            ok={Boolean(stats.ingest_live)}
            label={
              stats.ingest_live
                ? wsOk
                  ? "mempool live"
                  : "REST ingest"
                : "ingest stalled — retrying"
            }
          />
        </div>
      </header>

      <section className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <Kpi
          label="Your txs"
          value={fmt(pool, 0)}
          hint={
            stats.last_added
              ? `+${fmt(stats.last_added, 0)} just in · freeze uses this pool`
              : stats.filling
                ? `filling toward ${fmt(stats.count, 0)} on the network`
                : stats.ingest_live
                  ? "live pool · freeze uses this count"
                  : pool > 0
                    ? "waiting on mempool APIs"
                    : "filling from mempool"
          }
        />
        <Kpi
          label="Bitcoin mempool"
          value={fmt(stats.count, 0)}
          hint="pending on the network"
        />
        <Kpi
          label="Frozen txs"
          value={frozenCount ? fmt(frozenCount, 0) : "—"}
          hint={frozenCount ? `locked at ${frozenAt ? frozenAt.slice(11, 19) : "—"} UTC` : "click Freeze, then Build"}
        />
      </section>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
          {error}
        </div>
      )}

      <section className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 shadow-xl shadow-cyan-500/5">
        <div className="flex flex-wrap items-center gap-3">
          <button
            className="rounded-lg bg-cyan-400 px-4 py-2 text-sm font-semibold text-slate-950 hover:bg-cyan-300 disabled:opacity-50"
            disabled={busy !== null || pool === 0}
            onClick={() =>
              run("freeze", async () => {
                const res = await freezeSnapshot();
                setFrozenCount(res.count);
                setFrozenAt(res.frozen_at);
                setBlocks({});
              })
            }
          >
            {busy === "freeze" ? "Freezing…" : `Freeze ${fmt(pool, 0)} txs`}
          </button>
          <button
            className="rounded-lg border border-slate-600 px-4 py-2 text-sm text-slate-200 hover:bg-slate-800 disabled:opacity-50"
            disabled={!frozenCount || busy !== null}
            onClick={() =>
              run("clear", async () => {
                await clearFreeze();
                setFrozenCount(0);
                setFrozenAt(null);
                setBlocks({});
              })
            }
          >
            Clear freeze
          </button>
          <label className="ml-auto flex items-center gap-2 text-sm text-slate-300">
            Block size
            <input
              type="number"
              className="w-36 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-cyan-200"
              min={1}
              max={1_000_000}
              step={1000}
              value={blockSize}
              onChange={(e) => setBlockSize(Number(e.target.value) || 1)}
            />
          </label>
        </div>
        <p className="mt-3 text-xs text-slate-500">
          Build miner / AI / optimized uses the frozen count, not the table preview.
        </p>
        <div className="mt-3 flex flex-wrap gap-2">
          <BuildBtn
            label="Build miner"
            busy={busy === "miner"}
            disabled={!frozenCount || busy !== null}
            onClick={() =>
              run("miner", async () => {
                const payload = await buildBlock("miner", blockSize);
                setBlocks((prev) => ({ ...prev, miner: payload }));
              })
            }
          />
          <BuildBtn
            label="Build AI"
            busy={busy === "ai"}
            disabled={!frozenCount || busy !== null}
            onClick={() =>
              run("ai", async () => {
                const payload = await buildBlock("ai", blockSize);
                setBlocks((prev) => ({ ...prev, ai: payload }));
              })
            }
          />
          <BuildBtn
            label="Build optimized"
            busy={busy === "optimize"}
            disabled={!frozenCount || !blocks.miner || busy !== null}
            onClick={() =>
              run("optimize", async () => {
                const payload = await buildBlock("optimize", blockSize);
                setBlocks((prev) => ({ ...prev, optimized: payload }));
              })
            }
          />
        </div>
      </section>

      {Object.keys(blocks).length > 0 && (
        <section className="grid md:grid-cols-3 gap-3">
          {(["miner", "ai", "optimized"] as const).map((key) => {
            const b = blocks[key];
            if (!b) {
              return (
                <div key={key} className="rounded-2xl border border-dashed border-slate-800 p-4 text-slate-500">
                  {key} not built
                </div>
              );
            }
            return (
              <article key={key} className="rounded-2xl border border-slate-800 bg-slate-900/70 p-4">
                <h3 className="text-sm font-semibold uppercase tracking-wide text-cyan-300">{b.name}</h3>
                <dl className="mt-3 grid grid-cols-2 gap-2 text-sm">
                  <div>
                    <dt className="text-slate-500">Transactions</dt>
                    <dd className="font-mono text-white">{fmt(b.tx_count, 0)}</dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Fill</dt>
                    <dd className="font-mono text-white">{fmt(b.fill_pct, 1)}%</dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Incentive</dt>
                    <dd className="font-mono text-white">{fmt(b.miner_incentive, 1)}</dd>
                  </div>
                  <div>
                    <dt className="text-slate-500">Pred. wait</dt>
                    <dd className="font-mono text-white">{fmt(b.avg_latency, 1)}s</dd>
                  </div>
                </dl>
              </article>
            );
          })}
        </section>
      )}

      <section className="rounded-2xl border border-slate-800 bg-slate-900/50 overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 px-4 py-3">
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-300">Live preview</h2>
            <p className="text-xs text-slate-500">
              Showing {fmt(filtered.length, 0)} newest of {fmt(pool, 0)} — freeze still uses all {fmt(pool, 0)}
            </p>
          </div>
          <input
            className="w-64 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-sm"
            placeholder="Search txid…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        <div className="max-h-[540px] overflow-auto">
          <table className="min-w-full text-left text-sm">
            <thead className="sticky top-0 bg-slate-900 text-xs uppercase tracking-wide text-slate-400">
              <tr>
                <th className="px-4 py-2 font-medium">Txid</th>
                <th className="px-4 py-2 font-medium">Fee rate</th>
                <th className="px-4 py-2 font-medium">Size</th>
                <th className="px-4 py-2 font-medium">Rank</th>
                <th className="px-4 py-2 font-medium">Pred. wait</th>
                <th className="px-4 py-2 font-medium">Age</th>
              </tr>
            </thead>
            <tbody>
              {filtered.length === 0 && (
                <tr>
                  <td colSpan={6} className="px-4 py-10 text-center text-slate-500">
                    Ingesting live mempool… new transactions appear here within a second.
                  </td>
                </tr>
              )}
              {filtered.map((tx) => (
                <tr key={tx.txid} className="border-t border-slate-800/80 hover:bg-slate-800/40">
                  <td className="px-4 py-2 font-mono text-cyan-200" title={tx.txid}>
                    {shortTx(tx.txid)}
                  </td>
                  <td className="px-4 py-2 font-mono">{fmt(tx.fee_rate, 3)}</td>
                  <td className="px-4 py-2 font-mono text-slate-300">{fmt(tx.size, 0)}</td>
                  <td className="px-4 py-2 font-mono text-violet-200">{fmt(tx.rank_score, 3)}</td>
                  <td className="px-4 py-2 font-mono">{fmt(tx.predicted_waittime, 1)}</td>
                  <td className="px-4 py-2 text-slate-400">{ageLabel(tx.found_at)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}

function Kpi({ label, value, hint }: { label: string; value: string; hint: string }) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/70 px-4 py-3">
      <div className="text-xs uppercase tracking-wide text-slate-500">{label}</div>
      <div className="mt-1 font-mono text-2xl text-white">{value}</div>
      <div className="text-xs text-slate-500">{hint}</div>
    </div>
  );
}

function StatusDot({ ok, label }: { ok: boolean; label: string }) {
  return (
    <span className="inline-flex items-center gap-2 rounded-full border border-slate-700 bg-slate-900 px-3 py-1">
      <span className={`h-2 w-2 rounded-full ${ok ? "bg-emerald-400" : "bg-amber-400"}`} />
      {label}
    </span>
  );
}

function BuildBtn({
  label,
  busy,
  disabled,
  onClick,
}: {
  label: string;
  busy: boolean;
  disabled: boolean;
  onClick: () => void;
}) {
  return (
    <button
      className="rounded-lg bg-indigo-500/90 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-400 disabled:opacity-40"
      disabled={disabled}
      onClick={onClick}
    >
      {busy ? "Working…" : label}
    </button>
  );
}
