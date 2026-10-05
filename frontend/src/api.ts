export type LiveTx = {
  txid: string;
  fee?: number;
  fee_rate?: number | null;
  size?: number;
  weight?: number;
  value?: number;
  found_at?: string;
  rank_score?: number | null;
  predicted_waittime?: number | null;
  final_score?: number | null;
};

export type MempoolStats = {
  count?: number;
  vsize?: number;
  total_fee?: number;
  rolling_count?: number;
  ws_connected?: boolean;
  generation?: number;
  bootstrap_complete?: boolean;
  last_added?: number;
  max_pool?: number;
  ingest_live?: boolean;
  ingest_age_seconds?: number | null;
  filling?: boolean;
};

export type BlockPayload = {
  name: string;
  tx_count: number;
  total_size: number;
  fill_pct: number;
  miner_incentive: number;
  avg_latency: number;
  avg_fee_rate: number;
  preview: LiveTx[];
};

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const getMempool = () =>
  api<{ transactions: LiveTx[]; stats: MempoolStats; frozen_count: number }>("/api/mempool?limit=200");

export const freezeSnapshot = () => api<{ ok: boolean; count: number; frozen_at: string }>("/api/freeze", { method: "POST" });

export const clearFreeze = () => api<{ ok: boolean }>("/api/freeze/clear", { method: "POST" });

export const getFrozen = () => api<{ count: number; frozen_at: string | null }>("/api/frozen");

export const buildBlock = (kind: "miner" | "ai" | "optimize", blockSize: number) =>
  api<BlockPayload>(`/api/blocks/${kind}`, {
    method: "POST",
    body: JSON.stringify({ block_size_bytes: blockSize }),
  });

export const listBlocks = () => api<Record<string, BlockPayload>>("/api/blocks");

export function liveSocketUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss" : "ws";
  return `${proto}://${window.location.host}/ws/live`;
}
