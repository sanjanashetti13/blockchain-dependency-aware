"""Measure live transaction-field availability. Prints summaries only.

Does not write payloads, change the frozen snapshot, or invent parent ids.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.error
import urllib.request


def get_json(url: str, timeout: float) -> tuple[int, object, float, int]:
    started = time.perf_counter()
    request = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "blockchain-ai-audit"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            elapsed = time.perf_counter() - started
            return response.status, json.loads(raw.decode("utf-8")), elapsed, len(raw)
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        elapsed = time.perf_counter() - started
        body: object
        try:
            body = json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            body = {"non_json_bytes": len(raw)}
        return exc.code, body, elapsed, len(raw)


def local(path: str) -> object:
    status, body, _elapsed, _size = get_json("http://127.0.0.1:8000" + path, 60)
    if status != 200:
        raise RuntimeError(f"{path} HTTP {status}")
    return body


def summarize_vin(vin: object) -> dict:
    if not isinstance(vin, list):
        return {"present": False}
    parents = 0
    vouts = 0
    coinbase = 0
    missing_parent = 0
    for item in vin:
        if not isinstance(item, dict):
            missing_parent += 1
            continue
        if item.get("is_coinbase"):
            coinbase += 1
            continue
        parent = item.get("txid")
        vout = item.get("vout")
        if parent:
            parents += 1
        else:
            missing_parent += 1
        if isinstance(vout, int) and not isinstance(vout, bool):
            vouts += 1
    return {
        "present": True,
        "count": len(vin),
        "parents_with_txid": parents,
        "vouts_int": vouts,
        "coinbase": coinbase,
        "missing_parent": missing_parent,
    }


def main() -> None:
    graph = local("/api/snapshots/89f9df63b8e142e28b9a95964f669821/graph")
    coverage = graph.get("data_coverage") or {}
    print("FROZEN_GRAPH")
    for key in (
        "total_transactions",
        "transactions_with_complete_inputs",
        "transactions_with_partial_inputs",
        "transactions_with_unavailable_inputs",
        "known_parent_child_edges",
        "unresolved_references",
        "conflict_groups",
        "reliable_dependency_selection_possible",
        "nodes_total",
    ):
        print(f"  {key}={coverage.get(key) if key != 'nodes_total' else graph.get('nodes_total')}")
    print(f"  nodes_omitted={graph.get('nodes_omitted')}")
    index = coverage.get("provider_mempool_index") or {}
    lookups = index.get("confirmation_lookups") or {}
    print(
        "  index",
        index.get("status"),
        index.get("url"),
        "http",
        index.get("http_status"),
        "ids",
        index.get("count"),
        "seconds",
        index.get("duration_seconds"),
        "bytes",
        index.get("response_bytes"),
    )
    print("  lookups", {k: lookups.get(k) for k in ("limit", "budget_seconds", "checked", "confirmed", "skipped", "stopped_reason", "duration_seconds", "parents_marked_confirmed")})

    frozen = local("/api/frozen")
    rows = frozen.get("transactions") or []
    fee_present = sum(1 for row in rows if isinstance(row.get("fee"), (int, float)))
    vsize_present = sum(1 for row in rows if isinstance(row.get("vsize_vb"), (int, float)) and row.get("vsize_vb"))
    print(f"PREVIEW rows={len(rows)} fee_numeric={fee_present} vsize_vb_positive={vsize_present} input_refs_in_preview={sum(1 for row in rows if 'input_refs' in row)}")

    preview = local("/api/mempool?limit=8")
    txids = [row.get("txid") for row in (preview.get("transactions") or []) if row.get("txid")][:8]
    print("FULL_TX_SAMPLE", len(txids))
    for txid in txids:
        status, body, elapsed, size = get_json(f"https://mempool.space/api/tx/{txid}", 20)
        if not isinstance(body, dict):
            print(f"  {txid[:12]} http={status} seconds={elapsed:.3f} bytes={size} type={type(body).__name__}")
            continue
        vin = summarize_vin(body.get("vin"))
        print(
            f"  {txid[:12]} http={status} seconds={elapsed:.3f} bytes={size} "
            f"fee={body.get('fee') is not None} vsize={body.get('vsize')} weight={body.get('weight')} "
            f"vin={vin}"
        )
        status2, body2, elapsed2, size2 = get_json(f"https://mempool.space/api/tx/{txid}/status", 20)
        confirmed = body2.get("confirmed") if isinstance(body2, dict) else None
        print(f"    status http={status2} seconds={elapsed2:.3f} bytes={size2} confirmed_type={type(confirmed).__name__} confirmed={confirmed}")

    for base in ("https://mempool.emzy.de/api", "https://mempool.bisq.services/api", "https://blockstream.info/api"):
        try:
            status, body, elapsed, size = get_json(base + "/mempool/recent", 12)
            kind = "list" if isinstance(body, list) else type(body).__name__
            first_keys = sorted(body[0].keys()) if isinstance(body, list) and body and isinstance(body[0], dict) else None
            print(f"RECENT {base} http={status} seconds={elapsed:.3f} bytes={size} body={kind} first_keys={first_keys}")
        except Exception as exc:
            print(f"RECENT {base} error={type(exc).__name__}: {exc}")

    cli = shutil.which("bitcoin-cli")
    print("BITCOIN_CLI", cli)
    if cli:
        try:
            completed = subprocess.run([cli, "getblockchaininfo"], capture_output=True, text=True, timeout=8)
            print("  exit", completed.returncode, "stderr", (completed.stderr or "")[:200])
        except Exception as exc:
            print("  error", type(exc).__name__, exc)


if __name__ == "__main__":
    main()
