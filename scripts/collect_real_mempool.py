"""Collect one current mempool list and as many transaction bodies as the host allows.

The default target is 100,000 distinct transaction ids. A public mempool list is
often smaller than that. This script does not invent transactions and does not
merge lists from different times into one snapshot.

Resume by running the script again. Rows that already have input lists are kept.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import requests

from live_mempool import _enrich_one_esplora, _esplora_txids, _is_rate_limited
OUT = ROOT / "datasets" / "real_mempool_100k"
SNAPSHOT = OUT / "snapshot.parquet"
MANIFEST = OUT / "manifest.json"
COVERAGE = OUT / "coverage.json"
TARGET = int(os.environ.get("MEMPOOL_SNAPSHOT_TARGET", "100000"))
SCHEMA = "real-mempool-collected-1"


def _load_saved() -> dict[str, dict]:
    if not SNAPSHOT.is_file():
        return {}
    frame = pd.read_parquet(SNAPSHOT)
    saved: dict[str, dict] = {}
    for record in frame.to_dict(orient="records"):
        txid = str(record.get("txid") or "")
        if len(txid) != 64:
            continue
        refs = record.get("input_refs_json") or "[]"
        saved[txid] = {
            "txid": txid,
            "fee": record.get("fee"),
            "vsize_vb": record.get("vsize_vb"),
            "vsize_reliable": bool(record.get("vsize_reliable")),
            "weight": record.get("weight"),
            "input_refs": json.loads(refs) if isinstance(refs, str) else [],
            "parse_status": record.get("parse_status") or "saved",
        }
    return saved


def _write(rows: dict[str, dict], membership: list[str], limit_reason: str, started: str, duplicates: int = 0) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for txid in membership:
        row = rows.get(txid) or {"txid": txid, "input_refs": [], "parse_status": "id_only"}
        refs = row.get("input_refs") if isinstance(row.get("input_refs"), list) else []
        has_body = bool(refs)
        records.append({
            "txid": txid,
            "fee": float(row["fee"]) if has_body and row.get("fee") is not None else None,
            "vsize_vb": float(row["vsize_vb"]) if has_body and row.get("vsize_vb") is not None else None,
            "vsize_reliable": bool(row.get("vsize_reliable")) if has_body else False,
            "weight": float(row["weight"]) if has_body and row.get("weight") is not None else None,
            "input_refs_json": json.dumps(refs) if has_body else "[]",
            "parse_status": "body" if has_body else str(row.get("parse_status") or "id_only"),
        })
    frame = pd.DataFrame(records)
    temporary = SNAPSHOT.with_suffix(".parquet.tmp")
    frame.to_parquet(temporary, index=False)
    os.replace(temporary, SNAPSHOT)
    digest = hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest()
    with_inputs = int((frame["parse_status"] == "body").sum()) if len(frame) else 0
    with_fee = int(frame["fee"].notna().sum()) if len(frame) else 0
    manifest = {
        "schema_version": SCHEMA,
        "snapshot_id": "real_mempool_100k",
        "source": "https://blockstream.info/api/mempool/txids",
        "body_source": "Esplora GET /tx/{txid} with host failover",
        "started_at": started,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "target": TARGET,
        "distinct_transaction_ids": int(len(membership)),
        "duplicate_ids_removed": int(duplicates),
        "target_reached": len(membership) >= TARGET and with_inputs >= TARGET,
        "transactions_with_inputs": with_inputs,
        "transactions_with_fee": with_fee,
        "transactions_with_vsize": int(frame["vsize_vb"].notna().sum()) if len(frame) else 0,
        "limit_reason": limit_reason,
        "sha256": digest,
        "simultaneous_snapshot": False,
        "note": "One mempool membership list plus bodies downloaded during this run. Not an atomic network-wide snapshot.",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    unresolved = int(len(membership) - with_inputs)
    COVERAGE.write_text(json.dumps({
        "distinct_transaction_ids": len(membership),
        "duplicate_ids_removed": int(duplicates),
        "transactions_with_fee": with_fee,
        "transactions_with_vsize": manifest["transactions_with_vsize"],
        "transactions_with_inputs": with_inputs,
        "id_only_no_parent_list": unresolved,
        "parse_status_counts": frame["parse_status"].value_counts().to_dict() if len(frame) else {},
        "eligible_note": "A row without an input list is not eligible. A missing parent is not treated as confirmed until the body marks it outside the mempool.",
        "target_reached": manifest["target_reached"],
        "limit_reason": limit_reason,
    }, indent=2), encoding="utf-8")
    print(f"saved distinct={len(membership)} bodies={with_inputs} target_reached={manifest['target_reached']}", flush=True)


def main() -> None:
    started = datetime.now(timezone.utc).isoformat()
    membership_raw = _esplora_txids()
    seen: set[str] = set()
    membership: list[str] = []
    duplicates = 0
    for txid in membership_raw:
        if len(txid) != 64:
            continue
        if txid in seen:
            duplicates += 1
            continue
        seen.add(txid)
        membership.append(txid)
    if len(membership) < TARGET:
        limit_reason = (
            f"The current mempool list returned {len(membership)} distinct 64-character ids, "
            f"below the {TARGET} target. Transactions from another time were not added."
        )
    else:
        limit_reason = f"The membership list has {len(membership)} ids. Bodies are downloaded until the target or a host limit."
    saved = _load_saved()
    rows = {txid: saved[txid] for txid in membership if txid in saved}
    _write(rows, membership, limit_reason, started, duplicates)
    pending = [txid for txid in membership if not (rows.get(txid) or {}).get("input_refs")]
    print(f"membership={len(membership)} duplicates_removed={duplicates} pending_bodies={len(pending)}", flush=True)
    workers = 6
    index = 0
    waits = 0
    while index < len(pending):
        batch = pending[index: index + workers]
        index += len(batch)
        rate_limited = False
        pool = ThreadPoolExecutor(max_workers=len(batch))
        futures = {pool.submit(_enrich_one_esplora, txid): txid for txid in batch}
        done, not_done = wait(futures, timeout=45)
        for future in done:
            txid = futures[future]
            try:
                body = future.result()
            except Exception as exc:
                if _is_rate_limited(exc) or "pausing requests" in str(exc).lower():
                    rate_limited = True
                rows[txid] = {"txid": txid, "input_refs": [], "parse_status": "request_failed"}
                continue
            refs = body.get("input_refs") if isinstance(body.get("input_refs"), list) else []
            if not refs:
                rows[txid] = {"txid": txid, "input_refs": [], "parse_status": "body_without_inputs"}
                continue
            rows[txid] = {
                "txid": txid,
                "fee": body.get("fee"),
                "vsize_vb": body.get("vsize_vb") or body.get("vsize"),
                "vsize_reliable": body.get("vsize_reliable"),
                "weight": body.get("weight"),
                "input_refs": refs,
                "parse_status": "body",
            }
        if not_done:
            rate_limited = True
            for future in not_done:
                future.cancel()
                txid = futures[future]
                rows[txid] = {"txid": txid, "input_refs": [], "parse_status": "request_failed"}
        pool.shutdown(wait=False, cancel_futures=True)
        if index % 120 == 0 or rate_limited:
            _write(rows, membership, limit_reason, started, duplicates)
        if rate_limited:
            waits += 1
            failed = [txid for txid, row in list(rows.items()) if row.get("parse_status") == "request_failed"]
            for txid in failed:
                rows.pop(txid, None)
                pending.append(txid)
            if waits >= 40:
                limit_reason += " Body download paused after repeated HTTP 429 responses. Run the script again to resume."
                _write(rows, membership, limit_reason, started, duplicates)
                print("rate_limited_stopped", flush=True)
                return
            print(f"rate_limited sleep=90 waits={waits}", flush=True)
            time.sleep(90)
            continue
        bodies = sum(1 for row in rows.values() if row.get("parse_status") == "body")
        if bodies >= TARGET:
            _write(rows, membership, limit_reason, started, duplicates)
            print("target_bodies_reached", flush=True)
            return
    _write(rows, membership, limit_reason, started, duplicates)


if __name__ == "__main__":
    main()
