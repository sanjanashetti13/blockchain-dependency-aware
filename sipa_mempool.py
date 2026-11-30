"""Parser for Pieter Wuille's public mempool-cluster dumps.

Source files are the daily ``.xz`` archives at
https://bitcoin.sipa.be/mempool_dumps/ . Each file holds many snapshots.
This module reads one snapshot from a decompressed stream and stops.

The serialization is the cluster-mempool DepGraphFormatter: a uint64
little-endian timestamp in microseconds, then clusters of fee and weight with
in-cluster ancestor skips, ended by a zero size. It does not contain
network transaction ids, scripts, or explicit conflicts. Identifiers
assigned here are local to the snapshot. Sibling dependencies are given
distinct synthetic outpoints so the absence of conflict data is not stored
as a double-spend.

The decode follows the public formatter description (MIT, Pieter Wuille).
It is not Bitcoin Core and it is not the Meybodi et al. solver.
"""

from __future__ import annotations

import hashlib
import lzma
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Optional

PARSER_VERSION = "sipa-depgraph-snapshot-1"
MAX_CLUSTER = 256


@dataclass
class _Tx:
    fee: int
    weight: int
    parents: set[int]


class _Graph:
    def __init__(self) -> None:
        self.used: set[int] = set()
        self.fee: list[Optional[int]] = []
        self.weight: list[Optional[int]] = []
        self.ancestors: list[set[int]] = []
        self.descendants: list[set[int]] = []

    def tx_count(self) -> int:
        return len(self.used)

    def add(self, fee: int, weight: int) -> int:
        index = 0
        while index in self.used:
            index += 1
        if index == len(self.fee):
            self.fee.append(fee)
            self.weight.append(weight)
            self.ancestors.append({index})
            self.descendants.append({index})
        else:
            self.fee[index] = fee
            self.weight[index] = weight
            self.ancestors[index] = {index}
            self.descendants[index] = {index}
        self.used.add(index)
        return index

    def add_dependencies(self, parents: set[int], child: int) -> None:
        brought: set[int] = set()
        for parent in parents - self.ancestors[child]:
            brought |= self.ancestors[parent]
        brought -= self.ancestors[child]
        if not brought:
            return
        children = self.descendants[child]
        for ancestor in brought:
            self.descendants[ancestor] |= children
        for descendant in children:
            self.ancestors[descendant] |= brought

    def reduced_parents(self, index: int) -> set[int]:
        parents = set(self.ancestors[index])
        parents.discard(index)
        for ancestor in list(parents):
            if ancestor in parents:
                parents -= self.ancestors[ancestor]
                parents.add(ancestor)
        return parents


def _varint(stream: BinaryIO) -> Optional[int]:
    value = 0
    while True:
        raw = stream.read(1)
        if not raw:
            return None
        byte = raw[0]
        value = (value << 7) | (byte & 0x7F)
        if byte & 0x80:
            value += 1
        else:
            return value


def _signed(value: int) -> int:
    if value & 1:
        return -(value >> 1) - 1
    return value >> 1


def _decode_cluster(stream: BinaryIO) -> Optional[_Graph]:
    topo = _Graph()
    order: list[int] = []
    total = 0
    while True:
        size = _varint(stream)
        if size is None:
            return None
        size &= 0x3FFFFF
        if size == 0 or topo.tx_count() == MAX_CLUSTER:
            break
        encoded_fee = _varint(stream)
        if encoded_fee is None:
            return None
        fee = _signed(encoded_fee)
        ancestors: set[int] = set()
        failed = False
        try:
            topo_index = len(order)
            diff = _varint(stream)
            if diff is None:
                raise EOFError
            for distance in range(topo_index):
                parent_at = topo_index - 1 - distance
                if parent_at in ancestors:
                    continue
                if diff == 0:
                    ancestors |= topo.ancestors[parent_at]
                    diff = _varint(stream)
                    if diff is None:
                        raise EOFError
                else:
                    diff -= 1
        except EOFError:
            failed = True
            diff = 0
        index = topo.add(fee, size)
        topo.add_dependencies(ancestors, index)
        if total < MAX_CLUSTER:
            diff %= MAX_CLUSTER
            if diff <= total:
                for position, value in enumerate(order):
                    order[position] += int(value >= total - diff)
                order.append(total - diff)
            else:
                total = diff
                order.append(total)
            total += 1
        else:
            diff %= MAX_CLUSTER - len(order)
            holes = set(range(MAX_CLUSTER)) - set(order)
            for hole in sorted(holes):
                if diff == 0:
                    order.append(hole)
                    break
                diff -= 1
        if failed:
            break
    if not topo.used:
        return _Graph()
    placed = _Graph()
    for index in topo.used:
        new_index = order[index]
        placed.fee.append(None)
        placed.weight.append(None)
        placed.ancestors.append(set())
        placed.descendants.append(set())
    # Resize to the highest position. from_reorder uses pos_range == total.
    width = total
    placed.fee = [None] * width
    placed.weight = [None] * width
    placed.ancestors = [set() for _ in range(width)]
    placed.descendants = [set() for _ in range(width)]
    for index in topo.used:
        new_index = order[index]
        placed.fee[new_index] = topo.fee[index]
        placed.weight[new_index] = topo.weight[index]
        placed.ancestors[new_index] = {new_index}
        placed.descendants[new_index] = {new_index}
        placed.used.add(new_index)
    for index in topo.used:
        parents = {order[parent] for parent in topo.reduced_parents(index)}
        placed.add_dependencies(parents, order[index])
    return placed


def read_first_snapshot(stream: BinaryIO) -> dict:
    """Read the first snapshot and leave the rest of the stream unread."""
    raw_time = stream.read(8)
    if len(raw_time) != 8:
        raise ValueError("The dump does not contain an 8-byte snapshot timestamp.")
    microseconds = int.from_bytes(raw_time, "little")
    clusters = []
    while True:
        cluster = _decode_cluster(stream)
        if cluster is None:
            raise ValueError("A cluster ended before its fields were complete.")
        if not cluster.used:
            break
        clusters.append(cluster)
    return {"timestamp_us": microseconds, "clusters": clusters}


def snapshot_to_frame(snapshot: dict) -> tuple[list[dict], dict]:
    """Turn one parsed snapshot into selector rows and a quality report."""
    timestamp = int(snapshot["timestamp_us"])
    observed = datetime.fromtimestamp(timestamp / 1_000_000, tz=timezone.utc).isoformat()
    rows: list[dict] = []
    dropped = {
        "nonpositive_fee": 0,
        "nonpositive_weight": 0,
        "descendant_of_dropped": 0,
    }
    parsed = 0
    parent_edges = 0
    kept_ids: set[str] = set()
    pending: list[tuple[str, int, int, set[str]]] = []
    for cluster_index, cluster in enumerate(snapshot["clusters"]):
        local_ids = {
            index: f"sipa-{timestamp}-c{cluster_index}-p{index}"
            for index in cluster.used
        }
        for index in sorted(cluster.used):
            parsed += 1
            fee = int(cluster.fee[index])
            weight = int(cluster.weight[index])
            parents = {local_ids[parent] for parent in cluster.reduced_parents(index)}
            parent_edges += len(parents)
            if fee <= 0:
                dropped["nonpositive_fee"] += 1
                continue
            if weight <= 0:
                dropped["nonpositive_weight"] += 1
                continue
            pending.append((local_ids[index], fee, weight, parents))
            kept_ids.add(local_ids[index])
    edge = 0
    for txid, fee, weight, parents in pending:
        if not parents.issubset(kept_ids):
            dropped["descendant_of_dropped"] += 1
            kept_ids.discard(txid)
            continue
        refs = []
        for parent in sorted(parents):
            refs.append({"kind": "parent", "txid": parent, "vout": edge, "confirmed": False})
            edge += 1
        if not refs:
            refs = [{"kind": "coinbase"}]
        vsize = (weight + 3) // 4
        rows.append({
            "txid": txid,
            "fee": fee,
            "fee_rate": fee / vsize,
            "size": vsize,
            "vsize": vsize,
            "vsize_vb": vsize,
            "vsize_reliable": True,
            "weight": weight,
            "weight_from_api": True,
            "found_at": observed,
            "input_refs": refs,
        })
    # A second pass drops a row if a parent was removed as a descendant of a dropped tx.
    stable = False
    while not stable:
        stable = True
        present = {row["txid"] for row in rows}
        kept_rows = []
        for row in rows:
            parents = {ref["txid"] for ref in row["input_refs"] if ref.get("kind") == "parent"}
            if parents.issubset(present):
                kept_rows.append(row)
            else:
                dropped["descendant_of_dropped"] += 1
                stable = False
        rows = kept_rows
    fees = [row["fee"] for row in rows]
    sizes = [row["vsize_vb"] for row in rows]
    report = {
        "snapshot_time_utc": observed,
        "timestamp_us": timestamp,
        "clusters": len(snapshot["clusters"]),
        "parsed_transactions": parsed,
        "parent_edges_in_dump": parent_edges,
        "rows_for_selection": len(rows),
        "dropped": dropped,
        "fee_min_satoshis": None if not fees else min(fees),
        "fee_max_satoshis": None if not fees else max(fees),
        "vsize_sum": int(sum(sizes)),
        "conflicts_in_dump": None,
        "conflict_note": (
            "The DepGraph dump has no conflict or outpoint list. "
            "Distinct synthetic vouts avoid inventing double-spends. "
            "A passing conflict check does not mean the mempool had no conflicts."
        ),
        "txid_note": "Row identifiers are assigned by this parser. The dump does not contain network transaction ids.",
        "size_note": "Dump sizes are weight units and are not required to be multiples of 4. vsize_vb is ceil(weight/4).",
    }
    return rows, report


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_first_snapshot(path: Path) -> tuple[list[dict], dict]:
    with lzma.open(path, "rb") as handle:
        snapshot = read_first_snapshot(handle)
    rows, report = snapshot_to_frame(snapshot)
    report["source_file"] = str(path)
    report["sha256"] = file_sha256(path)
    report["parser_version"] = PARSER_VERSION
    return rows, report
