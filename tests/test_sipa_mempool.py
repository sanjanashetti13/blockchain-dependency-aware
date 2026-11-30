"""Round-trip a one-transaction DepGraph snapshot and a parent pointer."""

from __future__ import annotations

import io

from sipa_mempool import load_first_snapshot, read_first_snapshot, snapshot_to_frame


def _varint(value: int) -> bytes:
    first = True
    tmp = bytearray()
    while True:
        tmp.append((value & 0x7F) | (0x00 if first else 0x80))
        if value <= 0x7F:
            break
        first = False
        value = (value >> 7) - 1
    tmp.reverse()
    return bytes(tmp)


def _signed(value: int) -> bytes:
    mapped = ((-(value + 1)) << 1) + 1 if value < 0 else value << 1
    return _varint(mapped)


def test_one_positive_fee_transaction_becomes_one_selectable_row():
    # size 400 weight units (100 vB), fee 250 sat, no parents, end cluster, end list.
    payload = _varint(400) + _signed(250) + _varint(0) + _varint(0) + _varint(0)
    stream = io.BytesIO((1_700_000_000_000_000).to_bytes(8, "little") + payload)
    snapshot = read_first_snapshot(stream)
    rows, report = snapshot_to_frame(snapshot)
    assert report["parsed_transactions"] == 1
    assert report["conflicts_in_dump"] is None
    assert len(rows) == 1
    assert rows[0]["fee"] == 250
    assert rows[0]["vsize_vb"] == 100
    assert rows[0]["weight"] == 400
    assert "network_txid" not in rows[0]
    assert "network transaction" in report["txid_note"]
    assert rows[0]["input_refs"] == [{"kind": "coinbase"}]


def test_a_nonpositive_fee_is_counted_and_not_given_a_zero_fee():
    payload = _varint(400) + _signed(-5) + _varint(0) + _varint(0) + _varint(0)
    stream = io.BytesIO((1).to_bytes(8, "little") + payload)
    _snapshot = read_first_snapshot(stream)
    rows, report = snapshot_to_frame(_snapshot)
    assert rows == []
    assert report["dropped"]["nonpositive_fee"] == 1


def test_weight_not_divisible_by_four_uses_ceil_vsize():
    payload = _varint(401) + _signed(10) + _varint(0) + _varint(0) + _varint(0)
    stream = io.BytesIO((2).to_bytes(8, "little") + payload)
    rows, report = snapshot_to_frame(read_first_snapshot(stream))
    assert report["dropped"]["nonpositive_weight"] == 0
    assert rows[0]["weight"] == 401
    assert rows[0]["vsize_vb"] == 101


def test_load_first_snapshot_is_the_public_entrypoint():
    assert callable(load_first_snapshot)


def test_the_downloaded_20260215_dump_decodes_to_the_recorded_snapshot():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data" / "sipa_mempool" / "20260215_60s.dat.xz"
    if not path.is_file():
        raise AssertionError(f"Dataset 2 dump is missing: {path}")
    rows, report = load_first_snapshot(path)
    assert report["sha256"] == "6df4554ce0c221e7df1c42c7f0855fa1451085596cb551f00019f857dd8748fd"
    assert report["snapshot_time_utc"].startswith("2026-02-15T00:00:07")
    assert report["parsed_transactions"] == 15420
    assert report["rows_for_selection"] == 15420
    assert len(rows) == 15420
    assert report["parent_edges_in_dump"] == 13781
    assert report["clusters"] == 1641
    assert report["conflicts_in_dump"] is None
    assert report["dropped"]["nonpositive_fee"] == 0
    assert rows[0]["fee"] > 0
    assert rows[0]["vsize_vb"] > 0
    assert "network_txid" not in rows[0]
