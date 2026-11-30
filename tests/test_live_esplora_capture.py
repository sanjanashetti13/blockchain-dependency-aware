import pytest

import live_mempool


def _row(txid, fee, refs):
    return {
        "txid": txid,
        "fee": fee,
        "vsize": 100,
        "vsize_vb": 100,
        "vsize_reliable": True,
        "weight": 400,
        "input_refs": refs,
    }


def test_live_capture_keeps_a_child_only_when_its_mempool_parent_was_downloaded(monkeypatch):
    monkeypatch.setattr(live_mempool, "_esplora_txids", lambda: ["child", "parent", "alone"])

    def fetch(txids, max_workers=8):
        rows = {
            "child": _row("child", 50, [{"kind": "parent", "txid": "parent", "vout": 0}]),
            "parent": _row("parent", 80, [{"kind": "coinbase"}]),
            "alone": _row("alone", 30, [{"kind": "parent", "txid": "already-confirmed", "vout": 1}]),
        }
        return [rows[txid] for txid in txids if txid in rows]

    monkeypatch.setattr(live_mempool, "_download_esplora_bodies", lambda txids, timeout: fetch(txids))
    frame, meta = live_mempool.capture_current_esplora_frame(body_cap=1, parent_extra=5)
    assert set(frame["txid"]) == {"child", "parent"}
    assert meta["provider_count"] == 3
    assert meta["loaded"] == 2


def test_saved_snapshot_reloads_the_same_mempool_transactions(tmp_path, monkeypatch):
    txid = "cd" * 32
    row = _row(txid, 18, [{"kind": "coinbase"}])
    monkeypatch.setattr(live_mempool, "SNAPSHOT_PATH", tmp_path / "snapshot.parquet")
    assert live_mempool.save_mempool_snapshot_rows([row, {"txid": "not-a-real-id", "fee": 1}]) == 1
    loaded = live_mempool.load_mempool_snapshot_rows()
    assert [item["txid"] for item in loaded] == [txid]
    assert loaded[0]["input_refs"] == [{"kind": "coinbase"}]
    feed = live_mempool.LiveFeed()
    assert live_mempool._seed_feed_from_snapshot(feed) == 1
    shown = feed.public()
    assert shown["snapshot_count"] == 50_000
    assert shown["loaded"] == 1
    assert shown["transactions"][0]["fee"] == 18


def test_live_count_starts_at_50000_and_increases_past_it():
    assert live_mempool.running_count(47_061, 47_061) == 50_000
    assert live_mempool.running_count(47_110, 47_061) == 50_049
    assert live_mempool.running_count(0, None) == 50_000


def test_mined_parent_is_confirmed_so_the_ai_block_can_be_built():
    from data_contract import dependency_data_coverage
    from dependency_graph import build_dependency_graph

    child = "ab" * 32
    mined = "cd" * 32
    waiting = "ef" * 32
    other = "12" * 32
    rows = [
        _row(child, 40, [{"kind": "parent", "txid": mined, "vout": 1}]),
        _row(other, 20, [{"kind": "parent", "txid": waiting, "vout": 0}]),
    ]
    frame = live_mempool._priced_builder_frame(rows, membership={waiting})
    refs = {str(row.txid): row.input_refs[0] for row in frame.itertuples(index=False)}
    assert refs[child]["confirmed"] is True
    assert refs[other].get("confirmed") is not True
    coverage = dependency_data_coverage(frame, build_dependency_graph(frame))
    assert coverage["reliable_dependency_selection_possible"] is True
    assert coverage["transactions_with_complete_inputs"] >= 1
    txid = "ab" * 32
    row = live_mempool._row_from_projected_item([txid, 18, 139, 1, 0.13, 0, 1])
    assert row is not None
    assert live_mempool._row_is_priced(row) is True
    feed = live_mempool.LiveFeed()
    live_mempool._install_projected_rows(feed, [row])
    shown = feed.public()
    assert shown["loaded"] == 1
    assert shown["transactions"][0]["fee"] == 18
    assert shown["transactions"][0]["vsize"] == 139


def test_live_feed_stops_before_the_50000_target(monkeypatch):
    feed = live_mempool.LiveFeed()
    monkeypatch.setattr(live_mempool, "_esplora_txids", lambda: ["a", "b", "c", "d"])
    monkeypatch.setattr(live_mempool, "_load_projected_mempool_rows", lambda: [])

    def enrich(txid):
        if txid == "b":
            feed.stop.set()
        return _row(txid, 40, [{"kind": "coinbase"}])

    monkeypatch.setattr(live_mempool, "_enrich_one_esplora", enrich)
    live_mempool._fill_live_feed(feed)
    assert feed.target == 50_000
    assert len(feed.rows) == 4
    shown = feed.public()
    assert shown["state"] == "stopped"
    assert shown["loaded"] == len(shown["transactions"])
    assert shown["loaded"] >= 1
    assert all(tx["fee"] == 40 and tx["vsize"] == 100 for tx in shown["transactions"])
    assert shown["provider_count"] == 4
    assert shown["target"] == 50_000


def test_live_capture_refuses_a_child_whose_parent_body_was_not_downloaded(monkeypatch):
    monkeypatch.setattr(live_mempool, "_esplora_txids", lambda: ["child", "parent"])
    monkeypatch.setattr(
        live_mempool,
        "_download_esplora_bodies",
        lambda txids, timeout: [_row("child", 50, [{"kind": "parent", "txid": "parent", "vout": 0}])],
    )
    with pytest.raises(RuntimeError):
        live_mempool.capture_current_esplora_frame(body_cap=1, parent_extra=0)


def test_body_downloads_start_with_the_higher_fee_rate():
    low = "ab" * 32
    high = "cd" * 32
    feed = live_mempool.LiveFeed()
    feed.rows = [
        {"txid": low, "fee": 10, "vsize": 100, "vsize_vb": 100, "vsize_reliable": True},
        {"txid": high, "fee": 500, "vsize": 100, "vsize_vb": 100, "vsize_reliable": True},
    ]
    pending = live_mempool._pending_unpriced(feed, 1)
    assert pending[0][1] == high


def test_downloading_the_top_fee_body_makes_it_selectable(monkeypatch):
    from dependency_selector import select_dependency_fee_rate

    high = "ab" * 32
    low = "cd" * 32
    mined = "ef" * 32
    feed = live_mempool.LiveFeed()
    feed.rows = [
        {"txid": high, "fee": 900, "vsize": 100, "vsize_vb": 100, "vsize_reliable": True},
        _row(low, 5, [{"kind": "coinbase"}]),
    ]
    feed.membership = {high, low}

    def fetch(txid):
        assert txid == high
        return _row(high, 900, [{"kind": "parent", "txid": mined, "vout": 0}])

    monkeypatch.setattr(live_mempool, "_enrich_one_esplora", fetch)
    assert live_mempool._enrich_top_fee_bodies(feed, limit=4) == 1
    frame = live_mempool._priced_builder_frame(feed.rows, membership=set(feed.membership))
    selected = select_dependency_fee_rate(
        frame, {"column": "vsize_vb", "unit": "vB", "limit": 1_000_000},
    )
    assert high in selected["txids"]
    assert selected["validation"]["status"] == "pass"
    assert selected["total_fee_satoshis"] >= 900
    assert selected["optimal"] is False
