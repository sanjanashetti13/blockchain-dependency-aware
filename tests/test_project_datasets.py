from pathlib import Path

from project_datasets import list_project_datasets, list_research_datasets, load_buildable_frame


def test_dashboard_exposes_only_live_mempool():
    rows = list_project_datasets()
    assert [row["id"] for row in rows] == ["live_esplora"]
    live = rows[0]
    assert live["can_build"] is True
    assert live["live"] is True
    assert "mempool" in live["reason"].lower() or "Blockstream" in live["reason"]


def test_research_datasets_still_include_sipa_on_disk():
    rows = list_research_datasets()
    by_id = {row["id"]: row for row in rows}
    assert by_id["live_esplora"]["live"] is True
    for dataset_id in ("sipa_20251011", "sipa_20260115", "sipa_20260215", "sipa_20260426"):
        assert by_id[dataset_id]["can_build"] is True
        assert "parent" in by_id[dataset_id]["reason"]
    frame = load_buildable_frame(Path("."), "sipa_20260215")
    assert len(frame) > 0
