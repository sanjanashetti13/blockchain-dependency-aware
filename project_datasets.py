"""Datasets already stored in the project folder.

The demonstration dashboard exposes only the live Blockstream mempool.
Historical Sipa and retained snapshots remain loadable for research scripts
via list_research_datasets / load_buildable_frame; they are not deleted.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parent


def _live_dataset() -> dict[str, Any]:
    return {
        "id": "live_esplora",
        "name": "Live Bitcoin Mempool",
        "file": "https://blockstream.info/api/mempool/txids",
        "present": True,
        "rows": None,
        "live": True,
        "can_build": True,
        "reason": (
            "Downloads the current Blockstream Esplora mempool. "
            "Stop at any time to freeze one snapshot and compare Strict Fee-Rate, "
            "Dependency-Aware Knapsack, and Improved Dependency-Aware AI on that freeze."
        ),
    }


def _sipa_snapshots(root: Path) -> list[dict[str, Any]]:
    folder = root / "datasets"
    found = []
    if not folder.is_dir():
        return found
    for path in sorted(folder.glob("real_sipa_*/snapshot.parquet")):
        day = path.parent.name.removeprefix("real_sipa_")
        manifest_path = path.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        edges = manifest.get("parent_edges")
        when = manifest.get("snapshot_time_utc") or day
        edge_text = f"{int(edges):,} parent links" if isinstance(edges, int) else "parent links"
        found.append({
            "id": f"sipa_{day}",
            "name": f"Sipa mempool {day}",
            "file": f"datasets/{path.parent.name}/snapshot.parquet",
            "present": True,
            "rows": manifest.get("rows") if isinstance(manifest.get("rows"), int) else None,
            "can_build": True,
            "reason": f"Fee, virtual size, and {edge_text}. Snapshot time {when}.",
        })
    return found


def _retained_mempool(root: Path) -> list[dict[str, Any]]:
    folder = root / "datasets" / "real_mempool_100k"
    manifest_path = folder / "manifest.json"
    snapshot = folder / "snapshot.parquet"
    if not snapshot.is_file() or not manifest_path.is_file():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    distinct = manifest.get("distinct_transaction_ids")
    with_inputs = manifest.get("transactions_with_inputs")
    target = manifest.get("target")
    reached = manifest.get("target_reached") is True
    count_text = f"{int(distinct):,} distinct ids" if isinstance(distinct, int) else "retained ids"
    input_text = f"{int(with_inputs):,} with downloaded inputs" if isinstance(with_inputs, int) else "inputs recorded when downloaded"
    reason = (
        f"Collected mempool snapshot, not one atomic network instant. Target {target}. "
        f"{count_text}; {input_text}. "
        + ("The 100,000 target was reached. " if reached else "The 100,000 target was not reached. ")
        + str(manifest.get("limit_reason") or "")
    )
    return [{
        "id": "real_mempool_100k",
        "name": "Retained mempool snapshot",
        "file": "datasets/real_mempool_100k/snapshot.parquet",
        "present": True,
        "rows": distinct if isinstance(distinct, int) else None,
        "can_build": isinstance(with_inputs, int) and with_inputs > 0,
        "reason": reason.strip(),
    }]


def list_project_datasets(root: Path = ROOT) -> list[dict[str, Any]]:
    """Datasets shown on the demonstration dashboard: live mempool only."""
    _ = root
    return [_live_dataset()]


def list_research_datasets(root: Path = ROOT) -> list[dict[str, Any]]:
    """All on-disk research snapshots plus live. Not exposed on the dashboard."""
    return [_live_dataset(), *_sipa_snapshots(root), *_retained_mempool(root)]


def load_buildable_frame(root: Path, dataset_id: str) -> pd.DataFrame:
    if dataset_id == "real_mempool_100k":
        path = root / "datasets" / "real_mempool_100k" / "snapshot.parquet"
    elif dataset_id.startswith("sipa_"):
        day = dataset_id.removeprefix("sipa_")
        path = root / "datasets" / f"real_sipa_{day}" / "snapshot.parquet"
    else:
        raise FileNotFoundError(dataset_id)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    frame = pd.read_parquet(path)
    if "input_refs_json" in frame.columns:
        frame["input_refs"] = frame["input_refs_json"].map(json.loads)
        frame = frame.drop(columns=["input_refs_json"])
    if "fee" in frame.columns:
        frame = frame[frame["fee"].notna() & frame["vsize_vb"].notna() & (frame["vsize_vb"] > 0)]
    return frame.reset_index(drop=True)


def load_sipa_frame(root: Path = ROOT) -> pd.DataFrame:
    return load_buildable_frame(root, "sipa_20260215")
