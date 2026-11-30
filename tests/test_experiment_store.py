"""Append-only experiment runs and percentage-change summaries."""

from pathlib import Path

from experiment_store import ExperimentStore


def test_runs_are_appended_and_exported(tmp_path: Path):
    store = ExperimentStore(tmp_path)
    first = store.append({"experiment_id": "exp", "builder": "miner", "total_fee_satoshis": 10, "source": "synthetic"})
    second = store.append({"experiment_id": "exp", "builder": "miner", "total_fee_satoshis": 12, "source": "synthetic"})
    assert first != second
    assert len(store.runs()) == 2
    exported = store.export_csv()
    assert "miner" in exported
    assert first in exported
    again = ExperimentStore(tmp_path).export_json()
    assert second in again
