"""The dashboard scalability catalog reads recorded rows and does not rerun them."""

from scalability_benchmark import scalability_catalog


def test_recorded_grid_keeps_measured_fields_and_names_the_gaps():
    catalog = scalability_catalog()
    assert catalog["available"] is True
    assert catalog["dataset_type"] == "synthetic_controlled"
    assert "not Bitcoin network" in catalog["dataset_identity"]
    assert catalog["capacity_vb"] == 1000000
    assert "50,000 vB" in catalog["dataset_identity"]
    assert 20000 in catalog["sizes_recorded"]
    assert 50000 in catalog["sizes_recorded"]
    assert 100000 in catalog["sizes_recorded"]
    assert 1000 in catalog["sizes_not_recorded"]
    assert 5000 in catalog["sizes_not_recorded"]
    assert 10000 in catalog["sizes_not_recorded"]
    row = next(item for item in catalog["rows"] if item["plan"] == "independent" and item["n"] == 20000 and item["seed"] == 11001)
    miner = row["strategies"]["miner"]
    assert miner["validation_status"] == "pass"
    assert miner["total_fee_satoshis"] == 10423680.0
    assert miner["selection_seconds"] is None
    assert miner["peak_traced_bytes"] == 8706401
    assert miner["rss_after_bytes"] is None
    assert "hybrid_repair" not in row["strategies"]
    shallow = next(item for item in catalog["rows"] if item["plan"] == "shallow" and item["n"] == 20000 and item["seed"] == 11001)
    invalid = shallow["strategies"]["miner"]
    assert invalid["validation_status"] == "fail"
    assert invalid["total_fee_satoshis"] is None
    assert invalid["reported_fee_satoshis"] == 10494665.0
