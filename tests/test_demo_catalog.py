from demo_catalog import build_demo_catalog


def test_demo_catalog_lists_every_project_dataset_and_the_fee_increase():
    catalog = build_demo_catalog()
    ids = [item["id"] for item in catalog["datasets"]]
    assert ids == ["sipa_20260215", "lifecycle", "mempoolscape", "exact_labels", "seed_mempool"]
    assert catalog["datasets"][0]["used_for_block"] is True
    assert catalog["datasets"][1]["dependency_graph"] is False
    assert catalog["datasets"][2]["dependency_graph"] is False
    optimization = catalog["optimization"]
    assert optimization["project_fee_satoshis"] == 763685
    assert optimization["earlier_ml_fee_satoshis"] == 269424
    assert optimization["validated_fee_increase_satoshis"] == 494261
    assert "11.34%" in catalog["paper_reference"]
    assert catalog["ml"]["enabled_by_default"] is False
    assert catalog["ml"]["xgboost_improved"] == 0
