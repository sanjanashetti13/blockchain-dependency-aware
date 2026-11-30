"""The extension family can name the known gap, and a ranker only reorders actions."""

from synthetic_mempool import generate_synthetic_mempool
from extension_generation import enumerate_extension_actions, select_extension_search
from fee_local_search import enumerate_baseline_moves


def _conflicts():
    spec = dict(max_depth=2, fanout=2, independent_fraction=0.25, conflict_rate=0.5)
    frame, _truth = generate_synthetic_mempool(9, 16014, capacity_vb=12, fee_low=3, fee_high=40, vsize_low=2, vsize_high=6, **spec)
    return frame, {"column": "vsize_vb", "unit": "vB", "limit": 12}


def test_the_known_exact_block_is_an_extension_and_not_a_local_search_move():
    frame, capacity = _conflicts()
    actions = enumerate_extension_actions(frame, capacity)
    wanted = ["synthetic-16014-000001", "synthetic-16014-000003", "synthetic-16014-000006"]
    assert wanted in [action["txids"] for action in actions["actions"]]
    labeled = enumerate_baseline_moves(frame, capacity, include_non_improving=True)
    assert wanted not in [move.get("txids") for move in labeled["moves"]]


def test_a_budget_stops_and_a_ranker_failure_keeps_accounting_order():
    frame, capacity = _conflicts()
    limited = select_extension_search(frame, capacity, max_evaluated=1)
    assert limited["search"]["candidates_evaluated"] == 1
    assert limited["total_fee_reliable"] is True

    def broken(_action):
        raise KeyError("package_fee")

    failed = select_extension_search(frame, capacity, ranker=broken, max_evaluated=4)
    plain = select_extension_search(frame, capacity, max_evaluated=4)
    assert failed["search"]["ml_guidance_applied"] is False
    assert failed["total_fee_satoshis"] == plain["total_fee_satoshis"]
