"""Effort accounting stops at a reliable fee and ignores an invalid higher number."""

from search_effort import evaluations_until_fee, order_by_ranker, order_by_stored_fee


def _move(txids, added, removed):
    return {
        "txids": list(txids),
        "features": {"added_fee": added, "removed_fee": removed},
    }


def test_an_invalid_fee_does_not_count_as_reaching_the_target():
    assert evaluations_until_fee([None, 10.0], 10.0) == 2
    assert evaluations_until_fee([95.0], 84.0) is None
    assert evaluations_until_fee([], 95.0) is None


def test_stored_fee_order_and_ranker_fallback_keep_the_same_moves():
    moves = [_move(["b"], 5, 1), _move(["a"], 9, 1)]
    ordered = order_by_stored_fee(moves, 10)
    assert [move["txids"] for move in ordered] == [["a"], ["b"]]

    def broken(_move):
        raise KeyError("added_fee")

    fallback, error, elapsed = order_by_ranker(moves, 10, broken)
    assert error is not None
    assert elapsed == 0.0
    assert [move["txids"] for move in fallback] == [["a"], ["b"]]

    def rank(move):
        return 1.0 if move["txids"] == ["b"] else 0.0

    guided, error, elapsed = order_by_ranker(moves, 10, rank)
    assert error is None
    assert elapsed >= 0.0
    assert [move["txids"] for move in guided] == [["b"], ["a"]]
