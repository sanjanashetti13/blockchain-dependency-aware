"""The residual-gap decision ignores development rows and incomplete solves."""

from experiments.residual_gap_study.run_study import DEV_SEEDS, EXCLUDED_SEEDS, FINAL_SEEDS, decide


def test_new_seeds_do_not_collide_with_recorded_seeds():
    assert not (set(DEV_SEEDS) | set(FINAL_SEEDS)) & EXCLUDED_SEEDS
    assert not set(DEV_SEEDS) & set(FINAL_SEEDS)


def test_one_final_seed_is_not_a_repeated_structure():
    summary = {
        "by_structure": {
            "branch": {"seeds_with_screened_gap": [16011]},
            "chain": {"seeds_with_screened_gap": []},
        }
    }
    assert decide(summary)["decision"] == "NO-GO"


def test_two_final_seeds_in_one_structure_are_the_go_screen():
    summary = {
        "by_structure": {
            "independent": {"seeds_with_screened_gap": [16011, 16012]},
        }
    }
    decision = decide(summary)
    assert decision["decision"] == "GO"
    assert decision["repeated_structures"] == ["independent"]
