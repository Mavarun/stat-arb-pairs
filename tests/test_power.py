"""statarb.power: sign-test wins needed, power with ties, and seed counts."""

import numpy as np
import pytest
from scipy.stats import binomtest

from statarb.power import power, seeds_for_power, wins_needed


def test_wins_needed_matches_dec14_hand_calculation():
    # Dec 14's post-hoc: Holm over 3 rows, 20 seeds -> 16 of 20, power 0.415 at a 75% win rate
    assert wins_needed(20, m=3) == 16
    assert power(20, 0.75, m=3) == pytest.approx(0.415, abs=5e-4)
    assert power(60, 0.75, m=3) == pytest.approx(0.946, abs=5e-4)


def test_wins_needed_is_the_smallest_passing_count():
    for n, m in ((10, 1), (20, 2), (60, 2), (37, 3)):
        k = wins_needed(n, m=m)
        assert binomtest(k, n, 0.5).pvalue * m < 0.05
        assert binomtest(k - 1, n, 0.5).pvalue * m >= 0.05
    assert wins_needed(4) is None  # 4 of 4 has p = 0.125


def test_power_rises_with_seeds_and_win_rate_and_is_alpha_at_null():
    assert power(60, 0.70, m=2) > power(20, 0.70, m=2)
    assert power(60, 0.75, m=2) > power(60, 0.65, m=2)
    assert power(60, 0.5, m=1) < 0.05 / 2 + 1e-9  # one side of a two-sided level-0.05 test


def test_ties_cost_power_and_match_a_simulation():
    p0, pt = power(40, 0.7, m=2), power(40, 0.7, m=2, tie_rate=0.3)
    assert pt < p0
    rng = np.random.default_rng(0)
    d = rng.binomial(40, 0.7, 20_000)
    w = rng.binomial(d, 0.7)
    sim = np.mean([wins_needed(int(x), m=2) is not None and wi >= wins_needed(int(x), m=2) for x, wi in zip(d, w)])
    assert pt == pytest.approx(sim, abs=0.015)


def test_seeds_for_power_and_validation():
    n = seeds_for_power(0.75, 0.8, m=2)
    assert power(n, 0.75, m=2) >= 0.8 > power(n - 1, 0.75, m=2)
    assert seeds_for_power(0.5, 0.8, max_n=50) is None
    with pytest.raises(ValueError):
        wins_needed(0)
    with pytest.raises(ValueError):
        power(10, 1.5)
