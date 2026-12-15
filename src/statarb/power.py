"""Power of the paired sign test the slice protocols decide with.

Every pre-registered comparison in this repo is a paired, two-sided sign test per row (ties
dropped) with a Holm adjustment over the rows. Dec 14's post-hoc reading worked out by hand
that a row needs 16 of 20 wins under Holm over 3 rows and that a true 75% win rate gets
there only 41.5% of the time. This module makes that calculation reusable, so a protocol can
size its seed count *before* it runs instead of discovering afterwards that it could not
have passed.

Holm's smallest adjusted p is ``m * p_min``, so "at least one row passes" needs the best row
to clear ``alpha / m`` (exactly the Bonferroni bound); that is what ``wins_needed`` uses.
Ties (two arms with the same Sharpe, e.g. both flat) are dropped by the test, so a row with
tie probability ``t`` has a Binomial(n, 1 - t) number of decisive seeds; ``power`` averages
over it.
"""

from __future__ import annotations

from functools import lru_cache

from scipy.stats import binom, binomtest


@lru_cache(maxsize=None)
def wins_needed(n: int, alpha: float = 0.05, m: int = 1) -> int | None:
    """Smallest win count k of n decisive pairs with a two-sided sign p * m < alpha (None if none)."""
    if n < 1 or m < 1 or not 0 < alpha < 1:
        raise ValueError("need n >= 1, m >= 1 and 0 < alpha < 1")
    for k in range((n + 1) // 2, n + 1):
        if binomtest(k, n, 0.5).pvalue * m < alpha:
            return k
    return None


def power(n: int, win_rate: float, alpha: float = 0.05, m: int = 1, tie_rate: float = 0.0) -> float:
    """Chance one row passes on the winning side: P(wins >= wins_needed(decisive n)).

    ``win_rate`` is P(challenger better | not a tie); ``tie_rate`` is P(tie) per seed.
    """
    if not 0 <= win_rate <= 1 or not 0 <= tie_rate < 1:
        raise ValueError("win_rate in [0, 1] and tie_rate in [0, 1)")
    if tie_rate == 0:
        k = wins_needed(n, alpha, m)
        return 0.0 if k is None else float(binom.sf(k - 1, n, win_rate))
    total = 0.0
    for d in range(1, n + 1):
        k = wins_needed(d, alpha, m)
        if k is not None:
            total += float(binom.pmf(d, n, 1 - tie_rate)) * float(binom.sf(k - 1, d, win_rate))
    return total


def seeds_for_power(win_rate: float, target: float = 0.8, alpha: float = 0.05, m: int = 1,
                    tie_rate: float = 0.0, max_n: int = 1000) -> int | None:
    """Smallest seed count whose ``power`` reaches ``target`` (None if not within ``max_n``)."""
    for n in range(1, max_n + 1):
        if power(n, win_rate, alpha, m, tie_rate) >= target:
            return n
    return None
