"""``universe_formation_backtest(choice_bps=)``: auto picks its level under an assumed cost, pays the traded cost (Dec 14)."""

import numpy as np
import pytest

from functools import partial

from statarb.params import Z_ENTER
from statarb.rescreen import universe_formation_backtest as _ufb

# Pinned to the fixed entry level this slice ran with (the universe default is 'auto' since Dec 15).
universe_formation_backtest = partial(_ufb, z_enter=Z_ENTER)
from statarb.synth import make_planted_universe

N = 252 + 63 * 3


@pytest.fixture(scope="module")
def frame():
    f, _ = make_planted_universe(6, 2, N, half_life=3.0, seed=11)
    return f


def _levels(r):
    return r.windows.loc[r.windows.selected > 0, "z_enter_mean"].to_numpy()


def test_none_and_traded_cost_are_the_old_book(frame):
    a = universe_formation_backtest(frame, z_enter="auto", spread_bps=6.0, slippage_bps=6.0)
    b = universe_formation_backtest(frame, z_enter="auto", spread_bps=6.0, slippage_bps=6.0, choice_bps=12.0)
    np.testing.assert_allclose(a.returns.to_numpy(), b.returns.to_numpy())
    assert a.trades == b.trades


def test_choice_cost_moves_levels_not_the_cost_paid_per_trade(frame):
    cheap = universe_formation_backtest(frame, z_enter="auto", spread_bps=10.0, slippage_bps=10.0, choice_bps=0.0)
    dear = universe_formation_backtest(frame, z_enter="auto", spread_bps=10.0, slippage_bps=10.0, choice_bps=200.0)
    assert len(_levels(cheap)) and _levels(cheap).mean() <= _levels(dear).mean()
    # at an assumed zero cost, auto equals the zero-cost choice, but the book still pays 20 bps per leg
    zero = universe_formation_backtest(frame, z_enter="auto", spread_bps=0.0, slippage_bps=0.0)
    np.testing.assert_allclose(_levels(cheap), _levels(zero))
    assert cheap.cost_paid > 0 and zero.cost_paid == 0


def test_ignored_for_fixed_level(frame):
    a = universe_formation_backtest(frame, z_enter=2.0, choice_bps=50.0)
    b = universe_formation_backtest(frame, z_enter=2.0)
    np.testing.assert_allclose(a.returns.to_numpy(), b.returns.to_numpy())


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf")])
def test_bad_values(frame, bad):
    with pytest.raises(ValueError):
        universe_formation_backtest(frame, z_enter="auto", choice_bps=bad)
