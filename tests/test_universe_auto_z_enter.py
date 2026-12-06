"""``universe_formation_backtest(z_enter="auto")``: per-pair, per-block entry level from formation bars (Dec 6)."""

import numpy as np
import pytest

from statarb.rescreen import universe_formation_backtest
from statarb.synth import make_planted_universe

N = 252 + 63 * 3


@pytest.fixture(scope="module")
def frame():
    f, _ = make_planted_universe(6, 2, N, half_life=5.0, seed=11)
    return f


def test_default_is_still_fixed_2(frame):
    a = universe_formation_backtest(frame)
    b = universe_formation_backtest(frame, z_enter=2.0)
    assert a.sharpe == b.sharpe and a.trades == b.trades
    traded = a.windows[a.windows.selected > 0]
    assert (traded.z_enter_mean == 2.0).all()


def test_one_level_grid_equals_fixed_book(frame):
    a = universe_formation_backtest(frame, z_enter="auto", z_enter_grid=(2.5,))
    b = universe_formation_backtest(frame, z_enter=2.5)
    np.testing.assert_allclose(a.returns.to_numpy(), b.returns.to_numpy())
    assert a.trades == b.trades


def test_auto_levels_come_from_grid(frame):
    r = universe_formation_backtest(frame, z_enter="auto")
    lv = r.windows.loc[r.windows.selected > 0, "z_enter_mean"]
    assert len(lv) and lv.between(1.5, 3.0).all()


def test_causal_last_block_change_leaves_earlier_returns(frame):
    a = universe_formation_backtest(frame, z_enter="auto")
    g = frame.copy()
    g.iloc[-20:] = g.iloc[-20:] * np.linspace(1.0, 1.3, 20)[:, None]
    b = universe_formation_backtest(g, z_enter="auto")
    cut = frame.index[-63]
    np.testing.assert_allclose(a.returns[a.returns.index < cut].to_numpy(),
                               b.returns[b.returns.index < cut].to_numpy())


def test_bad_values(frame):
    with pytest.raises(ValueError):
        universe_formation_backtest(frame, z_enter="auto", hedge="kalman")
    with pytest.raises(ValueError):
        universe_formation_backtest(frame, z_enter="best")
    with pytest.raises(ValueError):
        universe_formation_backtest(frame, z_enter="auto", z_enter_grid=())
