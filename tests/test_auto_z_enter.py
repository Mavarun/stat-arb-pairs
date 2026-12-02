"""z_enter='auto': a formation-only, cost-aware entry level per block (Dec 2)."""

import numpy as np
import pytest

import statarb
from statarb.formation import AUTO_Z_ENTER_GRID, choose_z_enter, formation_trading_backtest
from statarb.synth import make_beta_trend_pair


def _pair(seed=3, hl=10.0):
    return make_beta_trend_pair(1260, trend_from=252, drift_per_year=0.0, half_life=hl, seed=seed)


def test_exported_and_default_is_fixed():
    assert "choose_z_enter" in statarb.__all__
    p = _pair()
    a = formation_trading_backtest(p.y, p.x)
    b = formation_trading_backtest(p.y, p.x, z_enter=2.0)
    assert a.sharpe == b.sharpe and (a.windows.z_enter_used == 2.0).all()


def test_auto_picks_from_grid_and_records_it():
    p = _pair()
    r = formation_trading_backtest(p.y, p.x, z_enter="auto")
    assert set(r.windows.z_enter_used) <= set(AUTO_Z_ENTER_GRID)
    assert r.windows.z_enter_used.nunique() > 1  # it really varies block to block


def test_single_level_grid_is_that_fixed_book():
    p = _pair()
    a = formation_trading_backtest(p.y, p.x, z_enter=2.5)
    b = formation_trading_backtest(p.y, p.x, z_enter="auto", z_enter_grid=(2.5,))
    assert a.sharpe == b.sharpe
    assert np.array_equal(a.positions.to_numpy(), b.positions.to_numpy())


def test_choice_reads_formation_bars_only():
    p = _pair()
    base = formation_trading_backtest(p.y, p.x, z_enter="auto")
    y2 = p.y.copy()
    y2.iloc[-63:] *= 1.3  # perturb the final trading block only
    late = formation_trading_backtest(y2, p.x, z_enter="auto")
    assert list(base.windows.z_enter_used) == list(late.windows.z_enter_used)
    cut = len(base.positions) - 63
    assert np.array_equal(base.positions.to_numpy()[:cut], late.positions.to_numpy()[:cut])


def test_higher_costs_never_lower_the_chosen_level_on_average():
    p = _pair(seed=4, hl=5.0)
    yf, xf = p.y.to_numpy()[:252], p.x.to_numpy()[:252]
    cheap = choose_z_enter(yf, xf, rate=0.0)
    dear = choose_z_enter(yf, xf, rate=0.01)  # 100 bps per leg: trading is almost never worth it
    assert dear >= cheap and dear == max(AUTO_Z_ENTER_GRID)


@pytest.mark.parametrize("kw", [{"z_enter": "best"}, {"z_enter": "auto", "hedge": "kalman"}])
def test_rejects_bad_auto(kw):
    p = _pair()
    with pytest.raises(ValueError):
        formation_trading_backtest(p.y, p.x, **kw)


def test_grid_must_clear_exit():
    p = _pair()
    with pytest.raises(ValueError):
        choose_z_enter(p.y.to_numpy()[:252], p.x.to_numpy()[:252], grid=(0.4, 2.0), z_exit=0.5)
