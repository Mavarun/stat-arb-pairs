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


def test_default_is_auto_with_ols_and_fixed_with_kalman_since_dec15(frame):
    a = universe_formation_backtest(frame)
    b = universe_formation_backtest(frame, z_enter="auto")
    np.testing.assert_allclose(a.returns.to_numpy(), b.returns.to_numpy())
    assert a.trades == b.trades
    k = universe_formation_backtest(frame, hedge="kalman")
    f = universe_formation_backtest(frame, hedge="kalman", z_enter=2.0)
    np.testing.assert_allclose(k.returns.to_numpy(), f.returns.to_numpy())
    traded = k.windows[k.windows.selected > 0]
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


def test_default_tied_to_dec06_verdict():
    import importlib.util
    import inspect
    from pathlib import Path

    import pandas as pd

    from statarb.params import Z_ENTER

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("e1206d", root / "scripts" / "run_dec06_experiments.py")
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    d = E.decide(pd.read_csv(root / "results" / "dec06_universe_auto_z.csv"))
    default = inspect.signature(universe_formation_backtest).parameters["z_enter"].default
    assert d["ship_on"] is False and Z_ENTER == 2.0 and default is None  # superseded by Dec 15


def test_exec_delay_zero_is_the_old_book_and_delay_shifts_trading(frame):
    a = universe_formation_backtest(frame)
    b = universe_formation_backtest(frame, exec_delay=0)
    np.testing.assert_allclose(a.returns.to_numpy(), b.returns.to_numpy())
    c = universe_formation_backtest(frame, exec_delay=1)
    assert not np.allclose(a.returns.to_numpy(), c.returns.to_numpy())
    assert len(c.returns) == len(a.returns)


def test_exec_delay_is_causal_and_validated(frame):
    a = universe_formation_backtest(frame, exec_delay=1, z_enter="auto")
    g = frame.copy()
    g.iloc[-20:] = g.iloc[-20:] * np.linspace(1.0, 1.3, 20)[:, None]
    b = universe_formation_backtest(g, exec_delay=1, z_enter="auto")
    cut = frame.index[-63]
    np.testing.assert_allclose(a.returns[a.returns.index < cut].to_numpy(),
                               b.returns[b.returns.index < cut].to_numpy())
    for bad in (-1, 1.5):
        with pytest.raises(ValueError):
            universe_formation_backtest(frame, exec_delay=bad)


def test_default_tied_to_dec14_verdict():
    import importlib.util
    import inspect
    from pathlib import Path

    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("e1214d", root / "scripts" / "run_dec14_experiments.py")
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    d = E.decide(pd.read_csv(root / "results" / "dec14_random_cost.csv"))
    default = inspect.signature(universe_formation_backtest).parameters["z_enter"].default
    assert d["ship_on"] is False and not d["H1"] and d["H2"] and default is None  # superseded by Dec 15
    assert inspect.signature(universe_formation_backtest).parameters["choice_bps"].default is None


def test_default_tied_to_dec15_verdict():
    import importlib.util
    import inspect
    from pathlib import Path

    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("e1215d", root / "scripts" / "run_dec15_experiments.py")
    E = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(E)
    d = E.decide(pd.read_csv(root / "results" / "dec15_powered.csv"))
    default = inspect.signature(universe_formation_backtest).parameters["z_enter"].default
    assert d["ship_on"] is True and d["H1"] and d["H2"] and d["H3"]
    assert default is None  # None resolves to "auto" with the OLS hedge
