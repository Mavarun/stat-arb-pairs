"""Dec 2: committed results reproduce and the pre-registered verdicts recompute."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1202c", ROOT / "scripts" / "run_dec02_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec02_auto_z_enter.csv")


def test_shape_and_one_cell_reproduces():
    assert len(DF) == 3 * 2 * 20 * 2
    fresh = E.run(half_lives=(20.0,), delays=(0,))
    old = DF[(DF.half_life == 20.0) & (DF.delay == 0)].reset_index(drop=True)
    pd.testing.assert_frame_equal(fresh, old, check_exact=False, rtol=1e-9, atol=1e-12)


def test_verdicts():
    d = E.decide(DF)
    assert d["H1"] and d["H2"] and d["ship_on"]
    assert (d["n_ahead"], d["n_sig_better"], d["n_harm"]) == (4, 3, 0)
    t = d["table"].set_index(["half_life", "delay"])
    # the slow rows turn from losing to (about) break-even; the 4 significant-or-ahead rows are 10/20
    assert t.loc[(20.0, 0), "fixed"] < 0 < t.loc[(20.0, 0), "auto"]
    assert (t.loc[(20.0, 0), "wins"], t.loc[(20.0, 0), "losses"]) == (17, 3) and t.loc[(20.0, 0), "holm_p"] < 0.05
    assert (t.loc[(10.0, 1), "wins"], t.loc[(10.0, 1), "losses"]) == (16, 4) and t.loc[(10.0, 1), "holm_p"] < 0.05


def test_half_life_5_regression_is_reported_not_hidden():
    t = E.decide(DF)["table"].set_index(["half_life", "delay"])
    for d in (0, 1):
        r = t.loc[(5.0, d)]
        assert r.auto < r.fixed and (r.wins, r.losses) == (7, 13) and r.holm_p > 0.05
    assert t.loc[(5.0, 0), "fixed"] - t.loc[(5.0, 0), "auto"] > 0.10  # material, but not significant


def test_auto_trades_less_and_sits_higher():
    m = DF.groupby(["half_life", "delay", "arm"])[["cost", "trades", "mean_z_enter"]].median()
    for hl in E.HALF_LIVES:
        for d in E.DELAYS:
            a, f = m.loc[(hl, d, "auto")], m.loc[(hl, d, "fixed")]
            assert a.cost < f.cost and a.trades <= f.trades and a.mean_z_enter > 2.0
