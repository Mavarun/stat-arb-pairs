"""Dec 2 post-hoc readings (decide nothing): a static wider band and the cost dependence."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1202p", ROOT / "scripts" / "run_dec02_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec02_auto_z_enter.csv")
PH = pd.read_csv(ROOT / "results" / "dec02_posthoc.csv")


def test_shape_and_one_half_life_reproduces():
    assert len(PH) == 3 * 20 * (3 + 2 * 2)
    fresh = E.posthoc(half_lives=(10.0,))
    old = PH[PH.half_life == 10.0].reset_index(drop=True)
    pd.testing.assert_frame_equal(fresh, old, check_exact=False, rtol=1e-9, atol=1e-12)


def test_a_static_2_5_band_beats_auto_everywhere():
    t = E.static_table(PH, DF)
    assert (t["z2.5"] > t["auto"]).all()  # auto's gain is mostly 'a wider band', not adaptivity
    assert (t["z1.5"] < t["z2.0"]).all()  # narrowing the band hurts in every row
    assert t.loc[5.0, "z2.5"] >= t.loc[5.0, "z2.0"] - 1e-3  # 2.5 even keeps the fast pairs' Sharpe


def test_auto_is_a_cost_hedge():
    t = E.cost_table(PH).set_index(["half_life", "cost_bps"])
    for hl in E.HALF_LIVES:
        cheap, dear = t.loc[(hl, 5.0)], t.loc[(hl, 20.0)]
        assert cheap.auto < cheap.fixed and cheap.losses > cheap.wins  # at 5 bps auto loses every row
        assert (dear.wins, dear.losses) == (20, 0) and dear.auto < 0  # at 20 bps it always helps, still loses
