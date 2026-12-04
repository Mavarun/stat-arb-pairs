"""Dec 4: committed results reproduce and the pre-registered verdicts recompute."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1204c", ROOT / "scripts" / "run_dec04_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec04_static_z_enter.csv")


def test_shape_and_one_cell_reproduces():
    assert len(DF) == 3 * (2 + 2) * 20 * 3
    fresh = E.run(half_lives=(10.0,), delays=(1,), cost_bps=())
    old = DF[(DF.family == "primary") & (DF.half_life == 10.0) & (DF.delay == 1)].reset_index(drop=True)
    pd.testing.assert_frame_equal(fresh, old, check_exact=False, rtol=1e-9, atol=1e-12)


def test_verdicts_both_fail_so_it_ships_off():
    d = E.decide(DF)
    assert not d["H1"] and not d["H2"] and not d["ship_on"]
    assert (d["n_ahead"], d["n_sig_better"], d["n_harm"]) == (3, 0, 4)


def test_primary_rows_show_no_significant_edge():
    p = E.decide(DF)["primary"]
    assert (p.holm_p > 0.5).all()
    t = p.set_index(["half_life", "delay"])
    assert t.loc[(5.0, 0), "z2.5"] > t.loc[(5.0, 0), "auto"] and (t.loc[(5.0, 0), "wins"], t.loc[(5.0, 0), "losses"]) == (14, 6)


def test_harm_is_in_the_cost_rows_both_ends():
    c = E.decide(DF)["cost"].set_index(["half_life", "cost_bps"])
    harmed = c[(c.losses > c.wins) & (c.holm_p < 0.05) & (c["auto"] - c["z2.5"] > E.H2_DROP)]
    assert sorted(harmed.index) == [(5.0, 5.0), (5.0, 20.0), (10.0, 20.0), (20.0, 20.0)]
    assert (c.loc[(5.0, 5.0), "wins"], c.loc[(5.0, 5.0), "losses"]) == (2, 18)


def test_auto_moves_its_band_with_cost_and_static_cannot():
    m = DF[DF.family == "cost"].groupby(["half_life", "cost_bps", "arm"]).mean_z_enter.median()
    for hl in E.HALF_LIVES:
        assert m.loc[(hl, 5.0, "auto")] < 2.5 < m.loc[(hl, 20.0, "auto")]
