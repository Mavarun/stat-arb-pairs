"""Dec 6: committed universe results reproduce and the pre-registered verdicts recompute."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1206c", ROOT / "scripts" / "run_dec06_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec06_universe_auto_z.csv")


def test_shape_and_one_cell_reproduces():
    assert len(DF) == 3 * 3 * 20 * 2
    fresh = E.run(seeds=list(E.SEEDS)[:4], half_lives=(5.0,), cost_bps=(), processes=1)
    old = DF[(DF.family == "primary") & (DF.half_life == 5.0) & DF.seed.isin(list(E.SEEDS)[:4])].reset_index(drop=True)
    pd.testing.assert_frame_equal(fresh, old, check_exact=False, rtol=1e-9, atol=1e-12)


def test_h1_fails_h2_passes_so_it_ships_off():
    d = E.decide(DF)
    assert not d["H1"] and d["H2"] and not d["ship_on"]
    assert (d["n_ahead"], d["n_sig_better"], d["n_harm"]) == (0, 0, 0)


def test_primary_rows_behind_but_not_significant():
    p = E.decide(DF)["primary"].set_index("half_life")
    assert (p["auto"] <= p["z2.0"]).all() and (p.holm_p == 1.0).all()
    assert (p.loc[3.0, "wins"], p.loc[3.0, "losses"]) == (8, 12)
    assert (p.loc[5.0, "wins"], p.loc[5.0, "losses"]) == (9, 11)


def test_cost_rows_go_auto_s_way_at_both_ends():
    c = E.decide(DF)["cost"].set_index(["half_life", "cost_bps"])
    sig = c[(c.wins > c.losses) & (c.holm_p < 0.05)]
    assert sorted(sig.index) == [(3.0, 5.0), (3.0, 20.0), (5.0, 20.0), (8.0, 20.0)]
    assert (c.loc[(3.0, 20.0), "wins"], c.loc[(3.0, 20.0), "losses"]) == (18, 2)


def test_band_moves_with_cost():
    a = DF[DF.arm == "auto"].groupby(["half_life", "cost_bps"]).mean_z_enter.median()
    for hl in E.HALF_LIVES:
        assert a.loc[(hl, 5.0)] < a.loc[(hl, 10.0)] < a.loc[(hl, 20.0)]
