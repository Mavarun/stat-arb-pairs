"""Dec 14: committed random-cost universe results reproduce and the pre-registered verdicts recompute."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1214c", ROOT / "scripts" / "run_dec14_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec14_random_cost.csv")


def test_shape_costs_and_one_cell_reproduces():
    assert len(DF) == 3 * 20 * 3
    costs = DF.groupby("seed").cost_bps.nunique()
    assert (costs == 1).all()  # one draw per seed, shared by every row and arm
    assert all(abs(DF[DF.seed == s].cost_bps.iloc[0] - E.draw_cost(s)) < 1e-12 for s in E.SEEDS)
    fresh = E.run(seeds=list(E.SEEDS)[:3], half_lives=(5.0,), processes=1)
    old = DF[(DF.half_life == 5.0) & DF.seed.isin(list(E.SEEDS)[:3])].reset_index(drop=True)
    pd.testing.assert_frame_equal(fresh, old, check_exact=False, rtol=1e-9, atol=1e-12)


def test_h1_fails_h2_passes_so_it_ships_off():
    d = E.decide(DF)
    assert not d["H1"] and d["H2"] and not d["ship_on"]
    assert (d["n_ahead"], d["n_sig_better"], d["n_harm"]) == (2, 0, 0)


def test_half_life_3_ahead_but_not_significant_after_holm():
    p = E.decide(DF)["primary"].set_index("half_life")
    assert (p.loc[3.0, "wins"], p.loc[3.0, "losses"]) == (15, 5)
    assert p.loc[3.0, "sign_p"] < 0.05 < p.loc[3.0, "holm_p"]
    assert p.loc[3.0, "auto"] > p.loc[3.0, "z2.0"] and p.loc[5.0, "auto"] > p.loc[5.0, "z2.0"]
    assert p.loc[8.0, "auto"] == p.loc[8.0, "z2.0"] == 0.0
