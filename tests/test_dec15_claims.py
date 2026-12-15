"""Dec 15: committed powered-replication results reproduce and the pre-registered verdicts recompute."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1215c", ROOT / "scripts" / "run_dec15_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec15_powered.csv")


def test_shape_costs_and_one_cell_reproduces():
    assert len(DF) == 2 * 60 * 3
    assert (DF.groupby("seed").cost_bps.nunique() == 1).all()  # one draw per seed, shared by every row and arm
    assert all(abs(DF[DF.seed == s].cost_bps.iloc[0] - E.draw_cost(s)) < 1e-12 for s in E.SEEDS)
    fresh = E.run(seeds=list(E.SEEDS)[:2], half_lives=(5.0,), processes=1)
    old = DF[(DF.half_life == 5.0) & DF.seed.isin(list(E.SEEDS)[:2])].reset_index(drop=True)
    pd.testing.assert_frame_equal(fresh, old, check_exact=False, rtol=1e-9, atol=1e-12)


def test_h1_h2_h3_pass_so_it_ships_on():
    d = E.decide(DF)
    assert d["H1"] and d["H2"] and d["H3"] and d["ship_on"]
    assert (d["n_sig_better"], d["n_harm"]) == (2, 0)
    assert round(d["median_return_diff"], 4) == 0.0102


def test_both_rows_significant_after_holm():
    p = E.decide(DF)["primary"].set_index("half_life")
    assert (p.loc[3.0, "wins"], p.loc[3.0, "losses"]) == (42, 18)
    assert (p.loc[5.0, "wins"], p.loc[5.0, "losses"]) == (39, 20)
    assert round(p.loc[3.0, "holm_p"], 3) == 0.005 and round(p.loc[5.0, "holm_p"], 3) == 0.018
    assert round(p.loc[3.0, "z2.0"], 3) == 1.700 and round(p.loc[3.0, "auto"], 3) == 1.829
    assert round(p.loc[5.0, "z2.0"], 3) == 0.501 and round(p.loc[5.0, "auto"], 3) == 0.581
