"""Dec 6 post-hoc readings: the band table recomputes and the cost sweep shows where fixed 2.0 sits best."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1206p", ROOT / "scripts" / "run_dec06_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec06_universe_auto_z.csv")
BAND = pd.read_csv(ROOT / "results" / "dec06_band.csv")
SW = pd.read_csv(ROOT / "results" / "dec06_cost_sweep.csv")


def test_band_table_recomputes():
    pd.testing.assert_frame_equal(E.band_table(DF), BAND, check_exact=False, rtol=1e-9, check_dtype=False)


def test_auto_trades_less_and_pays_less_only_when_costs_are_high():
    b = BAND.set_index(["half_life", "cost_bps"])
    for hl in (3.0, 5.0):
        assert b.loc[(hl, 20.0), "cost_auto"] < b.loc[(hl, 20.0), "cost_z2.0"]
        assert b.loc[(hl, 5.0), "trades_auto"] > b.loc[(hl, 5.0), "trades_z2.0"]
    assert (b.loc[8.0, "flat_runs"] == 5).all()


def test_sweep_is_worst_for_auto_at_the_frozen_cost():
    s = SW.set_index("cost_bps")
    assert list(s.index) == list(E.SWEEP_BPS)
    assert s.median_diff.idxmin() == 10.0 and s.loc[10.0, "median_diff"] < 0
    assert (s.drop(index=10.0).median_diff > 0).all()
    assert (s.loc[10.0, "wins"], s.loc[10.0, "losses"]) == (8, 12)
    assert s.auto_level.is_monotonic_increasing
    # the 10 bps sweep row is the primary half-life 3 row of the decision run
    p = E.decide(DF)["primary"].set_index("half_life")
    assert abs(s.loc[10.0, "auto"] - p.loc[3.0, "auto"]) < 1e-12


DL = pd.read_csv(ROOT / "results" / "dec06_delay.csv")


def test_delay_reading():
    d = DL.set_index("half_life")
    # the delay-0 column is the decision run's fixed 2.0 primary row
    p = E.decide(DF)["primary"].set_index("half_life")
    for hl in E.HALF_LIVES:
        assert abs(d.loc[hl, "z2.0_d0"] - p.loc[hl, "z2.0"]) < 1e-12
    assert d.loc[3.0, "delay_cost_median"] < -0.5 and d.loc[3.0, "z2.0_d1"] < d.loc[3.0, "z2.0_d0"] / 2
    assert [(int(d.loc[h, "wins_d1"]), int(d.loc[h, "losses_d1"])) for h in E.HALF_LIVES] == [(12, 8), (10, 10), (8, 7)]
