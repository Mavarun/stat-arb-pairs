"""Dec 15 post-hoc readings (decide nothing): cost buckets, the misestimated-cost arm, effect sizes, Dec 14 + Dec 15."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("e1215p", ROOT / "scripts" / "run_dec15_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec15_powered.csv")


def _same(got, name):
    pd.testing.assert_frame_equal(got.reset_index(drop=True), pd.read_csv(ROOT / "results" / name),
                                  check_exact=False, rtol=1e-9, atol=1e-12, check_dtype=False)


def test_tables_reproduce():
    _same(E.bucket_table(DF), "dec15_buckets.csv")
    _same(E.misestimate_table(DF), "dec15_misestimate.csv")
    _same(E.effect_table(DF), "dec15_effect.csv")
    _same(E.pooled_with_dec14(DF), "dec15_pooled_dec14.csv")


def test_auto_ahead_in_every_cost_bucket_and_its_level_rises_with_cost():
    b = E.bucket_table(DF)
    assert (b.wins > b.losses).all() and (b.median_diff > 0).all()
    for hl in (3.0, 5.0):
        lv = b[b.half_life == hl].auto_level.to_numpy()
        assert (lv[1:] > lv[:-1]).all()


def test_knowing_the_cost_is_where_the_edge_comes_from():
    m = E.misestimate_table(DF).set_index(["comparison", "half_life"])
    assert m.loc[("auto@10 vs z2.0", 3.0), "holm_p"] == 1.0 and m.loc[("auto@10 vs z2.0", 5.0), "holm_p"] == 1.0
    assert (m.loc[("auto vs auto@10", 3.0), "wins"], m.loc[("auto vs auto@10", 3.0), "losses"]) == (45, 12)
    assert m.loc[("auto vs auto@10", 3.0), "holm_p"] < 0.001


def test_effect_ci_excludes_zero_and_matches_the_sizing_range():
    e = E.effect_table(DF).set_index("half_life")
    assert (e.ci_lo > 0).all()
    assert round(e.loc[3.0, "win_rate"], 3) == 0.700 and round(e.loc[5.0, "win_rate"], 3) == 0.661
    p = E.pooled_with_dec14(DF).set_index("half_life")
    assert (p.loc[3.0, "wins"], p.loc[3.0, "losses"]) == (57, 23) and (p.loc[5.0, "wins"], p.loc[5.0, "losses"]) == (50, 29)
