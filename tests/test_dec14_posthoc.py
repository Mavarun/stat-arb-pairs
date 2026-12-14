"""Dec 14 post-hoc readings (decide nothing): cost buckets, the misestimated-cost arm and the power reading."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1214p", ROOT / "scripts" / "run_dec14_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec14_random_cost.csv")


def _same(got, name):
    pd.testing.assert_frame_equal(got.reset_index(drop=True), pd.read_csv(ROOT / "results" / name),
                                  check_exact=False, rtol=1e-9, atol=1e-12, check_dtype=False)


def test_tables_reproduce():
    _same(E.bucket_table(DF), "dec14_buckets.csv")
    _same(E.misestimate_table(DF), "dec14_misestimate.csv")
    _same(E.power_table(), "dec14_power.csv")


def test_half_life_3_edge_holds_in_every_cost_bucket_and_level_rises_with_cost():
    b = E.bucket_table(DF)
    h3 = b[b.half_life == 3.0].set_index("bucket")
    assert (h3.wins > h3.losses).all() and (h3.median_diff > 0).all()
    assert list(h3.n) == [8, 7, 5] and (h3.loc["8-12.5", "wins"], h3.loc["8-12.5", "losses"]) == (6, 1)
    assert h3.auto_level.is_monotonic_increasing


def test_knowing_the_cost_adds_little_on_these_seeds():
    m = E.misestimate_table(DF).set_index(["comparison", "half_life"])
    assert (m.loc[("auto@10 vs z2.0", 3.0), "wins"], m.loc[("auto@10 vs z2.0", 3.0), "losses"]) == (14, 6)
    assert (m.loc["auto vs auto@10"].holm_p > 0.4).all()


def test_power_reading():
    p = E.power_table().set_index("n_seeds")
    assert p.loc[20, "wins_needed"] == 16 and 0.4 < p.loc[20, "power"] < 0.43
    assert p.loc[60, "power"] > 0.9
