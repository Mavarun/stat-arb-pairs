"""Dec 4 post-hoc readings (decide nothing): the Dec 2 ship replicates, and the per-block choice is weak."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1204p", ROOT / "scripts" / "run_dec04_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec04_static_z_enter.csv")
BC = pd.read_csv(ROOT / "results" / "dec04_block_choices.csv")


def test_dec02_ship_replicates_on_fresh_seeds():
    t = E.replication(DF)
    ahead = t["auto"] > t["z2.0"]
    sig = (t.wins > t.losses) & (t.holm_p < 0.05)
    harm = (t.losses > t.wins) & (t.holm_p < 0.05)
    # the Dec 2 rules (>= 4 ahead, >= 2 significant, no significant harm) pass again
    assert int(ahead.sum()) == 5 and int(sig.sum()) == 3 and not harm.any()
    r = t.set_index(["half_life", "delay"]).loc[(5.0, 0)]
    assert r["auto"] < r["z2.0"] and (r.wins, r.losses) == (9, 11)  # the fast-pair cost again, not significant


def test_block_csv_shape_and_one_seed_reproduces():
    assert len(BC) == 3 * 20 * 16
    fresh = E.block_choices(seeds=(2207,), half_lives=(10.0,))
    old = BC[(BC.half_life == 10.0) & (BC.seed == 2207)].reset_index(drop=True)
    pd.testing.assert_frame_equal(fresh, old, check_exact=False, rtol=1e-9, atol=1e-12)


def test_choice_beats_chance_only_a_little():
    s = E.choice_skill(BC).set_index("half_life")
    assert (s.match > 0.25).all() and (s.match < 0.33).all()
    assert s.loc[5.0, "match_p"] < 0.05 and s.loc[20.0, "match_p"] > 0.05
    assert (s.spearman.between(0.1, 0.25)).all()
    # the hindsight oracle earns far more per block than auto; auto is only level with static 2.5
    assert (s.oracle_bps > 1.5 * s.auto_bps).all()
    assert (abs(s.auto_bps - s["z2.5_bps"]) < 4).all()


def test_chosen_level_flips_about_every_other_block():
    flips = BC.groupby(["half_life", "seed"]).chosen.apply(lambda c: (c.diff().abs() > 0).mean())
    assert 0.4 < flips.median() < 0.6
