"""Dec 15 protocol is frozen: design, cost stream, fresh seeds, rules, sizing and dev observations."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_dec15_experiments as E  # noqa: E402


def test_frozen_design():
    assert list(E.SEEDS) == list(range(2500, 2560)) and E.DEV_SEEDS == (10, 11, 12)
    assert E.HALF_LIVES == (3.0, 5.0) and E.DROPPED_HALF_LIFE == 8.0
    assert E.COST_RANGE == (5.0, 20.0) and E.COST_SEED == 1515
    assert E.ARMS == {"auto": ("auto", None), "z2.0": (2.0, None), "auto@10": ("auto", 10.0)}
    assert E.DECISION_ARMS == ("z2.0", "auto") and E.GRID == (1.5, 2.0, 2.5, 3.0)
    assert (E.N, E.N_NOISE, E.N_PLANTED) == (1260, 8, 2)
    assert (E.H1_SIG, E.H2_DROP, E.H3_MIN, E.N_ROWS) == (1, 0.10, 0.0, 2)


def test_sizing_was_computed_with_statarb_power():
    assert E.power_table() == E.POWER
    assert E.POWER[60][0] == 40  # wins needed of 60 under Holm over 2 rows


def test_dropped_row_is_justified_by_dec14_discovery():
    import pandas as pd

    d = pd.read_csv(E.RESULTS / "dec14_random_cost.csv")
    sel = d[d.arm == "z2.0"].groupby("half_life").mean_selected.mean().round(2).to_dict()
    assert sel == E.DEC14_DISCOVERY
    assert sel[E.DROPPED_HALF_LIFE] < 0.25 < min(sel[h] for h in E.HALF_LIVES)


def test_cost_stream_is_new_and_seeded_log_uniform():
    import run_dec14_experiments as D14

    c = np.array([E.draw_cost(s) for s in E.SEEDS])
    assert ((c >= 5.0) & (c <= 20.0)).all() and len(set(c.round(9))) == 60
    assert E.draw_cost(2500) != D14.draw_cost(2500)
    assert {s: round(E.draw_cost(s), 2) for s in E.DEV_SEEDS} == E.DEV_COSTS


def test_seeds_are_fresh():
    used = set()
    for name in ("run_dec02_experiments", "run_dec04_experiments", "run_dec06_experiments",
                 "run_dec14_experiments", "run_nov24b_experiments"):
        mod = __import__(name)
        used |= set(mod.SEEDS) | set(getattr(mod, "DEV_SEEDS", ()))
    assert not used & set(E.SEEDS) and not used & set(E.DEV_SEEDS) and not set(E.DEV_SEEDS) & set(E.SEEDS)


def test_dev_observation_reproduces_one_cell():
    df = E.run(seeds=E.DEV_SEEDS, half_lives=(3.0,), processes=1)
    assert E.dev_observations(df) == {3.0: E.DEV_OBSERVATIONS[3.0]}
    assert "ships ON" in E.EXPECTATION
