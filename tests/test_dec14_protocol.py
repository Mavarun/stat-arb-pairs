"""Dec 14 protocol is frozen: design, cost draw, fresh seeds, rules and dev observations."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_dec14_experiments as E  # noqa: E402


def test_frozen_design():
    assert list(E.SEEDS) == list(range(2400, 2420)) and E.DEV_SEEDS == (7, 8, 9)
    assert E.HALF_LIVES == (3.0, 5.0, 8.0) and E.COST_RANGE == (5.0, 20.0) and E.COST_SEED == 1414
    assert E.ARMS == {"auto": ("auto", None), "z2.0": (2.0, None), "auto@10": ("auto", 10.0)}
    assert E.DECISION_ARMS == ("z2.0", "auto") and E.GRID == (1.5, 2.0, 2.5, 3.0)
    assert (E.N, E.N_NOISE, E.N_PLANTED) == (1260, 8, 2)
    assert (E.H1_ROWS, E.H1_SIG, E.H2_DROP) == (2, 1, 0.10)


def test_cost_draw_is_seeded_log_uniform_in_range():
    c = np.array([E.draw_cost(s) for s in E.SEEDS])
    assert ((c >= 5.0) & (c <= 20.0)).all() and len(set(c.round(9))) == 20
    assert E.draw_cost(2400) == E.draw_cost(2400)
    big = np.log([E.draw_cost(s) for s in range(10_000, 14_000)])
    assert abs(big.mean() - np.log(10.0)) < 0.03  # log-uniform on [5, 20]: median 10 bps


def test_seeds_are_fresh():
    used = set()
    for name in ("run_dec02_experiments", "run_dec04_experiments", "run_dec06_experiments", "run_nov24b_experiments"):
        used |= set(__import__(name).SEEDS) | set(getattr(__import__(name), "DEV_SEEDS", ()))
    assert not used & set(E.SEEDS) and not set(E.DEV_SEEDS) & set(E.SEEDS)


def test_dev_observation_reproduces_one_cell():
    df = E.run(seeds=E.DEV_SEEDS, half_lives=(5.0,), processes=1)
    assert E.dev_observations(df) == {5.0: E.DEV_OBSERVATIONS[5.0]}
    assert "ships OFF" in E.EXPECTATION
