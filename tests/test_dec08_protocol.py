"""Dec 8 protocol is frozen: design, fresh seeds, the per-seed cost draw, rules and dev observations."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_dec08_experiments as E  # noqa: E402


def test_frozen_design():
    assert list(E.SEEDS) == list(range(2400, 2440)) and E.DEV_SEEDS == (7, 8, 9)
    assert E.HALF_LIVES == (3.0, 5.0, 8.0) and E.COST_RANGE == (5.0, 20.0) and E.COST_KEY == 20261208
    assert E.ARMS == {"auto": "auto", "z2.0": 2.0} and E.GRID == (1.5, 2.0, 2.5, 3.0)
    assert (E.N, E.N_NOISE, E.N_PLANTED) == (1260, 8, 2)
    assert (E.H1_ROWS, E.H1_SIG, E.H2_DROP) == (2, 1, 0.10)
    assert "ships ON" in E.EXPECTATION


def test_seeds_are_fresh():
    used = set()
    for name in ("run_dec02_experiments", "run_dec04_experiments", "run_dec06_experiments", "run_nov24b_experiments"):
        m = __import__(name)
        used |= set(m.SEEDS) | set(getattr(m, "DEV_SEEDS", ()))
    assert not used & set(E.SEEDS) and not used & set(E.DEV_SEEDS) and not set(E.DEV_SEEDS) & set(E.SEEDS)


def test_cost_draw_is_fixed_in_range_and_spread():
    c = np.array([E.draw_cost(s) for s in E.SEEDS])
    assert ((c >= 5.0) & (c <= 20.0)).all()
    assert [round(E.draw_cost(s), 2) for s in E.DEV_SEEDS] == [11.47, 16.46, 6.4]
    assert E.draw_cost(2400) == E.draw_cost(2400)
    assert (c < 10).sum() >= 10 and (c > 10).sum() >= 10  # both sides of Dec 6's frozen cost


def test_dev_observation_reproduces_one_row():
    df = E.run(seeds=E.DEV_SEEDS, half_lives=(5.0,), processes=1)
    piv = df.pivot(index="seed", columns="arm", values="sharpe")
    d = piv["auto"] - piv["z2.0"]
    got = (int((d > 1e-12).sum()), int((d < -1e-12).sum()), int((d.abs() <= 1e-12).sum()))
    assert got == E.DEV_OBSERVATIONS[5.0]
    assert df.groupby("seed").cost_bps.nunique().eq(1).all()  # both arms pay the same drawn cost
