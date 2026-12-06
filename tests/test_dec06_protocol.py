"""Dec 6 protocol is frozen: design, fresh seeds, rules and dev observations."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_dec06_experiments as E  # noqa: E402


def test_frozen_design():
    assert list(E.SEEDS) == list(range(2300, 2320))
    assert E.HALF_LIVES == (3.0, 5.0, 8.0) and E.BASE_BPS == 10.0 and E.COST_BPS == (5.0, 20.0)
    assert E.ARMS == {"auto": "auto", "z2.0": 2.0} and E.GRID == (1.5, 2.0, 2.5, 3.0)
    assert (E.N, E.N_NOISE, E.N_PLANTED) == (1260, 8, 2)
    assert (E.H1_ROWS, E.H1_SIG, E.H2_DROP) == (2, 1, 0.10)
    cells = list(E._cells(E.HALF_LIVES, E.COST_BPS))
    assert sum(f == "primary" for f, *_ in cells) == 3 and sum(f == "cost" for f, *_ in cells) == 6


def test_seeds_are_fresh():
    used = set()
    for name in ("run_dec02_experiments", "run_dec04_experiments", "run_nov24b_experiments"):
        used |= set(__import__(name).SEEDS)
    assert not used & set(E.SEEDS) and not set(E.DEV_SEEDS) & set(E.SEEDS)


def test_dev_observation_reproduces_one_cell():
    df = E.run(seeds=E.DEV_SEEDS, half_lives=(5.0,), cost_bps=(), processes=1)
    piv = df.pivot(index="seed", columns="arm", values="sharpe")
    d = piv["auto"] - piv["z2.0"]
    got = (int((d > 1e-12).sum()), int((d < -1e-12).sum()), int((d.abs() <= 1e-12).sum()))
    assert got == E.DEV_OBSERVATIONS[("primary", 5.0, 10.0)]
    assert "ships OFF" in E.EXPECTATION
