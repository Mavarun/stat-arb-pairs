"""Dec 2: the design and rules are frozen, the seeds are fresh, and the dev observations hold."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1202", ROOT / "scripts" / "run_dec02_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def test_frozen_design():
    assert list(E.SEEDS) == list(range(2100, 2120)) and E.DEV_SEEDS == (1, 2, 3)
    assert E.HALF_LIVES == (5.0, 10.0, 20.0) and E.DELAYS == (0, 1) and E.GRID == (1.5, 2.0, 2.5, 3.0)
    assert E.ARMS == {"fixed": 2.0, "auto": "auto"} and (E.H1_ROWS, E.H1_SIG, E.H2_DROP) == (4, 2, 0.10)


def test_seeds_are_fresh():
    others = [f.read_text() for f in (ROOT / "scripts").glob("run_*.py") if f.name != "run_dec02_experiments.py"]
    assert not any(f"range({lo}," in t for t in others for lo in range(2100, 2120))
    assert not set(E.DEV_SEEDS) & set(E.SEEDS)


def test_dev_observations():
    df = E.run(seeds=E.DEV_SEEDS)
    piv = df.pivot_table(index=["half_life", "delay", "seed"], columns="arm", values="sharpe")
    d = piv["auto"] - piv["fixed"]
    assert ((d > 1e-12).sum(), (d < -1e-12).sum()) == (8, 10)
    assert (d.xs((10.0, 1), level=["half_life", "delay"]) > 0).all()
    assert (d.xs((5.0, 0), level=["half_life", "delay"]) < 0).all()
