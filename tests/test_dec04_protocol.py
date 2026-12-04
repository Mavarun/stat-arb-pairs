"""Dec 4: design and rules are frozen, the seeds are fresh, and the dev observations hold."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e1204", ROOT / "scripts" / "run_dec04_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def test_frozen_design():
    assert list(E.SEEDS) == list(range(2200, 2220)) and E.DEV_SEEDS == (4, 5, 6)
    assert E.HALF_LIVES == (5.0, 10.0, 20.0) and E.DELAYS == (0, 1)
    assert E.BASE_BPS == 10.0 and E.COST_BPS == (5.0, 20.0) and E.GRID == (1.5, 2.0, 2.5, 3.0)
    assert E.ARMS == {"auto": "auto", "z2.5": 2.5, "z2.0": 2.0}
    assert (E.H1_ROWS, E.H1_SIG, E.H2_DROP) == (4, 2, 0.10)


def test_seeds_are_fresh():
    others = [f.read_text() for f in (ROOT / "scripts").glob("run_*.py") if f.name != "run_dec04_experiments.py"]
    used = [lo for lo in range(2200, 2220) for t in others if f"range({lo}," in t or f"({lo}," in t]
    assert not used
    assert not set(E.DEV_SEEDS) & set(E.SEEDS)


def test_cells_cover_primary_and_cost_rows():
    cells = list(E._cells(E.HALF_LIVES, E.DELAYS, E.COST_BPS))
    assert len(cells) == 12
    assert sum(c[0] == "primary" for c in cells) == 6
    assert all(c[2] == 0 for c in cells if c[0] == "cost")


def test_dev_observations():
    df = E.run(seeds=E.DEV_SEEDS)
    piv = df.pivot_table(index=["family", "half_life", "delay", "cost_bps", "seed"], columns="arm", values="sharpe")
    d = piv["z2.5"] - piv["auto"]
    prim, cost = d.xs("primary", level="family"), d.xs("cost", level="family")
    assert ((prim > 1e-12).sum(), (prim < -1e-12).sum()) == (13, 5)
    assert (cost.xs(20.0, level="cost_bps") < 0).all()
    assert (cost.xs(5.0, level="cost_bps") > 0).sum() == 6
    assert (prim.xs(5.0, level="half_life") > 0).all()
