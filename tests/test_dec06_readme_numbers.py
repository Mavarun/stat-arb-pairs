"""Numbers in the README's Dec 6 slice match the committed results."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
HEAD = "## Dec 6 slice:"
SEC = README[README.index(HEAD): README.index("## Dec 4 slice:")]
spec = importlib.util.spec_from_file_location("e1206r", ROOT / "scripts" / "run_dec06_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec06_universe_auto_z.csv")
BAND = pd.read_csv(ROOT / "results" / "dec06_band.csv").set_index(["half_life", "cost_bps"])
SW = pd.read_csv(ROOT / "results" / "dec06_cost_sweep.csv")
D = E.decide(DF)


def test_order_newest_first():
    assert README.index("## Nov 8 slice:") < README.index(HEAD) < README.index("## Dec 4 slice:")


def test_verdict_line():
    assert not D["H1"] and D["H2"] and "**H1 fails and H2 passes, so it ships OFF." in SEC


def test_tables():
    for _, r in D["primary"].iterrows():
        assert f"| {r.half_life:g} | {r['z2.0']:.3f} | {r.auto:.3f} | {int(r.wins)} / {int(r.losses)} | {r.holm_p:.3f} |" in SEC
    for _, r in D["cost"].iterrows():
        assert (f"| {r.half_life:g} | {r.cost_bps:g} | {r['z2.0']:.3f} | {r.auto:.3f} | {int(r.wins)} / {int(r.losses)} | "
                f"{r.holm_p:.3f} |") in SEC
    for _, r in SW.iterrows():
        assert (f"| {r.cost_bps:g} | {r['z2.0']:.3f} | {r.auto:.3f} | {r.median_diff:+.3f} | {int(r.wins)} / "
                f"{int(r.losses)} | {r.auto_level:.2f} |") in SEC


def test_prose_numbers():
    b3 = BAND.loc[3.0]
    s = " ".join(SEC.split())
    assert (f"band is {b3.loc[5.0, 'mean_z_enter_auto']:.2f} at 5 bps, {b3.loc[10.0, 'mean_z_enter_auto']:.2f} at 10 bps "
            f"and {b3.loc[20.0, 'mean_z_enter_auto']:.2f} at 20 bps") in s
    assert (f"trades {b3.loc[5.0, 'trades_auto']:g} times against fixed 2.0's {b3.loc[5.0, 'trades_z2.0']:g} at 5 bps, "
            f"and {b3.loc[20.0, 'trades_auto']:g} times at 20 bps") in s
    assert f"flat for the whole sample on {int(BAND.loc[(8.0, 10.0), 'flat_runs'])} of 20 seeds" in s
    c = D["cost"]
    assert f"significantly better in {int(((c.wins > c.losses) & (c.holm_p < 0.05)).sum())} of 6 cost rows" in s


def test_delay_numbers():
    d = pd.read_csv(ROOT / "results" / "dec06_delay.csv").set_index("half_life")
    s = " ".join(SEC.split())
    assert f"falls {d.loc[3.0, 'z2.0_d0']:.3f} -> {d.loc[3.0, 'z2.0_d1']:.3f}" in s
    assert f"(median paired change {d.loc[3.0, 'delay_cost_median']:.3f})" in s
    assert (f"12 / 8 at half-life 3 ({d.loc[3.0, 'auto_d1']:.3f} vs {d.loc[3.0, 'z2.0_d1']:.3f}), 10 / 10 at 5 and "
            f"8 / 7 at 8") in s
