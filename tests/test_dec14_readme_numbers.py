"""Numbers in the README's Dec 14 slice match the committed results."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
HEAD = "## Dec 14 slice:"
SEC = README[README.index(HEAD): README.index("## Dec 6 slice:")]
FLAT = " ".join(SEC.split())
spec = importlib.util.spec_from_file_location("e1214r", ROOT / "scripts" / "run_dec14_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec14_random_cost.csv")
BK = pd.read_csv(ROOT / "results" / "dec14_buckets.csv")
MS = pd.read_csv(ROOT / "results" / "dec14_misestimate.csv").set_index(["comparison", "half_life"])
PW = pd.read_csv(ROOT / "results" / "dec14_power.csv").set_index("n_seeds")
D = E.decide(DF)


def test_order_newest_first():
    assert README.index("## Nov 8 slice:") < README.index(HEAD) < README.index("## Dec 6 slice:")


def test_verdict_line():
    assert not D["H1"] and D["H2"] and "**H1 fails and H2 passes, so it ships OFF." in SEC


def test_cost_draws():
    c = DF.groupby("seed").cost_bps.first()
    assert f"run from {c.min():.2f} to {c.max():.2f} bps, median {c.median():.2f}" in FLAT


def test_tables():
    for _, r in D["primary"].iterrows():
        assert (f"| {r.half_life:g} | {r['z2.0']:.3f} | {r.auto:.3f} | {int(r.wins)} / {int(r.losses)} | "
                f"{r.sign_p:.3f} | {r.holm_p:.3f} |") in SEC
    for _, r in BK[BK.half_life == 3.0].iterrows():
        assert (f"| 3 | {r.bucket} | {int(r.n)} | {int(r.wins)} / {int(r.losses)} | {r.median_diff:+.3f} | "
                f"{r.auto_level:.2f} |") in SEC


def test_prose_numbers():
    p = D["primary"].set_index("half_life")
    assert f"raw sign p of {p.loc[3.0, 'sign_p']:.3f}, which is {p.loc[3.0, 'holm_p']:.3f} after Holm" in FLAT
    g = DF.groupby(["half_life", "arm"])[["trades", "mean_z_enter", "mean_selected"]].median()
    assert (f"median {g.loc[(3.0, 'auto'), 'trades']:g} trades vs {g.loc[(3.0, 'z2.0'), 'trades']:g}) at a lower "
            f"median level ({g.loc[(3.0, 'auto'), 'mean_z_enter']:.2f})") in FLAT
    assert f"median {g.loc[(8.0, 'z2.0'), 'mean_selected']:.2f} selected per block" in FLAT
    flat8 = int((DF[(DF.arm == "z2.0") & (DF.half_life == 8.0)].sharpe == 0).sum())
    assert f"{flat8} of 20 seeds are flat" in FLAT
    m = MS.loc[("auto@10 vs z2.0", 3.0)]
    assert f"`auto@10` is {int(m.wins)} / {int(m.losses)} against fixed 2.0 at half-life 3 (median {m.median_b:.3f})" in FLAT
    assert MS.loc["auto vs auto@10"].holm_p.min() > 0.43
    assert (f"needs {int(PW.loc[20, 'wins_needed'])} of 20 wins" in FLAT
            and f"probability {PW.loc[20, 'power']:.3f}; with 60 seeds the probability is {PW.loc[60, 'power']:.3f}" in FLAT)
