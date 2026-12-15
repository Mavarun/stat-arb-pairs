"""Numbers in the README's Dec 15 slice match the committed results."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
README = (ROOT / "README.md").read_text()
HEAD = "## Dec 15 slice:"
SEC = README[README.index(HEAD): README.index("## Dec 14 slice:")]
FLAT = " ".join(SEC.split())
spec = importlib.util.spec_from_file_location("e1215r", ROOT / "scripts" / "run_dec15_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec15_powered.csv")
BK = pd.read_csv(ROOT / "results" / "dec15_buckets.csv")
MS = pd.read_csv(ROOT / "results" / "dec15_misestimate.csv").set_index(["comparison", "half_life"])
EF = pd.read_csv(ROOT / "results" / "dec15_effect.csv").set_index("half_life")
PD = pd.read_csv(ROOT / "results" / "dec15_pooled_dec14.csv").set_index("half_life")
D = E.decide(DF)


def test_order_newest_first():
    assert README.index("## Nov 8 slice:") < README.index(HEAD) < README.index("## Dec 14 slice:")


def test_verdict_and_default():
    assert D["ship_on"] and "**H1, H2 and H3 pass, so it ships ON:" in SEC
    assert f"difference is {D['median_return_diff']:+.4f}" in FLAT


def test_costs_and_sizing():
    c = DF.groupby("seed").cost_bps.first()
    assert f"run from {c.min():.2f} to {c.max():.2f} bps, median {c.median():.2f}" in FLAT
    k, pw = E.POWER[60]
    assert f"passes with {k} of 60 wins" in FLAT and " / ".join(f"{x:.3f}" for x in pw) in FLAT
    assert " / ".join(f"{x:.3f}" for x in E.POWER[20][1]) in FLAT
    dd = E.DEC14_DISCOVERY
    assert f"kept {dd[8.0]:.2f} pairs per block there ({dd[3.0]:.2f} and {dd[5.0]:.2f}" in FLAT


def test_tables():
    for _, r in D["primary"].iterrows():
        assert (f"| {r.half_life:g} | {r['z2.0']:.3f} | {r.auto:.3f} | {int(r.wins)} / {int(r.losses)} | "
                f"{r.sign_p:.3f} | {r.holm_p:.3f} |") in SEC
    for _, r in BK.iterrows():
        assert (f"| {r.half_life:g} | {r.bucket} | {int(r.n)} | {int(r.wins)} / {int(r.losses)} | {r.median_diff:+.3f} | "
                f"{r.auto_level:.2f} |") in SEC


def test_prose_numbers():
    m = MS.loc[("auto vs auto@10", 3.0)]
    assert f"auto beats `auto@10` {int(m.wins)} / {int(m.losses)} at half-life 3" in FLAT
    assert (MS.loc["auto@10 vs z2.0"].holm_p == 1.0).all() and "(Holm p 1.000 in both rows)" in FLAT
    assert f"win rates {EF.loc[3.0, 'win_rate']:.3f} and {EF.loc[5.0, 'win_rate']:.3f}" in FLAT
    assert (f"{EF.loc[3.0, 'median_diff']:+.3f} (seeded bootstrap 95% CI {EF.loc[3.0, 'ci_lo']:.3f} to "
            f"{EF.loc[3.0, 'ci_hi']:.3f})") in FLAT
    assert f"{EF.loc[5.0, 'median_diff']:+.3f} ({EF.loc[5.0, 'ci_lo']:.3f} to {EF.loc[5.0, 'ci_hi']:.3f})" in FLAT
    assert (f"median {EF.loc[3.0, 'trades_auto']:g} vs {EF.loc[3.0, 'trades_z2']:g}) and pays more cost "
            f"({EF.loc[3.0, 'cost_auto']:.3f} vs {EF.loc[3.0, 'cost_z2']:.3f}") in FLAT
    assert (f"{int(PD.loc[3.0, 'wins'])} / {int(PD.loc[3.0, 'losses'])} and "
            f"{int(PD.loc[5.0, 'wins'])} / {int(PD.loc[5.0, 'losses'])}") in FLAT
