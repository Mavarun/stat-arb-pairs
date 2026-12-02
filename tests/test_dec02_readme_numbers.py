"""Numbers in the README's Dec 2 slice match the committed results."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
HEAD = "## Dec 2 slice:"
SEC = README[README.index(HEAD): README.index("## Nov 24 slice (second):")]
spec = importlib.util.spec_from_file_location("e1202r", ROOT / "scripts" / "run_dec02_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec02_auto_z_enter.csv")
PH = pd.read_csv(ROOT / "results" / "dec02_posthoc.csv")


def test_order_newest_first():
    assert README.index("## Install") > README.index(HEAD) < README.index("## Nov 24 slice (second):")
    assert README.index("## Nov 8 slice:") < README.index(HEAD)


def test_verdict_line():
    d = E.decide(DF)
    assert d["H1"] and d["H2"] and "H1 and H2 both pass, so it ships ON" in SEC


def test_main_table_rows():
    for _, r in E.decide(DF)["table"].iterrows():
        line = (f"| {int(r.half_life)} | {int(r.delay)} | {r.fixed:.3f} | {r.auto:.3f} | "
                f"{int(r.wins)} / {int(r.losses)} | {r.holm_p:.3f} |")
        assert line in SEC, line


def test_regression_and_cost_claims():
    t = E.decide(DF)["table"].set_index(["half_life", "delay"])
    assert f"drops by {t.loc[(5.0, 0), 'fixed'] - t.loc[(5.0, 0), 'auto']:.3f}" in SEC
    m = DF.groupby(["half_life", "delay", "arm"])[["cost", "gross"]].median()
    a, f = m.loc[(20.0, 0, "auto")], m.loc[(20.0, 0, "fixed")]
    assert f"median cost falls {f.cost:.3f} -> {a.cost:.3f}" in SEC
    assert f"median gross falls only {f.gross:.3f} -> {a.gross:.3f}" in SEC


def test_posthoc_numbers():
    t = E.static_table(PH, DF)
    for hl, r in t.iterrows():
        line = (f"| {int(hl)} | {r['z1.5']:.3f} | {r['z2.0']:.3f} | {r['z2.5']:.3f} | {r['z3.0']:.3f} | "
                f"{r['auto']:.3f} |")
        assert line in SEC, line
    c = E.cost_table(PH).set_index(["half_life", "cost_bps"])
    r = c.loc[(10.0, 5.0)]
    assert f"half-life 10: {r.fixed:.3f} -> {r.auto:.3f},\n  {int(r.wins)} / {int(r.losses)})" in SEC
    r = c.loc[(5.0, 20.0)]
    assert f"(half-life 5: {r.fixed:.3f} -> {r.auto:.3f})" in SEC
