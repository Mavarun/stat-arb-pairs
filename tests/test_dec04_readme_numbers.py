"""Numbers in the README's Dec 4 slice match the committed results."""

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
HEAD = "## Dec 4 slice:"
SEC = README[README.index(HEAD): README.index("## Dec 2 slice:")]
spec = importlib.util.spec_from_file_location("e1204r", ROOT / "scripts" / "run_dec04_experiments.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
DF = pd.read_csv(ROOT / "results" / "dec04_static_z_enter.csv")
BC = pd.read_csv(ROOT / "results" / "dec04_block_choices.csv")
D = E.decide(DF)


def _row(a, b, r, x, y):
    return f"| {int(a)} | {int(b)} | {r[x]:.3f} | {r[y]:.3f} | {int(r.wins)} / {int(r.losses)} | {r.holm_p:.3f} |"


def test_order_newest_first():
    assert README.index("## Install") > README.index("## Dec 2 slice:") > README.index(HEAD)
    assert README.index("## Nov 8 slice:") < README.index(HEAD)


def test_verdict_line():
    assert not D["H1"] and not D["H2"] and "H1 and H2 both fail, so it ships OFF; the default stays auto." in SEC


def test_tables():
    for _, r in D["primary"].iterrows():
        assert _row(r.half_life, r.delay, r, "auto", "z2.5") in SEC
    for _, r in D["cost"].iterrows():
        assert _row(r.half_life, r.cost_bps, r, "auto", "z2.5") in SEC
    for _, r in E.replication(DF).iterrows():
        assert _row(r.half_life, r.delay, r, "z2.0", "auto") in SEC
    for _, r in E.choice_skill(BC).iterrows():
        line = (f"| {int(r.half_life)} | {r.match:.3f} | {r.match_p:.3f} | {r.spearman:.3f} | {r.auto_bps:.1f} | "
                f"{r['z2.5_bps']:.1f} | {r.oracle_bps:.1f} |")
        assert line in SEC, line


def test_prose_numbers():
    p = D["primary"]
    assert f"ahead on median in {D['n_ahead']} of 6 primary rows" in SEC
    assert f"no Holm p is below {p.holm_p.min():.2f}" in SEC
    m = DF[DF.family == "cost"].groupby(["half_life", "cost_bps", "arm"]).mean_z_enter.median()
    assert f"median mean level {m.loc[(5.0, 5.0, 'auto')]:.2f} at 5 bps and {m.loc[(5.0, 20.0, 'auto')]:.2f} at 20 bps" in SEC
    c = D["cost"].set_index(["half_life", "cost_bps"])
    lo = c.xs(20.0, level="cost_bps").losses
    assert f"z2.5 loses {lo.min()}-{lo.max()} of 20 seeds" in SEC
    assert f"loses {c.loc[(5.0, 5.0), 'losses']} of 20 at half-life 5" in SEC
    assert (c.xs(20.0, level="cost_bps")[["auto", "z2.5"]] < 0).all().all()  # "every 20 bps row still loses"
    s = E.choice_skill(BC)
    assert f"rank correlation {s.spearman.min():.2f}-{s.spearman.max():.2f}" in SEC
    assert "every other block" in SEC
