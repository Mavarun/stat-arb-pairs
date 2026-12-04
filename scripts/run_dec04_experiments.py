"""Dec 4: does one static entry level of 2.5 beat the shipped per-block ``z_enter="auto"``?

Synthetic, seeded, offline. Run: ``python scripts/run_dec04_experiments.py`` (~60 s incl. the post-hoc readings).

Why: Dec 2 shipped ``z_enter="auto"`` ON for the OLS book (it passed its pre-set bar against fixed
2.0). A post-hoc reading on the same evaluation seeds (2100-2119) then found one static 2.5 for the
whole run beat auto in every half-life row (0.967 / 0.452 / 0.085 vs 0.818 / 0.344 / 0.039). That
level was read off the evaluation seeds, so it could not ship from that slice. This script is its own
pre-registered test on seeds no earlier script has used.

Book: default ``formation_trading_backtest`` (OLS hedge, carry on, 252-bar formation, 63-bar blocks)
on ``make_beta_trend_pair`` with no drift (a stable pair), N 1260 - the Dec 2 book.
Arms: ``auto`` (the shipped default, grid {1.5, 2.0, 2.5, 3.0}), ``z2.5`` (the challenger) and
``z2.0`` (the pre-Dec 2 book; a reference that decides nothing).
Primary rows: half-lives {5, 10, 20} x exec_delay {0, 1} at 10 bps per leg (the frozen cost).
Cost rows: half-lives {5, 10, 20} at 5 and 20 bps per leg, delay 0 (auto is a cost hedge on Dec 2,
so a static band must not be bought with a cost-level failure).

Dev check (seeds 4-6 only, never used for a decision; pinned by ``tests/test_dec04_protocol.py``):
z2.5 beat auto on 13 of 18 primary pair-runs and lost 5 (3 / 0 in both half-life 5 rows and in
half-life 10 one close late), but lost all 9 runs at 20 bps per leg (half-life 5: 0.220 -> -0.040 on
seed 5) while winning 6 of 9 at 5 bps. Auto moves to wider bands when costs rise; a static 2.5 cannot.

Fixed before the first run on any seed below: 20 new seeds 2200-2219; the rows and arms above;
Holm over the 6 primary paired sign tests (z2.5 vs auto) and, separately, over the 6 cost-row tests.

Decision rules (the same bar auto itself had to clear on Dec 2):

* H1 (it pays): z2.5's median net Sharpe is above auto in >= 4 of 6 primary rows, AND z2.5 is better
  with a Holm-adjusted sign test p < 0.05 in >= 2 primary rows.
* H2 (it does no harm): in none of the 12 rows (primary or cost) is z2.5 worse with Holm p < 0.05
  (within its family) and a median more than 0.10 below auto.

Ships ON (``z_enter=None`` resolves to 2.5 for the OLS hedge; ``"auto"`` stays available) only if H1
and H2 both pass; otherwise it ships OFF and the default stays ``"auto"``.

Expectation (dev seeds only): H1 passes, H2 fails on the 20 bps rows, so it ships OFF.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from statarb.formation import AUTO_Z_ENTER_GRID, formation_trading_backtest  # noqa: E402
from statarb.synth import make_beta_trend_pair  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_nov20b_experiments as B  # noqa: E402

SEEDS = range(2200, 2220)
DEV_SEEDS = (4, 5, 6)
N = 1260
HALF_LIVES = (5.0, 10.0, 20.0)
DELAYS = (0, 1)
BASE_BPS = 10.0
COST_BPS = (5.0, 20.0)
GRID = (1.5, 2.0, 2.5, 3.0)
ARMS = {"auto": "auto", "z2.5": 2.5, "z2.0": 2.0}
H1_ROWS, H1_SIG, H2_DROP = 4, 2, 0.10
RESULTS = B.RESULTS
assert GRID == AUTO_Z_ENTER_GRID


def _cells(half_lives, delays, cost_bps):
    for hl in half_lives:
        for d in delays:
            yield "primary", hl, d, BASE_BPS
        for c in cost_bps:
            yield "cost", hl, 0, c


def run(seeds=SEEDS, half_lives=HALF_LIVES, delays=DELAYS, cost_bps=COST_BPS) -> pd.DataFrame:
    rows = []
    for fam, hl, d, c in _cells(half_lives, delays, cost_bps):
        for s in seeds:
            p = make_beta_trend_pair(N, trend_from=252, drift_per_year=0.0, half_life=hl, seed=s)
            for arm, ze in ARMS.items():
                r = formation_trading_backtest(p.y, p.x, exec_delay=d, z_enter=ze, z_enter_grid=GRID,
                                               spread_bps=c / 2, slippage_bps=c / 2)
                rows.append({"family": fam, "half_life": hl, "delay": d, "cost_bps": c, "seed": s, "arm": arm,
                             "sharpe": r.sharpe, "cost": r.cost_paid, "trades": r.trades,
                             "gross": r.gross_return_sum, "mean_z_enter": float(r.windows.z_enter_used.mean())})
    return pd.DataFrame(rows)


def table(df: pd.DataFrame, family: str, a: str = "auto", b: str = "z2.5") -> pd.DataFrame:
    """Paired medians, wins/losses of ``b`` over ``a`` and Holm p within one family of rows."""
    f = df[df.family == family]
    key = "delay" if family == "primary" else "cost_bps"
    t = B.paired(f.rename(columns={key: "jump"}), a, b).rename(columns={"jump": key})
    return t


def decide(df: pd.DataFrame) -> dict:
    p, c = table(df, "primary"), table(df, "cost")
    ahead = p["z2.5"] > p["auto"]
    sig_better = (p.wins > p.losses) & (p.holm_p < 0.05)
    harm = [((t.losses > t.wins) & (t.holm_p < 0.05) & (t["auto"] - t["z2.5"] > H2_DROP)) for t in (p, c)]
    n_harm = int(sum(h.sum() for h in harm))
    h1 = bool(int(ahead.sum()) >= H1_ROWS and int(sig_better.sum()) >= H1_SIG)
    h2 = n_harm == 0
    return {"H1": h1, "H2": h2, "ship_on": h1 and h2, "n_ahead": int(ahead.sum()),
            "n_sig_better": int(sig_better.sum()), "n_harm": n_harm, "primary": p, "cost": c}


def replication(df: pd.DataFrame) -> pd.DataFrame:
    """Post-hoc (decides nothing): does the Dec 2 ship (auto over fixed 2.0) hold on these fresh seeds?

    Same paired sign test and Holm over the 6 primary rows as Dec 2, read off the reference arm.
    """
    return table(df, "primary", a="z2.0", b="auto")


STATIC_LEVELS = GRID


def block_choices(seeds=SEEDS, half_lives=HALF_LIVES) -> pd.DataFrame:
    """Post-hoc (decides nothing): per trading block, the level auto chose on formation bars and the
    block's net return under every static level (delay 0, 10 bps), so the choice can be scored against
    the level that turned out best on that block's own trading bars (hindsight, never tradable).
    Static books carry positions across blocks, so a block's return depends a little on its history.
    """
    rows = []
    for hl in half_lives:
        for s in seeds:
            p = make_beta_trend_pair(N, trend_from=252, drift_per_year=0.0, half_life=hl, seed=s)
            a = formation_trading_backtest(p.y, p.x, z_enter="auto", z_enter_grid=GRID).windows
            st = {lvl: formation_trading_backtest(p.y, p.x, z_enter=lvl).windows.net_return.to_numpy()
                  for lvl in STATIC_LEVELS}
            for b in range(len(a)):
                row = {"half_life": hl, "seed": s, "block": b, "chosen": float(a.z_enter_used.iloc[b]),
                       "auto_ret": float(a.net_return.iloc[b])}
                row.update({f"ret_z{lvl}": float(st[lvl][b]) for lvl in STATIC_LEVELS})
                rows.append(row)
    out = pd.DataFrame(rows)
    rets = out[[f"ret_z{lvl}" for lvl in STATIC_LEVELS]].to_numpy()
    out["best"] = [STATIC_LEVELS[i] for i in rets.argmax(axis=1)]
    return out


def choice_skill(bc: pd.DataFrame) -> pd.DataFrame:
    """Per half-life: how often the formation choice equals the hindsight-best level (chance 0.25),
    a one-sided binomial p of that match rate against chance, the Spearman rank correlation of chosen
    vs best, and the mean block net return in bps of auto, the hindsight oracle and static 2.5."""
    out = []
    for hl, g in bc.groupby("half_life"):
        rets = g[[f"ret_z{lvl}" for lvl in STATIC_LEVELS]].to_numpy()
        hits = int((g.chosen == g.best).sum())
        out.append({"half_life": hl, "blocks": len(g), "match": hits / len(g),
                    "match_p": float(binomtest(hits, len(g), 1 / len(STATIC_LEVELS), alternative="greater").pvalue),
                    "spearman": float(spearmanr(g.chosen, g.best).statistic),
                    "auto_bps": 1e4 * float(g.auto_ret.mean()), "oracle_bps": 1e4 * float(rets.max(axis=1).mean()),
                    "z2.5_bps": 1e4 * float(g["ret_z2.5"].mean())})
    return pd.DataFrame(out)


def main() -> None:
    df = run()
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "dec04_static_z_enter.csv", index=False)
    d = decide(df)
    print(d["primary"].round(3).to_string(index=False))
    print(d["cost"].round(3).to_string(index=False))
    print({k: v for k, v in d.items() if k not in ("primary", "cost")})
    print(replication(df).round(3).to_string(index=False))
    bc = block_choices()
    bc.to_csv(RESULTS / "dec04_block_choices.csv", index=False)
    print(choice_skill(bc).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
