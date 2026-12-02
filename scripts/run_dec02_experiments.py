"""Dec 2: does a cost-aware entry level, picked per block on formation bars, pay after costs?

Synthetic, seeded, offline. Run: ``python scripts/run_dec02_experiments.py`` (~40 s incl. the post-hoc readings).

Why: the Nov 24 second slice found the half-life 20 row loses money even at the close because its
median gross P&L (0.041) is below its median cost (0.046), and one close late halves the half-life 5
Sharpe. Both are cost-per-trade problems, and the entry level ``Z_ENTER = 2.0`` was frozen on Oct 5
as a textbook guess, never chosen. ``z_enter="auto"`` picks each block's level from
{1.5, 2.0, 2.5, 3.0} by replaying the formation residual net of the same costs (and the same delay),
so it can widen the band when the spread is too slow or too small to pay for a round trip.

Book: default ``formation_trading_backtest`` (OLS hedge, carry on, 252-bar formation, 63-bar
blocks, 10 bps per leg) on ``make_beta_trend_pair`` with no drift (a stable pair), N 1260.
Arms: ``fixed`` (z_enter 2.0, the default) and ``auto``, each at exec_delay 0 and 1.

Dev check (seeds 1-3 only, never used for a decision): auto beat fixed on 8 of 18 pair-runs and lost
10. It lost all three at half-life 5 same close (1.62 -> 1.47, 1.09 -> 1.04, 0.394 -> 0.392) and won
all three at half-life 10 one close late (0.70 -> 0.72, 0.70 -> 0.91, -0.20 -> -0.06). The chosen level
moves a lot from block to block (often 1.5 one block and 3.0 a few blocks later).

Fixed before the first run on any seed below: half-lives {5, 10, 20}; delays {0, 1}; 20 new seeds
2100-2119; grid {1.5, 2.0, 2.5, 3.0}; Holm over the 6 paired sign tests (auto vs fixed).

Decision rules:

* H1 (it pays): auto's median net Sharpe is above fixed in >= 4 of 6 rows, AND auto is better with a
  Holm-adjusted sign test p < 0.05 in >= 2 rows.
* H2 (it does no harm): no row where auto is worse with Holm p < 0.05 and its median is more than
  0.10 below fixed.

Ships ON (the default becomes ``"auto"``, with earlier scripts pinned to 2.0) only if H1 and H2 both
pass; otherwise it ships OFF (``z_enter`` stays 2.0). Expectation (dev seeds only): H1 fails (the
choice is too noisy on 252 bars), H2 holds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from statarb.formation import AUTO_Z_ENTER_GRID, formation_trading_backtest  # noqa: E402
from statarb.synth import make_beta_trend_pair  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_nov20b_experiments as B  # noqa: E402

SEEDS = range(2100, 2120)
DEV_SEEDS = (1, 2, 3)
N = 1260
HALF_LIVES = (5.0, 10.0, 20.0)
DELAYS = (0, 1)
GRID = (1.5, 2.0, 2.5, 3.0)
ARMS = {"fixed": 2.0, "auto": "auto"}
H1_ROWS, H1_SIG, H2_DROP = 4, 2, 0.10
RESULTS = B.RESULTS
assert GRID == AUTO_Z_ENTER_GRID


def run(seeds=SEEDS, half_lives=HALF_LIVES, delays=DELAYS) -> pd.DataFrame:
    rows = []
    for hl in half_lives:
        for d in delays:
            for s in seeds:
                p = make_beta_trend_pair(N, trend_from=252, drift_per_year=0.0, half_life=hl, seed=s)
                for arm, ze in ARMS.items():
                    r = formation_trading_backtest(p.y, p.x, exec_delay=d, z_enter=ze, z_enter_grid=GRID)
                    rows.append({"half_life": hl, "delay": d, "seed": s, "arm": arm, "sharpe": r.sharpe,
                                 "cost": r.cost_paid, "trades": r.trades, "gross": r.gross_return_sum,
                                 "mean_z_enter": float(r.windows.z_enter_used.mean())})
    return pd.DataFrame(rows)


def decide(df: pd.DataFrame) -> dict:
    t = B.paired(df.rename(columns={"delay": "jump"}), "fixed", "auto").rename(columns={"jump": "delay"})
    t["delay"] = t["delay"].astype(int)
    ahead = t.auto > t.fixed
    sig_better = (t.wins > t.losses) & (t.holm_p < 0.05)
    harm = (t.losses > t.wins) & (t.holm_p < 0.05) & (t.fixed - t.auto > H2_DROP)
    h1 = bool(int(ahead.sum()) >= H1_ROWS and int(sig_better.sum()) >= H1_SIG)
    h2 = bool(not harm.any())
    return {"H1": h1, "H2": h2, "ship_on": h1 and h2, "n_ahead": int(ahead.sum()),
            "n_sig_better": int(sig_better.sum()), "n_harm": int(harm.sum()), "table": t}


STATIC = (1.5, 2.5, 3.0)
COST_BPS = (5.0, 20.0)  # per leg, spread + slippage split evenly; 10 is the frozen run


def posthoc(seeds=SEEDS, half_lives=HALF_LIVES) -> pd.DataFrame:
    """Post-hoc readings on the evaluation seeds (decide nothing; written after the verdicts).

    ``static``: one fixed level for the whole run (1.5 / 2.5 / 3.0, delay 0, 10 bps) next to the
    frozen fixed-2.0 and auto arms, to ask whether auto's gain is adaptivity or just a wider band.
    ``cost``: fixed 2.0 vs auto at 5 and 20 bps per leg (delay 0), to ask whether it is a cost effect.
    """
    rows = []
    for hl in half_lives:
        for s in seeds:
            p = make_beta_trend_pair(N, trend_from=252, drift_per_year=0.0, half_life=hl, seed=s)
            for lvl in STATIC:
                r = formation_trading_backtest(p.y, p.x, z_enter=lvl)
                rows.append({"reading": "static", "half_life": hl, "cost_bps": 10.0, "seed": s,
                             "arm": f"z{lvl}", "sharpe": r.sharpe, "cost": r.cost_paid, "trades": r.trades})
            for c in COST_BPS:
                for arm, ze in ARMS.items():
                    r = formation_trading_backtest(p.y, p.x, z_enter=ze, z_enter_grid=GRID,
                                                   spread_bps=c / 2, slippage_bps=c / 2)
                    rows.append({"reading": "cost", "half_life": hl, "cost_bps": c, "seed": s, "arm": arm,
                                 "sharpe": r.sharpe, "cost": r.cost_paid, "trades": r.trades})
    return pd.DataFrame(rows)


def static_table(ph: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Median Sharpe per half-life for every static level, fixed 2.0 and auto (delay 0, 10 bps)."""
    base = df[df.delay == 0].assign(arm=lambda d: d.arm.map({"fixed": "z2.0", "auto": "auto"}))
    both = pd.concat([ph[ph.reading == "static"], base])
    return both.pivot_table(index="half_life", columns="arm", values="sharpe", aggfunc="median")


def cost_table(ph: pd.DataFrame) -> pd.DataFrame:
    """Per (half-life, cost): medians of fixed and auto, auto's wins / losses (raw sign test)."""
    c = ph[ph.reading == "cost"].rename(columns={"cost_bps": "jump"}).drop(columns="cost")
    return B.paired(c, "fixed", "auto").rename(columns={"jump": "cost_bps"})


def main() -> None:
    df = run()
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "dec02_auto_z_enter.csv", index=False)
    d = decide(df)
    print(d["table"].round(3).to_string(index=False))
    print({k: v for k, v in d.items() if k != "table"})
    ph = posthoc()
    ph.to_csv(RESULTS / "dec02_posthoc.csv", index=False)
    print(static_table(ph, df).round(3).to_string())
    print(cost_table(ph).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
