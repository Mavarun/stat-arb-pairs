"""Dec 8: is the per-block entry level (``z_enter="auto"``) worth it in the universe book when the cost is unknown?

Synthetic, seeded, offline. Run: ``python scripts/run_dec08_experiments.py`` (~3 min on 6 processes).

Why: Dec 6 tested ``z_enter="auto"`` in ``universe_formation_backtest`` at one frozen cost (10 bps per leg)
and it failed H1 there, so the universe book kept fixed 2.0. Its first weakness: that single cost is where
fixed 2.0 already sits at the formation choice, so the test cannot reward what auto is for, hedging a cost
the analyst does not know. Dec 6's post-hoc cost sweep (same seeds, decides nothing) showed auto ahead at
every cost except 10 bps. Choosing a new decision cost after that reading would be fitting it, so this
slice changes the question instead: the cost is drawn per seed from a range, as if unknown, on fresh seeds.
The range 5-20 bps per leg is the span Dec 6 already reported (its cost rows), stated before this run;
it was not tuned on the new seeds.

Book: Dec 6's exactly (BH screen, OLS hedge, equal weight over all discoveries, 252-bar formation,
63-bar blocks, flat at block end, no execution delay) on ``make_planted_universe(8 noise, 2 planted, N 1260)``.
Each block trades on bars after its formation window, so every Sharpe is walk-forward and net of costs.
Cost per seed: log-uniform on [5, 20] bps per leg, drawn by ``draw_cost(seed)`` (its own RNG keyed on
(20261208, seed)); both arms of a seed pay the same cost, so the comparison is paired.
Arms: ``auto`` (grid {1.5, 2.0, 2.5, 3.0}) vs ``z2.0`` (the universe default).
Rows: half-lives {3, 5, 8}. 40 fresh seeds 2400-2439 (Dec 6 used 20; more seeds because the
cost draw adds spread). Holm over the 3 paired sign tests.

Decision rules (Dec 6's bar, all 3 rows are primary now):

* H1 (it pays): auto's median net Sharpe is above z2.0 in >= 2 of 3 rows, AND auto is better with a
  Holm-adjusted sign test p < 0.05 in >= 1 row.
* H2 (it does no harm): in no row is auto worse with Holm p < 0.05 and a median more than 0.10 below z2.0.

Ships ON (``universe_formation_backtest`` defaults to ``z_enter="auto"``) only if H1 and H2 both pass;
otherwise it stays opt-in (OFF).

Expectation (dev seeds 7-9 only, decides nothing; ``DEV_OBSERVATIONS``): see ``EXPECTATION``.
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from statarb.formation import AUTO_Z_ENTER_GRID  # noqa: E402
from statarb.rescreen import universe_formation_backtest  # noqa: E402
from statarb.synth import make_planted_universe  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_nov20b_experiments as B  # noqa: E402

SEEDS = range(2400, 2440)
DEV_SEEDS = (7, 8, 9)
N = 1260
N_NOISE, N_PLANTED = 8, 2
HALF_LIVES = (3.0, 5.0, 8.0)
COST_RANGE = (5.0, 20.0)
COST_KEY = 20261208
GRID = (1.5, 2.0, 2.5, 3.0)
ARMS = {"auto": "auto", "z2.0": 2.0}
H1_ROWS, H1_SIG, H2_DROP = 2, 1, 0.10
RESULTS = B.RESULTS
# auto vs z2.0 paired wins / losses / ties on dev seeds 7-9 (costs 11.47 / 16.46 / 6.40 bps; decides nothing)
DEV_OBSERVATIONS: dict = {3.0: (3, 0, 0), 5.0: (2, 1, 0), 8.0: (1, 0, 2)}
EXPECTATION = ("H1 passes at half-life 3 and probably 5 (dev 3 / 0 and 2 / 1; Dec 6's cost rows had auto ahead "
               "away from 10 bps) but the Holm sign test may still miss at 40 seeds; half-life 8 is mostly flat "
               "under both arms (2 of 3 dev ties). H2 passes. Most likely ships ON, with a real chance H1 fails")
assert GRID == AUTO_Z_ENTER_GRID


def draw_cost(seed: int) -> float:
    """Per-seed cost in bps per leg, log-uniform on COST_RANGE; independent of the price RNG."""
    lo, hi = np.log(COST_RANGE[0]), np.log(COST_RANGE[1])
    return float(np.exp(np.random.default_rng([COST_KEY, int(seed)]).uniform(lo, hi)))


def _one(args) -> list[dict]:
    hl, s = args
    c = draw_cost(s)
    frame, _ = make_planted_universe(N_NOISE, N_PLANTED, N, half_life=hl, seed=s)
    out = []
    for arm, ze in ARMS.items():
        r = universe_formation_backtest(frame, rule="bh", z_enter=ze, z_enter_grid=GRID,
                                        spread_bps=c / 2, slippage_bps=c / 2)
        w = r.windows
        out.append({"half_life": hl, "cost_bps": c, "seed": s, "arm": arm, "sharpe": r.sharpe,
                    "total_return": r.total_return, "cost": r.cost_paid, "trades": r.trades,
                    "mean_selected": r.mean_selected,
                    "mean_z_enter": float(w.loc[w.selected > 0, "z_enter_mean"].mean())})
    return out


def run(seeds=SEEDS, half_lives=HALF_LIVES, processes: int = 6) -> pd.DataFrame:
    jobs = [(hl, s) for hl in half_lives for s in seeds]
    if processes > 1:
        with Pool(processes) as pool:
            parts = pool.map(_one, jobs)
    else:
        parts = [_one(j) for j in jobs]
    return pd.DataFrame([r for p in parts for r in p])


def table(df: pd.DataFrame, a: str = "z2.0", b: str = "auto") -> pd.DataFrame:
    """Per half-life: paired medians, wins/losses of ``b`` over ``a``, sign test, Holm over the rows."""
    t = B.paired(df.assign(jump=0.0), a, b).drop(columns="jump")
    diffs = df.pivot_table(index=["half_life", "seed"], columns="arm", values="sharpe")
    t["median_diff"] = [float((diffs.loc[hl][b] - diffs.loc[hl][a]).median()) for hl in t.half_life]
    return t


def decide(df: pd.DataFrame) -> dict:
    t = table(df)
    ahead = t["auto"] > t["z2.0"]
    sig_better = (t.wins > t.losses) & (t.holm_p < 0.05)
    harm = (t.losses > t.wins) & (t.holm_p < 0.05) & (t["z2.0"] - t["auto"] > H2_DROP)
    h1 = bool(int(ahead.sum()) >= H1_ROWS and int(sig_better.sum()) >= H1_SIG)
    h2 = bool(int(harm.sum()) == 0)
    return {"H1": h1, "H2": h2, "ship_on": h1 and h2, "n_ahead": int(ahead.sum()),
            "n_sig_better": int(sig_better.sum()), "n_harm": int(harm.sum()), "table": t}


def main() -> None:
    df = run()
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "dec08_unknown_cost.csv", index=False)
    d = decide(df)
    print(d["table"].round(3).to_string(index=False))
    print({k: v for k, v in d.items() if k != "table"})


if __name__ == "__main__" and "--dev" in sys.argv:
    dev = run(seeds=DEV_SEEDS)
    piv = dev.pivot_table(index=["half_life", "seed"], columns="arm", values="sharpe")
    for hl in HALF_LIVES:
        d = piv.loc[hl]["auto"] - piv.loc[hl]["z2.0"]
        print(hl, (int((d > 1e-12).sum()), int((d < -1e-12).sum()), int((d.abs() <= 1e-12).sum())), d.round(3).tolist())
    print([round(draw_cost(s), 2) for s in DEV_SEEDS])
elif __name__ == "__main__":
    main()
