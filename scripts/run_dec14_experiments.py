"""Dec 14: does the per-block entry level (``z_enter="auto"``) pay in the universe book when the cost is not one known level?

Synthetic, seeded, offline. Run: ``python scripts/run_dec14_experiments.py`` (~2 min on 6 processes); post-hoc readings:
``python scripts/run_dec14_experiments.py --posthoc``.

Why: Dec 6 tested auto against fixed 2.0 in ``universe_formation_backtest`` at a single frozen cost (10 bps per
leg) and it failed H1, but its post-hoc sweep showed 10 bps is the one cost where fixed 2.0 already sits at the
formation choice (auto's median band 1.95), while auto was ahead at every other cost from 5 to 20 bps. Dec 6's
weakness: "A protocol that draws the cost per seed from a range would test what auto is for." This is that test.

Book: as Dec 6 (BH screen, OLS hedge, equal weight over all discoveries, 252-bar formation, 63-bar blocks, flat at
block end, no execution delay) on ``make_planted_universe(8 noise assets, 2 planted pairs, N 1260)``.
Cost: each seed draws its own per-leg cost, log-uniform on [5, 20] bps, from ``COST_SEED`` = 1414 (one draw per
seed, shared by every half-life and arm; spread and slippage split it equally). Auto picks its level knowing the
drawn cost (``choice_bps`` = None), as a desk that measures its own cost would.
Arms: ``auto`` (grid {1.5, 2.0, 2.5, 3.0}, the challenger) vs ``z2.0`` (the shipped universe default).
Report-only arm (decides nothing): ``auto@10`` picks its level as if the cost were 10 bps (``choice_bps=10``) but
pays the drawn cost: the cost-misestimation case.
Rows: half-lives {3, 5, 8} (Dec 6's; slower pairs are rarely discovered on 252 formation bars).

Dev check (seeds 7-9 only, never used for a decision; pinned by ``tests/test_dec14_protocol.py``): see
``DEV_OBSERVATIONS`` and the written ``EXPECTATION`` below (``--dev`` re-runs it).

Fixed before the first run on any seed below: 20 new seeds 2400-2419; the cost draw; the rows and arms above;
Holm over the 3 paired sign tests (auto vs z2.0).

Decision rules (Dec 6's bar on the same 3 rows):

* H1 (it pays): auto's median net Sharpe is above z2.0 in >= 2 of 3 rows, AND auto is better with a Holm-adjusted
  sign test p < 0.05 in >= 1 row.
* H2 (it does no harm): in none of the 3 rows is auto worse with Holm p < 0.05 and a median more than 0.10 below.

Ships ON (``universe_formation_backtest`` defaults to ``z_enter="auto"``) only if H1 and H2 both pass; otherwise it
ships OFF and the universe default stays fixed 2.0.
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from statarb.formation import AUTO_Z_ENTER_GRID  # noqa: E402
from functools import partial  # noqa: E402

from statarb.params import Z_ENTER  # noqa: E402
from statarb.rescreen import universe_formation_backtest as _ufb  # noqa: E402

# Pinned to the fixed entry level this slice ran with (the universe default is 'auto' since Dec 15).
universe_formation_backtest = partial(_ufb, z_enter=Z_ENTER)
from statarb.synth import make_planted_universe  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_nov20b_experiments as B  # noqa: E402

SEEDS = range(2400, 2420)
DEV_SEEDS = (7, 8, 9)
N = 1260
N_NOISE, N_PLANTED = 8, 2
HALF_LIVES = (3.0, 5.0, 8.0)
COST_SEED = 1414
COST_RANGE = (5.0, 20.0)  # per-leg bps, log-uniform
ASSUMED_BPS = 10.0  # the report-only auto@10 arm
GRID = (1.5, 2.0, 2.5, 3.0)
ARMS = {"auto": ("auto", None), "z2.0": (2.0, None), "auto@10": ("auto", ASSUMED_BPS)}
DECISION_ARMS = ("z2.0", "auto")
H1_ROWS, H1_SIG, H2_DROP = 2, 1, 0.10
RESULTS = B.RESULTS
# auto vs z2.0 paired wins / losses / ties on dev seeds 7-9 (decides nothing)
# (dev draws are all cheap: 6.54, 7.54, 5.56 bps)
DEV_OBSERVATIONS: dict = {3.0: (3, 0, 0), 5.0: (2, 1, 0), 8.0: (1, 0, 2)}
EXPECTATION = ("auto ahead on median in >= 2 rows (dev 6 wins / 1 loss, but every dev draw is cheap), yet H1 most "
               "likely fails on significance: a Holm p < 0.05 needs about 16 of 20 at half-life 3, and Dec 6's sweep "
               "averaged over the cost range implies about 14-15 (draws near 10 bps add choice noise); H2 passes; "
               "ships OFF")
assert GRID == AUTO_Z_ENTER_GRID


def draw_cost(seed: int) -> float:
    """The seed's per-leg cost in bps: log-uniform on COST_RANGE, from its own stream of COST_SEED."""
    rng = np.random.default_rng([COST_SEED, int(seed)])
    lo, hi = np.log(COST_RANGE[0]), np.log(COST_RANGE[1])
    return float(np.exp(rng.uniform(lo, hi)))


def _one(args) -> list[dict]:
    hl, s = args
    c = draw_cost(s)
    frame, _ = make_planted_universe(N_NOISE, N_PLANTED, N, half_life=hl, seed=s)
    out = []
    for arm, (ze, choice) in ARMS.items():
        r = universe_formation_backtest(frame, rule="bh", z_enter=ze, z_enter_grid=GRID, choice_bps=choice,
                                        spread_bps=c / 2, slippage_bps=c / 2)
        w = r.windows
        out.append({"half_life": hl, "seed": s, "cost_bps": c, "arm": arm, "sharpe": r.sharpe,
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
    """Paired medians, wins/losses of ``b`` over ``a`` and Holm p over the half-life rows."""
    f = df[df.arm.isin((a, b))].assign(jump=0.0)
    return B.paired(f, a, b).drop(columns="jump")


def decide(df: pd.DataFrame) -> dict:
    p = table(df)
    ahead = p["auto"] > p["z2.0"]
    sig_better = (p.wins > p.losses) & (p.holm_p < 0.05)
    harm = (p.losses > p.wins) & (p.holm_p < 0.05) & (p["z2.0"] - p["auto"] > H2_DROP)
    h1 = bool(int(ahead.sum()) >= H1_ROWS and int(sig_better.sum()) >= H1_SIG)
    h2 = int(harm.sum()) == 0
    return {"H1": h1, "H2": h2, "ship_on": h1 and h2, "n_ahead": int(ahead.sum()),
            "n_sig_better": int(sig_better.sum()), "n_harm": int(harm.sum()), "primary": p}


def dev_observations(df: pd.DataFrame) -> dict:
    out = {}
    for hl, g in df[df.arm.isin(DECISION_ARMS)].groupby("half_life"):
        piv = g.pivot(index="seed", columns="arm", values="sharpe")
        d = piv["auto"] - piv["z2.0"]
        out[float(hl)] = (int((d > 1e-12).sum()), int((d < -1e-12).sum()), int((d.abs() <= 1e-12).sum()))
    return out


def main() -> None:
    df = run()
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "dec14_random_cost.csv", index=False)
    d = decide(df)
    print(d["primary"].round(3).to_string(index=False))
    print({k: v for k, v in d.items() if k != "primary"})


if __name__ == "__main__" and "--dev" in sys.argv:
    dv = run(seeds=DEV_SEEDS, processes=3)
    print({s: round(draw_cost(s), 2) for s in DEV_SEEDS}, dev_observations(dv))
elif __name__ == "__main__" and "--posthoc" not in sys.argv:
    main()


# ---------------------------------------------------------------------------
# post-hoc readings (decide nothing; written after the verdicts)

BUCKETS = ((5.0, 8.0, "5-8"), (8.0, 12.5, "8-12.5"), (12.5, 20.0, "12.5-20"))
POWER_N = (20, 30, 40, 60, 80)


def bucket_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per half-life and drawn-cost bucket: auto - z2.0 wins / losses / median diff and auto's median level."""
    out = []
    for hl in sorted(df.half_life.unique()):
        g = df[df.half_life == hl]
        piv = g.pivot(index="seed", columns="arm", values="sharpe")
        cost = g.groupby("seed").cost_bps.first()
        lv = g[g.arm == "auto"].set_index("seed").mean_z_enter
        for lo, hi, name in BUCKETS:
            idx = cost[(cost >= lo) & (cost < hi)].index
            d = piv.loc[idx, "auto"] - piv.loc[idx, "z2.0"]
            out.append({"half_life": hl, "bucket": name, "n": len(idx), "wins": int((d > 1e-12).sum()),
                        "losses": int((d < -1e-12).sum()), "median_diff": float(d.median()),
                        "auto_level": float(lv.loc[idx].median())})
    return pd.DataFrame(out)


def misestimate_table(df: pd.DataFrame) -> pd.DataFrame:
    """auto@10 (level picked at an assumed 10 bps, pays the drawn cost) against z2.0 and against auto."""
    rows = []
    for a, b in (("z2.0", "auto@10"), ("auto@10", "auto")):
        t = table(df, a, b)
        t.insert(0, "comparison", f"{b} vs {a}")
        rows.append(t.rename(columns={a: "median_a", b: "median_b"}))
    return pd.concat(rows, ignore_index=True)


def power_table(win_rate: float = 0.75, n_rows: int = 3) -> pd.DataFrame:
    """Chance a row with a true win rate ``win_rate`` gets a Holm p < 0.05 (Bonferroni bound over ``n_rows``)."""
    from scipy.stats import binom, binomtest

    out = []
    for n in POWER_N:
        # the decision's two-sided sign test, on the winning side; ties ignored
        k_min = next(k for k in range((n + 1) // 2, n + 1) if binomtest(k, n, 0.5).pvalue * n_rows < 0.05)
        out.append({"n_seeds": n, "wins_needed": k_min, "power": float(binom.sf(k_min - 1, n, win_rate))})
    return pd.DataFrame(out)


def posthoc() -> None:
    df = pd.read_csv(RESULTS / "dec14_random_cost.csv")
    b, m, pw = bucket_table(df), misestimate_table(df), power_table()
    b.to_csv(RESULTS / "dec14_buckets.csv", index=False)
    m.to_csv(RESULTS / "dec14_misestimate.csv", index=False)
    pw.to_csv(RESULTS / "dec14_power.csv", index=False)
    for t in (b, m, pw):
        print(t.round(3).to_string(index=False))


if __name__ == "__main__" and "--posthoc" in sys.argv:
    posthoc()
