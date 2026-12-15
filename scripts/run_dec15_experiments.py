"""Dec 15: a powered replication of the universe book's per-block entry level (``z_enter="auto"``) under random costs.

Synthetic, seeded, offline. Run: ``python scripts/run_dec15_experiments.py`` (~5 min on 6 processes); post-hoc
readings: ``python scripts/run_dec15_experiments.py --posthoc``.

Why: Dec 6 (one frozen 10 bps) and Dec 14 (per-seed cost log-uniform on [5, 20] bps) both failed H1, and both
times half-life 3 leaned auto's way (Dec 14: 15 / 5, raw sign p 0.041, Holm 0.124). Dec 14's own power reading
said why a 20-seed run cannot settle it: under Holm over 3 rows a row needs 16 of 20 wins, which a true 75% win
rate reaches with probability 0.415. Dec 14's next step: "a pre-registered run of about 60 seeds on the rows where
the screen finds pairs". This is that run, sized before it runs with ``statarb.power``.

Rows: half-lives {3, 5} only. On Dec 14's (spent) seeds the BH screen kept a mean 1.79 pairs per block at half-life
3, 0.72 at 5 and 0.16 at 8, where 5 of 20 auto books (4 of 20 fixed) never traded and both medians were 0.000: that
row is decided by discovery, not by the entry level, so it is dropped rather than left to dilute Holm.

Book: as Dec 6 / Dec 14 (BH screen, OLS hedge, equal weight over all discoveries, 252-bar formation, 63-bar blocks,
flat at block end, no execution delay) on ``make_planted_universe(8 noise assets, 2 planted pairs, N 1260)``.
Cost: each seed draws its own per-leg cost, log-uniform on [5, 20] bps, from a new stream ``COST_SEED`` = 1515
(one draw per seed, shared by both half-lives and every arm; spread and slippage split it equally). Auto picks its
level knowing the drawn cost (``choice_bps`` = None). Every Sharpe is net of that cost, on trading-block returns
only (each block's level is chosen on its own formation window: walk-forward, out of sample).
Arms: ``auto`` (grid {1.5, 2.0, 2.5, 3.0}, the challenger) vs ``z2.0`` (the shipped universe default).
Report-only arm (decides nothing): ``auto@10`` (level picked as if the cost were 10 bps, pays the drawn cost).

Sizing (``POWER``, from ``statarb.power``, written before any seed below ran): with Holm over 2 rows, a row passes
with 40 of 60 decisive wins. Power at a true win rate of 0.60 / 0.65 / 0.70 / 0.75 is 0.179 / 0.452 / 0.762 /
0.946 (at 20 seeds: 0.051 / 0.118 / 0.238 / 0.415). 60 seeds is the run Dec 14 named; it is well powered for the
0.75 that Dec 14 observed and only a coin flip for 0.65.

Fixed before the first run on any seed below: 60 new seeds 2500-2559 (no earlier script used 25xx); dev seeds
10-12; the cost stream; rows, arms, grid; Holm over the 2 paired sign tests (auto vs z2.0, ties dropped).

Decision rules:

* H1 (it pays): in at least 1 of the 2 rows, auto beats z2.0 on median net Sharpe with more wins than losses and a
  Holm-adjusted sign p < 0.05.
* H2 (it does no harm): in neither row is auto worse (more losses than wins) with Holm p < 0.05 and a median more
  than 0.10 below z2.0.
* H3 (the edge survives costs in money, not just Sharpe): pooled over both rows, auto's median paired difference
  in total net return is >= 0.

Ships ON (``universe_formation_backtest`` defaults to ``z_enter="auto"``) only if H1, H2 and H3 all pass; otherwise
OFF and the universe default stays fixed 2.0.
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from statarb.formation import AUTO_Z_ENTER_GRID  # noqa: E402
from statarb.power import power, wins_needed  # noqa: E402
from statarb.rescreen import universe_formation_backtest  # noqa: E402
from statarb.synth import make_planted_universe  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_nov20b_experiments as B  # noqa: E402

SEEDS = range(2500, 2560)
DEV_SEEDS = (10, 11, 12)
N = 1260
N_NOISE, N_PLANTED = 8, 2
HALF_LIVES = (3.0, 5.0)
DROPPED_HALF_LIFE = 8.0
COST_SEED = 1515
COST_RANGE = (5.0, 20.0)  # per-leg bps, log-uniform
ASSUMED_BPS = 10.0  # the report-only auto@10 arm
GRID = (1.5, 2.0, 2.5, 3.0)
ARMS = {"auto": ("auto", None), "z2.0": (2.0, None), "auto@10": ("auto", ASSUMED_BPS)}
DECISION_ARMS = ("z2.0", "auto")
H1_SIG, H2_DROP, H3_MIN = 1, 0.10, 0.0
N_ROWS = len(HALF_LIVES)
POWER_RATES = (0.60, 0.65, 0.70, 0.75)
# written before any seed ran: (n seeds, wins needed under Holm over 2 rows, power at POWER_RATES)
POWER = {20: (16, (0.051, 0.118, 0.238, 0.415)), 60: (40, (0.179, 0.452, 0.762, 0.946))}
# Dec 14's discovery reading on its spent seeds 2400-2419 (mean pairs kept per block, all arms equal)
DEC14_DISCOVERY = {3.0: 1.79, 5.0: 0.72, 8.0: 0.16}
RESULTS = B.RESULTS
# auto vs z2.0 paired wins / losses / ties on dev seeds 10-12 (decides nothing), with their cost draws
DEV_OBSERVATIONS: dict = {3.0: (3, 0, 0), 5.0: (1, 2, 0)}
DEV_COSTS: dict = {10: 13.28, 11: 9.13, 12: 12.98}
EXPECTATION = ("H1 passes on the half-life 3 row (Dec 14 saw 15 / 5; if the true win rate is 0.70-0.75 the power is "
               "0.76-0.95), half-life 5 stays near a coin flip (Dec 14 11 / 9, dev 1 / 2), H2 passes, H3 passes "
               "because the Sharpe edge at half-life 3 comes from cheaper or better-timed entries; written guess: "
               "ships ON, with roughly a one-in-three chance that H1 misses again")
assert GRID == AUTO_Z_ENTER_GRID


def power_table(seeds=(20, 60), rates=POWER_RATES) -> dict:
    return {n: (wins_needed(n, m=N_ROWS), tuple(round(power(n, r, m=N_ROWS), 3) for r in rates)) for n in seeds}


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


def return_diff(df: pd.DataFrame, a: str = "z2.0", b: str = "auto") -> pd.Series:
    """Paired total-net-return differences ``b - a``, one per (half-life, seed)."""
    piv = df[df.arm.isin((a, b))].pivot_table(index=["half_life", "seed"], columns="arm", values="total_return")
    return piv[b] - piv[a]


def decide(df: pd.DataFrame) -> dict:
    p = table(df)
    sig_better = (p.wins > p.losses) & (p.holm_p < 0.05) & (p["auto"] > p["z2.0"])
    harm = (p.losses > p.wins) & (p.holm_p < 0.05) & (p["z2.0"] - p["auto"] > H2_DROP)
    ret = float(return_diff(df).median())
    h1 = int(sig_better.sum()) >= H1_SIG
    h2 = int(harm.sum()) == 0
    h3 = ret >= H3_MIN
    return {"H1": bool(h1), "H2": bool(h2), "H3": bool(h3), "ship_on": bool(h1 and h2 and h3),
            "n_sig_better": int(sig_better.sum()), "n_harm": int(harm.sum()), "median_return_diff": ret,
            "primary": p}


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
    df.to_csv(RESULTS / "dec15_powered.csv", index=False)
    d = decide(df)
    print(d["primary"].round(3).to_string(index=False))
    print({k: v for k, v in d.items() if k != "primary"})


if __name__ == "__main__" and "--dev" in sys.argv:
    dv = run(seeds=DEV_SEEDS, processes=3)
    print({s: round(draw_cost(s), 2) for s in DEV_SEEDS}, dev_observations(dv), power_table())
elif __name__ == "__main__" and "--posthoc" not in sys.argv:
    main()


# ---------------------------------------------------------------------------
# post-hoc readings (decide nothing; written after the verdicts)

BOOT_SEED, N_BOOT = 1515, 2000


def bucket_table(df: pd.DataFrame) -> pd.DataFrame:
    """Dec 14's per-cost-bucket reading on these seeds: wins / losses, median diff and auto's median level."""
    import run_dec14_experiments as D14

    return D14.bucket_table(df)


def misestimate_table(df: pd.DataFrame) -> pd.DataFrame:
    """auto@10 (level picked at an assumed 10 bps, pays the drawn cost) against z2.0 and against auto."""
    rows = []
    for a, b in (("z2.0", "auto@10"), ("auto@10", "auto")):
        t = table(df, a, b)
        t.insert(0, "comparison", f"{b} vs {a}")
        rows.append(t.rename(columns={a: "median_a", b: "median_b"}))
    return pd.concat(rows, ignore_index=True)


def effect_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per row: observed win rate, median paired Sharpe difference with a seeded bootstrap 95% CI, trades and cost."""
    rng = np.random.default_rng(BOOT_SEED)
    out = []
    for hl, g in df.groupby("half_life"):
        piv = g.pivot(index="seed", columns="arm", values="sharpe")
        d = (piv["auto"] - piv["z2.0"]).to_numpy()
        boots = np.median(rng.choice(d, size=(N_BOOT, d.size), replace=True), axis=1)
        tr = g.pivot(index="seed", columns="arm", values="trades")
        co = g.pivot(index="seed", columns="arm", values="cost")
        out.append({"half_life": hl, "win_rate": float((d > 1e-12).sum() / max((np.abs(d) > 1e-12).sum(), 1)),
                    "median_diff": float(np.median(d)), "ci_lo": float(np.quantile(boots, 0.025)),
                    "ci_hi": float(np.quantile(boots, 0.975)),
                    "trades_auto": float(tr["auto"].median()), "trades_z2": float(tr["z2.0"].median()),
                    "cost_auto": float(co["auto"].median()), "cost_z2": float(co["z2.0"].median())})
    return pd.DataFrame(out)


def pooled_with_dec14(df: pd.DataFrame) -> pd.DataFrame:
    """Dec 14 + Dec 15 on the shared rows (80 seeds at half-lives 3 and 5): the sign test on all of them."""
    d14 = pd.read_csv(RESULTS / "dec14_random_cost.csv")
    both = pd.concat([d14[d14.half_life.isin(HALF_LIVES)], df], ignore_index=True)
    return table(both)


def posthoc() -> None:
    df = pd.read_csv(RESULTS / "dec15_powered.csv")
    b, m, e, p = bucket_table(df), misestimate_table(df), effect_table(df), pooled_with_dec14(df)
    b.to_csv(RESULTS / "dec15_buckets.csv", index=False)
    m.to_csv(RESULTS / "dec15_misestimate.csv", index=False)
    e.to_csv(RESULTS / "dec15_effect.csv", index=False)
    p.to_csv(RESULTS / "dec15_pooled_dec14.csv", index=False)
    for t in (b, m, e, p):
        print(t.round(3).to_string(index=False))


if __name__ == "__main__" and "--posthoc" in sys.argv:
    posthoc()
