"""Dec 6: does the cost-aware per-block entry level (``z_enter="auto"``) pay in the universe re-screen book?

Synthetic, seeded, offline. Run: ``python scripts/run_dec06_experiments.py`` (~4 min on 6 processes); post-hoc readings:
``python scripts/run_dec06_experiments.py --posthoc`` (~2 min).

Why: the Dec 2 and Dec 4 weaknesses both say ``universe_formation_backtest`` (per-window re-screen)
still trades a fixed 2.0 while the single-pair OLS book picks its entry level per block since Dec 2.
The universe book is where the screen, not the analyst, picks the pairs, so the per-block choice has
to earn its place there separately.

Book: ``universe_formation_backtest`` (BH screen, OLS hedge, equal weight over all discoveries,
252-bar formation, 63-bar blocks, flat at block end) on ``make_planted_universe(8 noise assets,
2 planted pairs, N 1260)`` with one half-life for both planted pairs.
Arms: ``auto`` (grid {1.5, 2.0, 2.5, 3.0}, the challenger) vs ``z2.0`` (the shipped default).
Primary rows: half-lives {3, 5, 8} at 10 bps per leg (the frozen cost). Cost rows: the same
half-lives at 5 and 20 bps per leg. The universe book has no execution delay.

Why not the single-pair half-lives 5 / 10 / 20: on dev seeds the BH screen over 66 candidate pairs
on 252 formation bars discovers nothing in most blocks at half-life 10 or 20 (5 of 6 dev runs are
flat for the whole sample, Sharpe 0 under both arms), so those rows cannot test an entry level.
Discovery is the binding constraint: mean selected pairs per block on dev seeds is about 1.9 at
half-life 3, 0.8 at 5 and 0.15 at 8.

Dev check (seeds 4-6 only, never used for a decision; pinned by ``tests/test_dec06_protocol.py``):
see ``DEV_OBSERVATIONS`` below.

Fixed before the first run on any seed below: 20 new seeds 2300-2319; the rows and arms above;
Holm over the 3 primary paired sign tests (auto vs z2.0) and, separately, over the 6 cost-row tests.

Decision rules (the Dec 2 bar, scaled to 3 primary rows):

* H1 (it pays): auto's median net Sharpe is above z2.0 in >= 2 of 3 primary rows, AND auto is better
  with a Holm-adjusted sign test p < 0.05 in >= 1 primary row.
* H2 (it does no harm): in none of the 9 rows is auto worse with Holm p < 0.05 (within its family)
  and a median more than 0.10 below z2.0.

Ships ON (``universe_formation_backtest`` defaults to ``z_enter="auto"`` for the OLS hedge) only if
H1 and H2 both pass; otherwise it ships OFF and the universe default stays fixed 2.0.

Expectation (dev seeds only): H1 fails (auto is ahead only at half-life 3 and 0 / 3 at half-life 5,
like the single-pair book on fast pairs), H2 passes (20 bps rows go auto's way), so it ships OFF.
"""

from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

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

SEEDS = range(2300, 2320)
DEV_SEEDS = (4, 5, 6)
N = 1260
N_NOISE, N_PLANTED = 8, 2
HALF_LIVES = (3.0, 5.0, 8.0)
BASE_BPS = 10.0
COST_BPS = (5.0, 20.0)
GRID = (1.5, 2.0, 2.5, 3.0)
ARMS = {"auto": "auto", "z2.0": 2.0}
H1_ROWS, H1_SIG, H2_DROP = 2, 1, 0.10
RESULTS = B.RESULTS
# auto vs z2.0 paired wins / losses / ties on seeds 4-6 (decides nothing)
DEV_OBSERVATIONS: dict = {
    ("primary", 3.0, 10.0): (2, 1, 0),
    ("primary", 5.0, 10.0): (0, 3, 0),
    ("primary", 8.0, 10.0): (0, 1, 2),
    ("cost", 3.0, 20.0): (3, 0, 0),
    ("cost", 5.0, 20.0): (2, 1, 0),
    ("cost", 3.0, 5.0): (2, 1, 0),
}
EXPECTATION = ("H1 fails (auto ahead only at half-life 3 on dev and behind 0 / 3 at half-life 5, as the "
               "single-pair book is on fast pairs), H2 passes (auto is a cost hedge: 20 bps rows go its way); "
               "ships OFF")
assert GRID == AUTO_Z_ENTER_GRID


def _cells(half_lives, cost_bps):
    for hl in half_lives:
        yield "primary", hl, BASE_BPS
        for c in cost_bps:
            yield "cost", hl, c


def _one(args) -> list[dict]:
    fam, hl, c, s = args
    frame, _ = make_planted_universe(N_NOISE, N_PLANTED, N, half_life=hl, seed=s)
    out = []
    for arm, ze in ARMS.items():
        r = universe_formation_backtest(frame, rule="bh", z_enter=ze, z_enter_grid=GRID,
                                        spread_bps=c / 2, slippage_bps=c / 2)
        w = r.windows
        out.append({"family": fam, "half_life": hl, "cost_bps": c, "seed": s, "arm": arm, "sharpe": r.sharpe,
                    "total_return": r.total_return, "cost": r.cost_paid, "trades": r.trades,
                    "mean_selected": r.mean_selected,
                    "mean_z_enter": float(w.loc[w.selected > 0, "z_enter_mean"].mean())})
    return out


def run(seeds=SEEDS, half_lives=HALF_LIVES, cost_bps=COST_BPS, processes: int = 6) -> pd.DataFrame:
    jobs = [(fam, hl, c, s) for fam, hl, c in _cells(half_lives, cost_bps) for s in seeds]
    if processes > 1:
        with Pool(processes) as pool:
            parts = pool.map(_one, jobs)
    else:
        parts = [_one(j) for j in jobs]
    return pd.DataFrame([r for p in parts for r in p])


def table(df: pd.DataFrame, family: str, a: str = "z2.0", b: str = "auto") -> pd.DataFrame:
    """Paired medians, wins/losses of ``b`` over ``a`` and Holm p within one family of rows."""
    f = df[df.family == family]
    return B.paired(f.rename(columns={"cost_bps": "jump"}), a, b).rename(columns={"jump": "cost_bps"})


def decide(df: pd.DataFrame) -> dict:
    p, c = table(df, "primary"), table(df, "cost")
    ahead = p["auto"] > p["z2.0"]
    sig_better = (p.wins > p.losses) & (p.holm_p < 0.05)
    harm = [((t.losses > t.wins) & (t.holm_p < 0.05) & (t["z2.0"] - t["auto"] > H2_DROP)) for t in (p, c)]
    n_harm = int(sum(h.sum() for h in harm))
    h1 = bool(int(ahead.sum()) >= H1_ROWS and int(sig_better.sum()) >= H1_SIG)
    h2 = n_harm == 0
    return {"H1": h1, "H2": h2, "ship_on": h1 and h2, "n_ahead": int(ahead.sum()),
            "n_sig_better": int(sig_better.sum()), "n_harm": n_harm, "primary": p, "cost": c}


def main() -> None:
    df = run()
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "dec06_universe_auto_z.csv", index=False)
    d = decide(df)
    print(d["primary"].round(3).to_string(index=False))
    print(d["cost"].round(3).to_string(index=False))
    print({k: v for k, v in d.items() if k not in ("primary", "cost")})


if __name__ == "__main__" and "--posthoc" not in sys.argv:
    main()


# ---------------------------------------------------------------------------
# post-hoc readings (decide nothing; written after the verdicts)

SWEEP_BPS = (5.0, 7.5, 10.0, 12.5, 15.0, 20.0)
SWEEP_HALF_LIFE = 3.0


def band_table(df: pd.DataFrame) -> pd.DataFrame:
    """Per (half-life, cost): auto's median chosen level, and median trades / cost paid under each arm."""
    g = df.groupby(["half_life", "cost_bps", "arm"])[["mean_z_enter", "trades", "cost"]].median().unstack("arm")
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    flat = df[df.arm == "z2.0"].groupby(["half_life", "cost_bps"]).sharpe.apply(lambda s: int((s == 0).sum()))
    return g.drop(columns=["mean_z_enter_z2.0"]).assign(flat_runs=flat).reset_index()


def cost_sweep(seeds=SEEDS, processes: int = 6) -> pd.DataFrame:
    """Half-life 3 only: paired auto - z2.0 across a finer cost grid (where does fixed 2.0 sit best?)."""
    jobs = [("sweep", SWEEP_HALF_LIFE, c, s) for c in SWEEP_BPS for s in seeds]
    with Pool(processes) as pool:
        parts = pool.map(_one, jobs)
    df = pd.DataFrame([r for p in parts for r in p])
    out = []
    for c, g in df.groupby("cost_bps"):
        piv = g.pivot(index="seed", columns="arm", values="sharpe")
        d = piv["auto"] - piv["z2.0"]
        lv = g[g.arm == "auto"].mean_z_enter.median()
        out.append({"cost_bps": c, "z2.0": piv["z2.0"].median(), "auto": piv["auto"].median(),
                    "median_diff": d.median(), "wins": int((d > 1e-12).sum()), "losses": int((d < -1e-12).sum()),
                    "auto_level": lv})
    return pd.DataFrame(out)


def _one_delayed(args) -> list[dict]:
    hl, s = args
    frame, _ = make_planted_universe(N_NOISE, N_PLANTED, N, half_life=hl, seed=s)
    out = []
    for d in (0, 1):
        for arm, ze in ARMS.items():
            r = universe_formation_backtest(frame, rule="bh", z_enter=ze, z_enter_grid=GRID, exec_delay=d,
                                            spread_bps=BASE_BPS / 2, slippage_bps=BASE_BPS / 2)
            out.append({"half_life": hl, "delay": d, "seed": s, "arm": arm, "sharpe": r.sharpe})
    return out


def delay_reading(seeds=SEEDS, processes: int = 6) -> pd.DataFrame:
    """Post-hoc (decides nothing): one close late at 10 bps, auto vs fixed 2.0, and what the delay costs fixed 2.0."""
    with Pool(processes) as pool:
        parts = pool.map(_one_delayed, [(hl, s) for hl in HALF_LIVES for s in seeds])
    df = pd.DataFrame([r for p in parts for r in p])
    out = []
    for hl, g in df.groupby("half_life"):
        piv = g.pivot_table(index="seed", columns=["delay", "arm"], values="sharpe")
        d = piv[(1, "auto")] - piv[(1, "z2.0")]
        lag = piv[(1, "z2.0")] - piv[(0, "z2.0")]
        out.append({"half_life": hl, "z2.0_d0": piv[(0, "z2.0")].median(), "z2.0_d1": piv[(1, "z2.0")].median(),
                    "auto_d1": piv[(1, "auto")].median(), "wins_d1": int((d > 1e-12).sum()),
                    "losses_d1": int((d < -1e-12).sum()), "delay_cost_median": lag.median()})
    return pd.DataFrame(out)


def posthoc() -> None:
    df = pd.read_csv(RESULTS / "dec06_universe_auto_z.csv")
    bt = band_table(df)
    sw = cost_sweep()
    bt.to_csv(RESULTS / "dec06_band.csv", index=False)
    sw.to_csv(RESULTS / "dec06_cost_sweep.csv", index=False)
    print(bt.round(3).to_string(index=False))
    print(sw.round(3).to_string(index=False))
    dl = delay_reading()
    dl.to_csv(RESULTS / "dec06_delay.csv", index=False)
    print(dl.round(3).to_string(index=False))


if __name__ == "__main__" and "--posthoc" in sys.argv:
    posthoc()
