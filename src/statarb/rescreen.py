"""Per-window universe re-screening walk-forward.

The Oct 5 walk-forward traded one *known* pair. This module screens the full
price universe inside each formation window, then trades only the discoveries
of a chosen rule (BH, BH+Johansen, or naive EG) in the following trading
block. Positions are equal-weighted across the (optionally ranked and capped)
selection and forced flat at block end so nothing leaks across windows.

Oct 14 adds ``rank_by`` / ``max_pairs``: discoveries can be ordered by EG p,
OU half-life, or a composite score and truncated before equal-weighting.
Ranking uses formation residuals only.

Causality contract:

* Screening, ranking and hedge estimation use formation bars only.
* Trading bars never enter the screen, the rank score, the OLS fit, or the
  Kalman warm-up.
* A break planted inside a later trading block must not change earlier returns.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .backtest import _max_drawdown, _sharpe
from .formation import AUTO_Z_ENTER_GRID, FORMATION, TRADING, _block_pnl, _borrow_cost, _window_signal, choose_z_enter
from .kalman import Q_ALPHA, Q_BETA
from .params import BORROW_BPS, N_LEGS, SLIPPAGE_BPS, SPREAD_BPS, Z_ENTER, Z_EXIT
from .rank import RANK_KEYS, select_top
from .screening import RULES, screen_pairs
from .signals import mean_reversion_positions

RULE_CHOICES = RULES  # re-export for callers


@dataclass
class RescreenResult:
    """Aggregated walk-forward book for one screening rule."""

    rule: str
    hedge: str
    sharpe: float
    total_return: float
    max_drawdown: float
    trades: int
    n_windows: int
    cost_paid: float
    rehedge_cost: float
    mean_discoveries: float
    mean_selected: float
    frac_windows_traded: float
    rank_by: str
    max_pairs: float
    returns: pd.Series = field(repr=False)
    windows: pd.DataFrame = field(repr=False)
    borrow_cost: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "sharpe": self.sharpe,
            "total_return": self.total_return,
            "max_drawdown": self.max_drawdown,
            "trades": float(self.trades),
            "n_windows": float(self.n_windows),
            "cost_paid": self.cost_paid,
            "rehedge_cost": self.rehedge_cost,
            "borrow_cost": self.borrow_cost,
            "mean_discoveries": self.mean_discoveries,
            "mean_selected": self.mean_selected,
            "frac_windows_traded": self.frac_windows_traded,
            "max_pairs": self.max_pairs,
        }


def _pair_block_returns(
    y: np.ndarray,
    x: np.ndarray,
    *,
    hedge: str,
    z_enter: float,
    z_exit: float,
    rate: float,
    n_legs: int,
    q_beta: float,
    q_alpha: float,
    formation: int,
    use_time_stop: bool = False,
    time_stop_multiple: float = 3.0,
    borrow_bps: float = 0.0,
    exec_delay: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, np.ndarray]:
    """One trading-block PnL for a single screened pair (formation already known).

    Returns ``(net, trade_cost, rehedge, n_trades, borrow)``; ``net`` already
    has all three costs subtracted.
    """
    from .ou import fit_ou
    from .rank import formation_residual

    yf, xf = y[:formation], x[:formation]
    yt, xt = y[formation:], x[formation:]
    z, beta, _ = _window_signal(yf, xf, yt, xt, hedge, q_beta, q_alpha)
    max_hold = None
    if use_time_stop:
        try:
            fit = fit_ou(formation_residual(yf, xf))
            max_hold = fit.max_hold(time_stop_multiple)
        except ValueError:
            max_hold = None
    pos = mean_reversion_positions(
        pd.Series(z), z_enter=z_enter, z_exit=z_exit, max_hold=max_hold
    ).to_numpy(dtype=float, copy=True)
    d = min(int(exec_delay), len(pos))
    if d:
        # the book decided at close t is held from close t + d (the block still starts and ends flat)
        pos = np.concatenate([np.zeros(d), pos[: len(pos) - d]])
    pos[-1] = 0.0
    g, c, rh = _block_pnl(yt, xt, pos, beta, rate, n_legs)
    bw = _borrow_cost(yt, xt, pos, beta, borrow_bps)
    prev = np.concatenate([[0.0], pos[:-1]])
    n_tr = int(((prev == 0) & (pos != 0)).sum() + ((prev != 0) & (pos != 0) & (prev != pos)).sum())
    return g - c - rh - bw, c, rh, n_tr, bw


def universe_formation_backtest(
    prices: pd.DataFrame,
    *,
    rule: str = "bh",
    hedge: str = "ols",
    formation: int = FORMATION,
    trading: int = TRADING,
    z_enter: float | str | None = None,  # Dec 15: None = "auto" with the OLS hedge, fixed Z_ENTER otherwise
    z_exit: float = Z_EXIT,
    spread_bps: float = SPREAD_BPS,
    slippage_bps: float = SLIPPAGE_BPS,
    n_legs: int = N_LEGS,
    q_beta: float = Q_BETA,
    q_alpha: float = Q_ALPHA,
    alpha: float = 0.05,
    z_enter_grid: tuple[float, ...] = AUTO_Z_ENTER_GRID,
    exec_delay: int = 0,
    choice_bps: float | None = None,
    maxlag: int | None = 1,
    rank_by: str = "eg_p",
    max_pairs: int | None = None,
    use_time_stop: bool = False,
    time_stop_multiple: float = 3.0,
    borrow_bps: float = BORROW_BPS,
) -> RescreenResult:
    """Roll formation/trading windows; screen on formation, trade discoveries.

    ``rule`` must be one of ``screening.RULES``. When a window yields zero
    discoveries the book stays flat (zero return, zero cost) for that block.
    When there are several, ``rank_by`` / ``max_pairs`` select a subset (see
    ``statarb.rank.select_top``); each kept pair is traded independently and
    the block return is the equal-weight average of their costed returns.

    ``use_time_stop`` fits an OU half-life on the formation residual and passes
    ``ceil(time_stop_multiple * half_life)`` into ``mean_reversion_positions``.

    ``borrow_bps`` charges the short-leg stock-borrow fee of
    ``formation._borrow_cost`` on every held bar (annualised, default 0).

    ``z_enter="auto"`` (OLS hedge only; Dec 6) picks each selected pair's entry level for each
    block from ``z_enter_grid`` with ``formation.choose_z_enter`` on that pair's formation bars,
    net of the same costs, as the single-pair book has done since Dec 2. The default stays the
    fixed ``Z_ENTER``: the Dec 6 pre-registered test (seeds 2300-2319) failed H1 (auto behind on
    median in all 3 primary rows at 10 bps, none significant) while passing H2 (no harm; the 5 and
    20 bps rows go auto's way), so ``"auto"`` is an explicit opt-in here. Dec 14 re-tested it with a
    per-seed cost drawn log-uniform on [5, 20] bps (seeds 2400-2419): auto was ahead on median in 2 of
    3 rows but no Holm p fell below 0.05 (half-life 3: 15 / 5, Holm 0.124), so H1 failed again (H2
    passed) and the default stayed fixed. Dec 15 ran the powered replication Dec 14 named (60 fresh seeds
    2500-2559, per-seed cost log-uniform on [5, 20] bps, half-lives 3 and 5, sized before it ran): auto beat
    fixed 2.0 in both rows with Holm p < 0.05 (half-life 3: 42 / 18, Holm 0.005; half-life 5: 39 / 20, Holm
    0.018), no row was worse, and the pooled median paired total net return was +0.0102, so by its
    pre-registered rule the default is now ``None``: ``"auto"`` with the OLS hedge and the fixed ``Z_ENTER``
    with a Kalman hedge (which does not support auto), as ``formation_trading_backtest`` has done since
    Dec 2. Pass ``z_enter=Z_ENTER`` for the pre-Dec 15 book.

    ``exec_delay`` (Dec 6, default 0) executes each pair's decided book that many closes late inside
    the block, as ``formation_trading_backtest(exec_delay=)`` does; ``"auto"`` then replays the same
    delay on formation bars. Blocks still start and end flat (no carry across blocks).

    ``choice_bps`` (Dec 14, default None) is the per-leg cost in bps that ``"auto"`` assumes when it
    picks each level on formation bars; None means the traded cost (``spread_bps + slippage_bps``).
    The trading book always pays the traded cost, so a value other than the traded cost models an
    entry level chosen under a misestimated cost. Ignored for a fixed ``z_enter``.
    """
    if choice_bps is not None and (not np.isfinite(choice_bps) or choice_bps < 0):
        raise ValueError("choice_bps must be None or a finite number >= 0")
    if int(exec_delay) != exec_delay or exec_delay < 0:
        raise ValueError("exec_delay must be a non-negative integer")
    if z_enter is None:
        z_enter = "auto" if hedge == "ols" else Z_ENTER
    auto_enter = isinstance(z_enter, str)
    if auto_enter and (z_enter != "auto" or hedge != "ols"):
        raise ValueError("z_enter must be a number, or 'auto' with the OLS hedge")
    if auto_enter and not tuple(z_enter_grid):
        raise ValueError("z_enter_grid must not be empty")
    if borrow_bps < 0:
        raise ValueError("borrow_bps must be >= 0")
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    if hedge not in ("ols", "kalman"):
        raise ValueError("hedge must be 'ols' or 'kalman'")
    if rank_by not in RANK_KEYS:
        raise ValueError(f"rank_by must be one of {RANK_KEYS}, got {rank_by!r}")
    clean = prices.astype(float).dropna().sort_index()
    if formation < 30 or trading < 2:
        raise ValueError("formation must be >= 30 bars and trading >= 2 bars")
    if len(clean) < formation + trading:
        raise ValueError("Sample shorter than one formation + trading window.")
    if clean.shape[1] < 2:
        raise ValueError("Need at least two price columns.")

    rate = (float(spread_bps) + float(slippage_bps)) / 1e4
    choice_rate = rate if choice_bps is None else float(choice_bps) / 1e4
    n = len(clean)
    rets = pd.Series(np.nan, index=clean.index, name="ret")
    cost_total = rehedge_total = borrow_total = 0.0
    trades = 0
    win_rows: list[dict] = []
    start = 0
    while start + formation + trading <= n:
        f_sl = slice(start, start + formation)
        t_sl = slice(start + formation, start + formation + trading)
        form_px = clean.iloc[f_sl]
        screen = screen_pairs(form_px, alpha=alpha, maxlag=maxlag)
        n_disc = int(screen[rule].sum())
        selected = select_top(
            screen,
            rule=rule,
            rank_by=rank_by,
            max_pairs=max_pairs,
            prices=form_px,
        )
        n_sel = int(len(selected))
        block_idx = clean.index[t_sl]
        if n_sel == 0:
            rets.loc[block_idx] = 0.0
            win_rows.append(
                {
                    "trade_start": block_idx[0],
                    "trade_end": block_idx[-1],
                    "discoveries": n_disc,
                    "selected": 0,
                    "net_return": 0.0,
                    "trades": 0,
                    "z_enter_mean": float("nan"),
                }
            )
        else:
            pair_rets = []
            block_cost = block_rh = block_bw = 0.0
            block_trades = 0
            levels = []
            for _, row in selected.iterrows():
                a, b = row["a"], row["b"]
                # Prefer the ordering with the smaller EG p (a on b vs b on a).
                if float(row["eg_p_ab"]) <= float(row["eg_p_ba"]):
                    y_col, x_col = a, b
                else:
                    y_col, x_col = b, a
                y = clean[y_col].to_numpy()[start : start + formation + trading]
                x = clean[x_col].to_numpy()[start : start + formation + trading]
                z_in = (
                    choose_z_enter(y[:formation], x[:formation], grid=tuple(z_enter_grid), z_exit=z_exit,
                                   rate=choice_rate, n_legs=n_legs, exec_delay=int(exec_delay))
                    if auto_enter else float(z_enter)
                )
                levels.append(z_in)
                r, c, rh, n_tr, bw = _pair_block_returns(
                    y,
                    x,
                    hedge=hedge,
                    z_enter=z_in,
                    z_exit=z_exit,
                    rate=rate,
                    n_legs=n_legs,
                    q_beta=q_beta,
                    q_alpha=q_alpha,
                    formation=formation,
                    use_time_stop=use_time_stop,
                    time_stop_multiple=time_stop_multiple,
                    borrow_bps=borrow_bps,
                    exec_delay=int(exec_delay),
                )
                pair_rets.append(r)
                block_cost += float(c.sum() + bw.sum())
                block_rh += float(rh.sum())
                block_bw += float(bw.sum())
                block_trades += n_tr
            avg = np.mean(np.vstack(pair_rets), axis=0)
            rets.loc[block_idx] = avg
            # Costs are averages across equal-weighted *selected* pairs so they
            # stay on the same scale as the averaged returns.
            cost_total += block_cost / n_sel
            rehedge_total += block_rh / n_sel
            borrow_total += block_bw / n_sel
            trades += block_trades
            win_rows.append(
                {
                    "trade_start": block_idx[0],
                    "trade_end": block_idx[-1],
                    "discoveries": n_disc,
                    "selected": n_sel,
                    "net_return": float(np.prod(1.0 + avg) - 1.0),
                    "trades": block_trades,
                    "z_enter_mean": float(np.mean(levels)),
                }
            )
        start += trading

    traded = rets.dropna()
    windows = pd.DataFrame(win_rows)
    n_windows = len(windows)
    return RescreenResult(
        rule=rule,
        hedge=hedge,
        sharpe=_sharpe(traded),
        total_return=float((1.0 + traded).prod() - 1.0) if len(traded) else 0.0,
        max_drawdown=_max_drawdown(traded),
        trades=trades,
        n_windows=n_windows,
        cost_paid=cost_total,
        rehedge_cost=rehedge_total,
        mean_discoveries=float(windows["discoveries"].mean()) if n_windows else 0.0,
        mean_selected=float(windows["selected"].mean()) if n_windows else 0.0,
        frac_windows_traded=float((windows["selected"] > 0).mean()) if n_windows else 0.0,
        rank_by=rank_by,
        max_pairs=float(max_pairs) if max_pairs is not None else float("inf"),
        returns=traded,
        windows=windows,
        borrow_cost=borrow_total,
    )


def compare_rules(
    prices: pd.DataFrame,
    rules: tuple[str, ...] = ("naive", "bh", "bh_johansen"),
    **kwargs,
) -> pd.DataFrame:
    """Run the same walk-forward under several screening rules."""
    rows = {r: universe_formation_backtest(prices, rule=r, **kwargs).as_dict() for r in rules}
    return pd.DataFrame(rows).T


def compare_rank_policies(
    prices: pd.DataFrame,
    *,
    rule: str = "bh",
    policies: tuple[tuple[str, int | None], ...] = (
        ("eg_p", None),
        ("eg_p", 1),
        ("score", 1),
        ("half_life", 1),
    ),
    **kwargs,
) -> pd.DataFrame:
    """Same walk-forward under several (rank_by, max_pairs) policies."""
    rows = {}
    for rank_by, max_pairs in policies:
        key = f"{rank_by}_cap{max_pairs if max_pairs is not None else 'all'}"
        res = universe_formation_backtest(
            prices, rule=rule, rank_by=rank_by, max_pairs=max_pairs, **kwargs
        )
        rows[key] = res.as_dict()
    return pd.DataFrame(rows).T
