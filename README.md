# stat-arb-pairs

Research slice for a **KO / PEP Engle-Granger pairs trade**. It estimates a hedge ratio by OLS, treats the residual as a spread, trades a z-score mean-reversion rule, subtracts explicit spread + slippage costs, and reports a **date-based walk-forward** so in-sample Sharpe is not mistaken for an out-of-sample result.

This is a method check, not a live book. **Do not read any number here as live PnL or alpha.**

## Today's hypothesis

1. KO and PEP daily adjusted closes are cointegrated, so the OLS residual (spread) is mean-reverting.
2. A z-score of that spread, using a hedge ratio from Engle-Granger, can be traded after explicit spread + slippage costs.
3. A date-based walk-forward split will show whether out-of-sample Sharpe is real or only in-sample fit.

The notebook runs that pipeline on Yahoo KO/PEP when the network cooperates, otherwise on `data/sample_ko_pep.csv`. The CSV is a **synthetic sample, not live market data**. If the file is missing, `python data/make_sample.py` (or the notebook itself) writes it.

## What is implemented

| Piece | What it does | What it does not do |
| --- | --- | --- |
| `engle_granger` | OLS of *y* on *x* (constant + slope) and `statsmodels.tsa.stattools.coint` | Does not pick the pair, does not use returns as the coint input |
| `johansen` | `coint_johansen` trace / max-eig stats and critical values | **Not used for trading.** No fake "Johansen says yes" flag |
| `signals` | Spread \\(y - a - \\beta x\\), rolling or frozen z-score, {-1,0,+1} book | No Kalman hedge, no half-life sizer, no volatility targeting |
| `backtest` | Close-to-close long-short residual, costs on \\|\u0394position\\| \u00d7 2 legs, Sharpe / DD / trades / turnover | No borrow, no dividends as cash (prices are treated as already adjusted), no impact model |
| `walk_forward` | Hedge + z stats on a train window; positions scored only after `train_end` | Not a full expanding grid search. Defaults are not optimized |

Trading always uses **Engle-Granger**. Johansen is printed as a diagnostic so we do not pretend the VECM was estimated and then ignore it, and so we do not invent VECM results.

## Default parameters (not optimized)

These are textbook starting points, frozen before looking at KO/PEP:

| Name | Default | Role |
| --- | --- | --- |
| `Z_ENTER` | 2.0 | Open when \\|z\\| exceeds this (the OLS formation book picks it per block from 1.5-3.0 since Dec 2; a static 2.5 failed on fresh seeds on Dec 4; the universe re-screen book kept 2.0 after `auto` failed there on Dec 6 and under random costs on Dec 14, and defaults to `auto` with the OLS hedge since a powered 60-seed replication passed on Dec 15; see those slices) |
| `Z_EXIT` | 0.5 | Flatten when \\|z\\| mean-reverts through this |
| `Z_WINDOW` | 60 | Rolling z window (only if `z_mode='rolling'`) |
| `SPREAD_BPS` | 5 | Bid-ask, per leg, on \\|\u0394position\\| |
| `SLIPPAGE_BPS` | 5 | Extra slippage, per leg, on \\|\u0394position\\| |
| `N_LEGS` | 2 | Long one name, short the other |
| `TRAIN_FRAC` | 0.70 | Walk-forward train fraction when no `train_end` is passed |
| `MIN_TRAIN_OBS` | 252 | Intended minimum train length on real daily data |
| `ANNUALIZATION` | 252 | Sharpe scale |

Cost of a unit entry or exit is `N_LEGS * (SPREAD_BPS + SLIPPAGE_BPS) / 1e4` of lagged gross notional (`|y| + |\u03b2| |x|`). A full round-trip is two of those (enter + exit), about **40 bps** at the defaults. That is conservative relative to a 5 bps mid-touch on liquid US large caps, and **still not a live cost model**.

Walk-forward default `z_mode='train_stats'` freezes residual mean and std on the train window. That is stricter (and more brittle) than a rolling z-score; it is the right test of "did we just fit the sample."

## Metric definitions

- **Gross notional return** of the hedge portfolio: `(\u0394y - \u03b2 \u0394x) / (|y_{t-1}| + |\u03b2| |x_{t-1}|)`.
- **Strategy return** (uncosted): `position[t-1] * hp_ret[t]`. The book decided at close *t-1* earns the move into close *t* (no same-bar look-ahead).
- **Costed return**: uncosted minus cost of that bar's change in the *held* book.
- **Total return**: last equity / 1 \u2212 1, equity compounded from daily returns starting at 1.
- **Sharpe**: `mean(r) / std(r, ddof=1) * sqrt(252)` on daily returns. Undefined series with < 2 points \u2192 NaN; zero vol \u2192 0.
- **Max drawdown**: min of `equity / cummax(equity) - 1` (a non-positive number).
- **Trade count**: entries from flat plus sign flips (not fills \u00d7 shares).
- **Turnover**: mean daily `|\u0394position|`.

In-sample (train) metrics are shown because they are the usual way to fool yourself. **Only the test columns can possibly be believed, and even those are one split on one pair.**

## Assumptions

- Prices are daily adjusted closes. Cointegration is tested in **levels**, not log-levels and not returns.
- The residual of a static OLS hedge is the traded spread. \u03b2 does not walk inside a window except when `expanding_walk_forward` re-fits on later train origins.
- We can trade at the close after computing z from that close, and the next day's move is ours. That is optimistic versus next-open or VWAP. Measured on Nov 24: one close late cuts the median Sharpe of half-life 5 pairs from 0.92 to 0.52 (see the Nov 24 second slice).
- Dollar book is 1 unit of *y* vs \u03b2 units of *x*, scaled by lagged gross notional. Not share-count integer, not dollar-neutral unless \u03b2 \u2248 y/x.
- Costs scale linearly with \\|\u0394position\\| and hit both legs. No borrow fee on the short, no locate, no halt.

## Why this can fail

Cointegration is a sample property. A KO/PEP residual that looks stationary through one decade can stop mean-reverting on a sugar-tax scare, a spin-off, a rates regime, or a year where one name re-rates on multiple while the other does not. Costs that look small in 5+5 bps still dominate a low-Sharpe spread once you actually turn the book; our defaults are a guess, not an exchange tape. The close-to-close z-score rule still has a look-ahead flavour: we assume the close is tradable at the close. Yahoo adjusted closes are **not a research-grade tape** \u2014 corporate actions, dividends, and error fills are whoever Yahoo had that day; survivorship is not modelled (both names are alive, liquid mega-caps); liquidity, borrow, and overnight gaps are not modelled. A walk-forward Sharpe on one pair after one split is still compatible with luck. None of this is live PnL.

## Oct 5 slice: OU half-life, Kalman hedge, multiple-testing screen, rolling walk-forward

All numbers below are **synthetic, seeded and offline** (`src/statarb/synth.py` plants the hedge ratio,
intercept and OU half-life, so every estimate can be checked against the truth). Reproduce with
`python scripts/run_oct05_experiments.py`. None of this is a claim about live markets.

### Method

| Module | What it does |
| --- | --- |
| `synth` | Cointegrated pairs `y = c + beta_t x + s`, with `s` an AR(1) spread whose half-life is exact (`rho = 0.5**(1/hl)`); random-walk universes where every pair is a false pair; universes with planted true pairs |
| `ou` | AR(1) fit of the spread: half-life, stationary std, entry/exit levels at `mu +/- z*sigma_eq`, and a `3 x half-life` time stop |
| `kalman` | Random-walk state `(alpha, beta)` filter, initialised by OLS on a warm-up window. Signal is the innovation z-score (prior state, never sees bar t) |
| `screening` | Engle-Granger both orderings (max p), Benjamini-Hochberg FDR at 5%, Johansen trace as a confirmation, and a summary of false positives / power / FDP per rule |
| `formation` | Non-overlapping 252-bar formation / 63-bar trading blocks. Static OLS beta frozen per block vs Kalman beta updated each bar. Forced flat at block end. Costs: 10 bps per leg per unit change, plus a re-hedge charge when the Kalman beta moves while a position is held |

### Results (20 seeds unless noted)

OU half-life recovery on 1,500 bars: planted 5 / 10 / 20 bars, median estimate 5.02 / 10.10 / 19.96
(10th to 90th percentile 4.6 to 5.6, 8.9 to 11.7, 16.6 to 22.4).

Hedge tracking when beta drifts linearly from 1.0 to 2.5: median beta RMSE 0.215 for Kalman vs 0.990
for a beta frozen at the warm-up OLS.

Pair screening, 190 candidate pairs per universe, 10 seeds:

| Rule | False pairs per pure-noise universe | Power (4 planted pairs) | FDP with planted pairs |
| --- | --- | --- | --- |
| EG one ordering, p < 0.05 | 8.5 | 1.000 | 0.748 |
| EG both orderings, p < 0.05 | 3.6 | 1.000 | 0.513 |
| Johansen trace alone, 95% | 18.8 | 1.000 | 0.859 |
| EG + Benjamini-Hochberg | 0.0 | 0.975 | 0.000 |
| BH + Johansen confirm | 0.0 | 0.975 | 0.000 |

Rolling walk-forward, net of costs (half-life 5, 12 trading blocks):

| Scenario | Median Sharpe, static OLS | Median Sharpe, Kalman | Kalman wins | Median total return, static / Kalman |
| --- | --- | --- | --- | --- |
| Constant beta | 0.50 | -0.08 | 1/20 | 1.8% / -0.2% |
| Beta drifts 1.0 to 2.5 | -1.29 | -1.09 | 15/20 | -21.0% / -16.4% |

Reading: Kalman tracks a moving hedge far better and loses less than a stale static hedge, but **both
books lose money after costs when beta drifts this fast**, and when beta is truly constant the filter's
extra flexibility only adds noise; it also trades about half as often (median 7 vs 15 entries). Better beta tracking is not the same as a
tradable edge.

### What the tests check

- OU fit recovers planted half-lives; thresholds and time stop are well defined only when `0 < b < 1`.
- Kalman is causal (a future shock does not move past estimates) and beats static OLS on drifting beta.
- On pure random-walk universes, BH keeps false discoveries near zero where naive p < 0.05 does not.
- Walk-forward: no trading inside the first formation window, flat at every block end, a break in a
  later block does not change earlier returns, costs are monotone, zero cost equals gross PnL,
  a hand-computed 3-bar PnL, and seed sweeps for both hedge scenarios (not one lucky seed).

### Weaknesses

- Synthetic only: no real-pair universe has been screened yet, so there is no out-of-sample market result.
- Kalman `q_beta` / `q_alpha` are fixed defaults, not tuned in a nested walk-forward.
- The walk-forward trades one known pair; it does not yet re-screen the universe in each formation window.
- Costs are bps on gross notional; no borrow, no market impact, closes only.


## Oct 9 slice: per-window universe re-screening and nested Kalman q tune

Oct 5 traded one known pair and used fixed Kalman noise. This slice closes those
two gaps on the same synthetic generators. Reproduce with
`python scripts/run_oct09_experiments.py`. Still synthetic, seeded and offline —
not a live-market claim.

### Method

| Module | What it does |
| --- | --- |
| `rescreen` | Each 252-bar formation window runs `screen_pairs` on the full universe; only discoveries of a chosen rule (`naive_single`, `naive`, `bh`, `bh_johansen`) are traded in the next 63-bar block. Equal-weight across discoveries; flat when none; forced flat at block end |
| `nested` | Outer 252/63 walk-forward. Inside each formation window, roll 84/21 blocks over a log-spaced `q_beta` grid `(1e-8 … 1e-4)`, pick the median-net-Sharpe winner, trade the outer block with that `q_beta`. `q_alpha` stays at the package default |

Causality: screening, OLS/Kalman warm-up and the inner q grid never see an outer
trading bar. A break planted in a later block does not change earlier returns or
earlier chosen `q_beta`.

### Results

Re-screen on pure noise (12 independent random walks, 66 candidate pairs, 8
blocks, 10 seeds), net of 10 bps/leg:

| Rule | Median discoveries / window | Median frac windows traded | Median Sharpe | Median total return | Median cost paid |
| --- | --- | --- | --- | --- | --- |
| EG one ordering, p < 0.05 | 3.06 | 0.81 | -0.27 | -4.0% | 0.031 |
| EG both orderings, p < 0.05 | 0.81 | 0.62 | -0.16 | -2.5% | 0.023 |
| EG + Benjamini-Hochberg | 0.00 | 0.00 | 0.00 | 0.0% | 0.000 |
| BH + Johansen confirm | 0.00 | 0.00 | 0.00 | 0.0% | 0.000 |

Reading: without FDR control the walk-forward *trades* the false pairs and
pays for them. BH keeps the book flat on pure noise (median), so the cost of
multiple testing shows up as turnover rather than as a screen-time footnote.

Re-screen with 3 planted pairs + 10 noise assets (10 seeds):

| Rule | Median discoveries / window | Median frac windows traded | Median Sharpe | Median total return |
| --- | --- | --- | --- | --- |
| EG both, p < 0.05 | 4.38 | 1.00 | 0.54 | 2.6% |
| EG + BH | 0.81 | 0.50 | 0.29 | 0.7% |
| BH + Johansen | 0.81 | 0.50 | 0.29 | 0.7% |

Oracle (trade one known planted pair, static OLS) vs BH-rescreened universe book
(10 seeds):

| Book | Median Sharpe | Median total return | Median discoveries / window |
| --- | --- | --- | --- |
| Oracle known pair | 0.33 | 0.9% | 1.00 |
| BH re-screen universe | 0.45 | 0.5% | 0.75 |

BH's higher median Sharpe with a *lower* total return is the flat-window effect:
roughly half the blocks do nothing, so the Sharpe denominator shrinks while the
compounded return stays smaller than the always-on oracle. Power is real but
incomplete — median discoveries stay below the three planted pairs.

Nested vs fixed Kalman `q_beta` (12 seeds, 8 blocks, half-life 5), net of costs:

| Scenario | Median Sharpe, fixed `1e-6` | Median Sharpe, nested | Nested wins | Median return, fixed / nested | Median chosen `q_beta` |
| --- | --- | --- | --- | --- | --- |
| Constant beta | 0.15 | 0.15 | 4/12 | 0.1% / 0.2% | `1e-6` (11/12 seeds) |
| Beta drifts 1.0 to 2.5 | -1.79 | -1.32 | 9/12 | -21.9% / -8.2% | `1e-5` (7) or `1e-4` (3) |

Reading: when beta is truly constant the inner search almost always keeps the
default, so nested and fixed are the same book. When beta drifts, the tune
moves `q_beta` up and loses less than the stale default — but **both books still
lose money after costs** on this drift speed. Nested tuning is not a free edge;
it is a less-bad hedge under misspecification.

### What the tests check

- Re-screen: no trading inside the first formation window, future breaks do not
  change earlier returns or discovery counts, costs are monotone, BH trades less
  than naive on pure noise, planted pairs produce trades, empty discoveries stay
  flat.
- Nested: grid coverage, short-sample fallback to `Q_BETA`, future breaks do not
  change earlier chosen `q` or returns, formation-only tuning, monotone costs,
  fixed path matches a direct `formation_trading_backtest` with the default q.

### Weaknesses

- Still synthetic only: no real-pair universe has been screened, and no cited
  public tape is bundled offline yet.
- Re-screen equal-weights every discovery; it does not rank by half-life, EG p,
  or estimated Sharpe, and it does not cap the number of concurrent pairs.
- Nested grid is coarse (5 points) and scores by Sharpe on short inner blocks;
  that score is noisy, and `q_alpha` is never tuned.
- Drift scenario still loses money after costs even with the tuned q; a slower
  drift or a different signal rule was not tried.
- Costs remain bps on gross notional; no borrow, no impact, closes only.


## Oct 14 slice: ranked/capped re-screen, OU time-stop, slower drift

Oct 9 equal-weighted every discovery and only tried a fast beta drift
(1.0 → 2.5). This slice ranks and caps discoveries, wires the existing OU
time-stop into formation/re-screen books, and re-runs nested vs fixed Kalman
across slow / medium / fast drifts. Reproduce with
`python scripts/run_oct14_experiments.py`. Still synthetic, seeded and offline.

### Method

| Module | What it does |
| --- | --- |
| `rank` | Annotate each screened pair with the OU half-life of its formation EG residual; score `(-log eg_p) / half_life` inside a tradable band [2, 40] bars; `select_top` ranks by `eg_p` / `half_life` / `score` and optionally caps at `max_pairs` |
| `rescreen` | `universe_formation_backtest(..., rank_by=, max_pairs=, use_time_stop=)` equal-weights only the selected pairs; reports `mean_selected` vs `mean_discoveries` |
| `formation` | Optional `use_time_stop` fits OU on the formation residual and passes `ceil(k * HL)` into `mean_reversion_positions` |
| `synth` | `make_planted_universe` accepts a per-pair half-life sequence so ranking tests can plant a fast/slow mix |

Causality: half-life, score, cap and the time-stop fit use formation bars only.
A break planted in a later trading block does not change earlier returns or
earlier selection counts.

### Results

Ranked / capped re-screen on a planted fast/slow mix (half-lives 4 / 8 / 28,
10 noise + 3 pairs, 8 blocks, 10 seeds), net of 10 bps/leg. Under **BH**,
median discoveries are already ~0.6 so a top-1 cap is a no-op (all policies
median Sharpe ≈ 0.23, return ≈ 0.4%). Under **naive EG** the screen over-discovers
and the cap matters:

| Policy (naive EG) | Median discoveries | Median selected | Median Sharpe | Median total return | Median cost paid |
| --- | ---: | ---: | ---: | ---: | ---: |
| Equal-weight all | 4.19 | 4.19 | -0.09 | -0.7% | 0.042 |
| `eg_p` top-1 | 4.19 | 1.00 | 0.99 | +4.0% | 0.054 |
| `score` top-1 | 4.19 | 1.00 | 0.99 | +3.7% | 0.054 |
| `half_life` top-1 | 4.19 | 1.00 | 0.89 | +3.3% | 0.050 |
| `eg_p` top-2 | 4.19 | 2.00 | 0.01 | +0.1% | 0.045 |

Reading: equal-weighting every naive discovery trades the false pairs and
pays for them (negative median Sharpe). Keeping only the strongest EG p (or
the composite score) flips the book to a positive median Sharpe on this
synthetic mix; top-2 already dilutes most of the gain. Ranking is **not** a
substitute for FDR control — on pure noise, BH (with or without a score cap)
stays flat (median selected 0, cost 0), which is the right answer.

OU time-stop on the BH re-screen book (planted HL = 5, `k = 3`, 10 seeds):

| Time-stop | Median Sharpe | Median total return | Median trades | Median cost paid |
| --- | ---: | ---: | ---: | ---: |
| Off | 0.51 | +2.2% | 10.5 | 0.028 |
| On (3 × HL) | 0.31 | +0.9% | 12.5 | 0.035 |

Reading: the time-stop **hurts** here. Mean-reversion that would have paid
gets cut early, turnover rises, and net Sharpe falls. It is a risk control,
not an edge, on this generator.

Nested vs fixed Kalman `q_beta` across drift speeds (12 seeds, 8 blocks,
HL = 5), net of costs:

| Scenario | Median Sharpe, fixed `1e-6` | Median Sharpe, nested | Nested wins | Median return, fixed / nested |
| --- | ---: | ---: | ---: | ---: |
| Constant beta | -0.14 | -0.02 | 6/12 | -0.2% / -0.0% |
| Slow drift 1.0 → 1.3 | -0.10 | -0.38 | 1/12 | -0.5% / -1.2% |
| Medium drift 1.0 → 1.5 | -0.97 | -0.85 | 7/12 | -4.8% / -4.9% |
| Fast drift 1.0 → 2.5 | -1.59 | -1.07 | 11/12 | -13.7% / -8.4% |

Reading: nested tuning still helps most when drift is fast (same qualitative
story as Oct 9). On a *slow* drift it **overfits** the noisy inner Sharpe and
loses to the fixed default (1/12 wins). Medium drift is a wash after costs;
every drifting book still loses money. A 3 × HL time-stop on the single-pair
OLS book under fast drift does not rescue it (median Sharpe -1.39 → -1.42).

### What the tests check

- Rank: formation residual recovers planted HL; scores outside the HL band are
  `-inf`; `select_top` by `eg_p` / `score` orders and caps correctly.
- Synth: per-pair half-life sequences plant a recoverable fast/slow mix.
- Re-screen: `max_pairs` never exceeds discoveries; score-ranked causality
  (future breaks do not change earlier returns or selection counts); time-stop
  paths stay causal.
- Formation: time-stop off matches the legacy path; time-stop on is causal
  under a late break.

### Weaknesses

- Still synthetic only: no real-pair universe or bundled public tape.
- Under BH the top-1 cap is usually a no-op; ranking shines when the screen is
  permissive (naive), which is exactly when you should prefer BH instead.
- Composite score uses a fixed HL band and `-log p`; it is not a nested
  estimate of tradable Sharpe.
- OU time-stop reduced net Sharpe on the planted BH book; no adaptive multiple
  was tried.
- Slow beta drift makes nested `q_beta` tuning worse than the default — the
  inner score is too noisy for small misspecifications.
- Costs remain bps on gross notional; no borrow, no impact, closes only.
- `q_alpha` is still never tuned.

## Oct 20 slice: regularised nested tuning, joint q_alpha, borrow fee, formation-chosen time-stop

Oct 14 left four open items: nested `q_beta` tuning overfits on slow drift, `q_alpha` was never
tuned, costs had no borrow, and the fixed 3 × HL time-stop hurt with no adaptive multiple tried.
This slice adds one tool for each and measures it on the same generators and seeds. Reproduce with
`python scripts/run_oct20_experiments.py`. Still synthetic, seeded and offline. Every book is
out-of-sample (outer 252/63 walk-forward, every tune inside the formation window) and net of
10 bps per leg plus the Kalman re-hedge charge.

### Method

| Piece | What it does |
| --- | --- |
| `nested.tune_q` | Scores each candidate by the median of its inner-window net Sharpes, then selects with `best` (legacy, chosen q bit-identical to Oct 14), `one_se` (closest-to-default candidate within one standard error of the best median; SE of a median ≈ 1.2533·sd/√n) or `sign` (leave the default only if a candidate beats it in paired inner windows with one-sided sign-test p < 0.10 and a positive median gain). Optional joint `(q_beta, q_alpha)` grid |
| `nested_kalman_backtest(selection=, q_alpha_grid=)` | Uses the rule per outer window and records the chosen `q_alpha` and the fraction of windows that kept the default `q_beta` |
| `borrow_bps` (formation, re-screen, nested) | Short-leg stock-borrow fee, annualised, accrued per held bar on the short leg's notional (`|β|x` long spread, `y` short spread) as a fraction of lagged gross notional. Default 0 keeps every earlier table |
| `choose_time_stop_multiple` / `time_stop_multiple="auto"` | Per window, replays the formation residual's own z rule with k ∈ {2, 3, 5, none} net of costs and keeps the best net Sharpe (ties to the larger k); formation bars only |

### Results

Nested selection rules across drift speeds (12 seeds, same seeds as Oct 14, HL = 5, 8 blocks),
median Sharpe net of costs, wins vs the fixed default `q_beta = 1e-6`:

| Scenario | Fixed `1e-6` | Nested `best` (Oct 14 rule) | Nested `one_se` | Nested `sign` | Windows on default q (best / one_se / sign) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant beta | -0.14 | **-0.02** (6/12) | -0.14 (2/12) | -0.12 (2/12) | 81% / 100% / 100% |
| Slow drift 1.0 → 1.3 | **-0.10** | -0.38 (1/12) | -0.20 (2/12) | -0.26 (1/12) | 63% / 94% / 100% |
| Medium drift 1.0 → 1.5 | -0.97 | -0.85 (7/12) | **-0.77** (5/12) | -0.87 (4/12) | 50% / 81% / 88% |
| Fast drift 1.0 → 2.5 | -1.59 | **-1.07** (11/12) | -1.17 (10/12) | -1.12 (10/12) | 25% / 44% / 56% |

Reading: regularising the inner choice does what it is built for, and no more. On slow drift
`one_se` halves the overfit damage (-0.38 → -0.20) and is best on medium drift, but it still loses
to simply not tuning on slow drift (-0.20 vs -0.10). On constant beta it gives back the small gain
the unregularised search found, and on fast drift it gives back about 0.1 of Sharpe. The sign test
sits between the two. No rule wins every regime, and **every drifting book still loses money after
costs**. Tuning `q_alpha` jointly on {1e-6, 1e-5, 1e-4, 1e-3} changes almost nothing: the one-SE
book is identical in every regime, and `best` gets slightly worse on medium drift (-0.85 → -0.89).
`q_alpha` is not where the drift loss comes from.

Borrow-fee sensitivity (10 seeds; BH re-screen of 3 planted + 10 noise assets, and one known
pair with static OLS, HL = 5):

| Borrow (bps / yr) | BH re-screen median Sharpe | return | borrow paid | Single pair median Sharpe | return |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.29 | +0.65% | 0.0000 | 0.74 | +1.57% |
| 25 | 0.27 | +0.62% | 0.0004 | 0.72 | +1.52% |
| 100 | 0.24 | +0.52% | 0.0016 | 0.66 | +1.39% |
| 300 | 0.16 | +0.32% | 0.0048 | 0.49 | +1.02% |

Reading: easy-to-borrow rates (25 bps) cost little next to the 10 bps/leg trade costs (0.027 paid
on the BH book), but a hard-to-borrow 300 bps cuts the BH book's median Sharpe by about 45%. The
fee scales with time in the trade, so slower spreads pay more of it.

OU time-stop, single pair, static OLS (12 seeds):

| Scenario | Off | Fixed 3 × HL | Auto (formation-chosen k) | Auto chose "no stop" |
| --- | ---: | ---: | ---: | ---: |
| Constant beta | 0.43 | 0.02 | 0.43 (beats off on 0/12 seeds) | 95% of windows |
| Fast drift 1.0 → 2.5 | -1.39 | -1.42 | -1.39 (identical to off) | 100% of windows |

Reading: on these generators the formation replay almost always picks "no stop", so `auto`
avoids the fixed stop's damage (0.43 → 0.02 on constant beta) but adds nothing over leaving the
stop off. It is a guard against a bad fixed multiple, not an edge.

### What the tests check

- Borrow: hand-computed 4-bar fee with the short leg following the sign; zero borrow equals the
  legacy book in formation, re-screen and nested; monotone in the rate; positions and trade counts
  unchanged; fee only on held bars; negative rates rejected.
- Selection: sign-test p-values; `best` tie-break to the default; `one_se` keeps the default inside
  the noise band and leaves it for a large clean edge; `sign` needs consistent paired wins and the
  default in the grid; joint grid covers every pair; new rules stay causal under a late break; the
  default rule is the legacy book.
- Auto time-stop: chosen k is a candidate, deterministic, recorded per window, causal under a late
  break; fixed-k path unchanged.

### Weaknesses

- Still synthetic only: no real-pair universe or bundled public tape.
- No inner selection rule wins across regimes; a regime-aware choice (e.g. drift detection on the
  formation window) was not tried, and choosing among rules would need its own nested layer.
- The one-SE band uses the best candidate's window spread only; the sign test ignores magnitude.
- Borrow is a flat annual rate: no recall, no locate failure, no rate that rises with crowding.
- The auto time-stop is scored in-sample on the formation window; on these generators it nearly
  always picks no stop, so it was not tested where a stop should help (e.g. a planted break).
- Costs otherwise remain bps on gross notional; no impact, closes only.

## Oct 29 slice: stops on a pair that breaks

Oct 20 left the auto time-stop untested "where a stop should help (e.g. a planted break)". This
slice plants one and compares the time stops with a new adverse-z stop-loss. Reproduce with
`python scripts/run_oct29_experiments.py` (synthetic, seeded, offline, ~8 s). Static OLS book,
252/63 walk-forward, every traded bar out-of-sample, net of 10 bps per leg. The stop levels
{3, 4} and 3 × HL were fixed before the first run, and nothing is tuned on these 12 new seeds
(900–911).

### Method

| Piece | What it does |
| --- | --- |
| `synth.make_broken_pair` | `make_ou_pair` (HL = 5) whose cointegration breaks at a chosen bar: `random_walk` (from the break on, the spread is a driftless random walk with the OU innovation scale) or `level_shift` (the OU re-centres `shift_sigmas` σ away). The pre-break path, x leg and hedge are identical across kinds, so books are compared on common random numbers |
| `mean_reversion_positions(z_stop=)` | Flattens a held position when z moves against it beyond `z_stop` (long at z < −z_stop, short at z > z_stop) and blocks that side until \|z\| < z_enter, like the time stop. Off by default; must exceed z_enter |
| `formation_trading_backtest(z_stop=)` | Applies it on the trading-block z (formation mean/std) and records `z_stops` per window |

Break at bar 756 of 1,260, so trading years 1–2 are clean and years 3–4 are post-break.

### Results (12 seeds, medians; wins = seeds where the book's Sharpe beats `off`)

| Scenario | Book | Sharpe | wins | post-break return | worst 63-bar window | max DD | stops / path |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No break | off | **0.58** | – | +1.5% | −0.3% | −1.0% | – |
| | time stop 3×HL | 0.25 | 0/12 | +0.5% | −0.5% | −1.5% | – |
| | time stop auto | 0.58 | 0/12 | +1.5% | −0.3% | −1.0% | – |
| | z stop 3 | 0.06 | 0/12 | +0.3% | −1.0% | −2.1% | 4.3 |
| | z stop 4 | 0.51 | 0/12 | +1.5% | −0.3% | −1.2% | 0.4 |
| Random-walk break | off | **−0.08** | – | −2.7% | −2.0% | −4.1% | – |
| | time stop 3×HL | −0.32 | 1/12 | −1.7% | −1.9% | −4.0% | – |
| | time stop auto | −0.08 | 0/12 | −2.7% | −2.0% | −4.1% | – |
| | z stop 3 | −0.44 | 1/12 | −2.6% | −1.3% | −4.0% | 6.9 |
| | z stop 4 | −0.08 | **7/12** | −1.7% | **−1.4%** | **−3.4%** | 2.7 |
| | z stop 4 + 3×HL | −0.27 | 5/12 | −1.6% | −1.4% | −3.6% | 1.8 |
| 4σ level shift | off | **0.45** | – | +1.3% | −0.7% | −1.8% | – |
| | time stop 3×HL | 0.17 | 1/12 | +0.3% | −0.9% | −2.5% | – |
| | time stop auto | 0.45 | 1/12 | +1.3% | −0.7% | −1.8% | – |
| | z stop 3 | −0.16 | 0/12 | −0.7% | −1.2% | −2.7% | 5.3 |
| | z stop 4 | 0.31 | 4/12 | +0.9% | −0.8% | −2.1% | 1.6 |

Reading:

- **When the pair really dies (random walk), z stop 4 is the only book that helps on most seeds.**
  It wins on 7 of 12 seeds, cuts the median post-break loss from −2.7% to −1.7% and the worst
  window from −2.0% to −1.4%, and the median Sharpe does not move (−0.08 → −0.08). It does not
  make the broken pair profitable. Every book still loses money after the break.
- **It costs Sharpe when nothing breaks.** With no break, z stop 4 loses on all 12 seeds
  (0.58 → 0.51), and z stop 3 gives up almost the whole edge (0.06), because a healthy OU often
  overshoots 3σ before it reverts. The stop is insurance, and this is its premium.
- **A level shift is mostly absorbed by re-formation.** Each 252-bar formation window re-fits the
  mean, so a year after the shift the book is trading the new level. `off` keeps a 0.45 Sharpe
  and every stop does worse on median.
- **The auto time-stop still adds nothing.** It replays the formation window, and before the break
  that window is clean, so it picks "no stop" and matches `off` almost exactly in all three
  scenarios. The fixed 3×HL stop hurts everywhere, as it did on Oct 20.

### What the tests check

- Generator: `none` equals `make_ou_pair`; the pre-break path and x leg are shared across kinds;
  the level shift is exactly the planted amount; ADF rejects the pre-break spread on 10/10 seeds
  and the post-break random walk on at most 3/10.
- Stop rule: hand paths for long and short stops, same-side blocking and re-entry, favourable
  moves never stop, composition with `max_hold`, legacy identity when off, validation.
- Walk-forward: off is bit-identical for OLS and Kalman; causal under a late break (returns and
  positions identical before it); stops concentrate after a planted shift.
- The reading above at reduced scale (4 seeds): `test_oct29_claims.py`.

### Weaknesses

- Still synthetic. The break is planted in the same OU family the book assumes, and only two
  shapes were tried.
- The stop level is fixed, not chosen. A formation-window choice (like the auto time-stop) would
  pick "no stop" for the same reason the auto time-stop does, because the formation window
  before a break is clean.
- The real remedy for a dead pair is to stop trading it. That means a post-break re-test
  (re-screen with a stricter gate, or a CUSUM on the trading-block z), which was not tried here.
- Static OLS only. The Kalman hedge adapts to drift and may hide or mimic a break.

## Nov 3 slice: re-testing a pair after it breaks

Oct 29 ended with "the real remedy for a dead pair is to stop trading it", untried. This slice tries two
re-tests that read only past bars: a **CUSUM halt** inside the trading block and an **Engle-Granger gate**
on the formation window before it. Reproduce with `python scripts/run_nov03_experiments.py` (~50 s) and
`python scripts/run_nov03_calibration.py` (~2 min); synthetic, seeded, offline. Static OLS book, 252/63
walk-forward, every traded bar out-of-sample, net of 10 bps per leg. CUSUM `k = 0.5, h = 5`, gate levels
{0.01, 0.05}, z stop 4 and the 20 seeds (940-959) were fixed before the first run. `k`, `h` were chosen on
the **no-break** false-alarm rate (calibration seeds 1000-1059), not on any break outcome.

### Method

| Piece | What it does |
| --- | --- |
| `breakwatch.cusum_alarm` | Two-sided Page CUSUM on the block z-score divided by `sqrt((1+rho)/(1-rho))` (long-run std of an AR(1) sum, `rho` from the formation OU fit), so the sum is a unit-variance walk. Alarm at the first bar with `max(S+, S-) > h` |
| `formation_trading_backtest(cusum_halt=True)` | Flat from the alarm bar to the block end; the next block starts fresh. Kalman innovations use `rho = 0` |
| `formation_trading_backtest(gate_p=)` | Engle-Granger (y on x) on the formation window; the whole block stays flat when `p > gate_p`. Records `eg_p`, `gated` |

The break is planted on bar 756 (first bar of a trading block, clean formation window) or on bar 786
(30 bars into one). Books are compared on common random numbers.

### Calibration on healthy pairs (60 seeds x 16 blocks per half-life)

| Half-life (bars) | CUSUM k=0.25 | **CUSUM k=0.5** | CUSUM k=1.0 | EG gate p<0.01 gates | EG gate p<0.05 gates |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 31.5% | **5.9%** | 0.2% | 3.8% | 1.5% |
| 5 | 26.4% | **4.1%** | 0.3% | 20.1% | 5.1% |
| 10 | 21.9% | **4.5%** | 0.6% | 74.6% | 44.3% |
| 20 | 21.0% | **4.9%** | 0.7% | 91.9% | 77.0% |
| 40 | - | - | - | 96.8% | 87.0% |

(CUSUM columns: share of healthy blocks with an alarm at h = 5. Gate columns: share of healthy formation
windows that fail the gate.) The long-run-variance scaling makes the CUSUM false-alarm rate nearly
independent of the half-life. The Engle-Granger gate is not: with 252 bars it has little power on a slow
spread, so it starves a healthy slow pair.

### Results (20 seeds, half-life 5, break on the first bar of a block; Sharpe medians, wins/losses = paired seeds vs `off`)

| Scenario | Book | Sharpe | wins / losses (sign p) | post-break return | max DD | detected (median delay, bars) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| No break | off | **0.52** | - | +1.3% | -1.0% | - |
| | z stop 4 | 0.34 | 0 / 8 (0.008) | +1.0% | -1.2% | - |
| | CUSUM halt | 0.44 | 1 / 11 (0.006) | +1.2% | -1.1% | 8 false halts after bar 756 |
| | EG gate 0.01 | 0.50 | 5 / 9 (0.42) | +1.3% | -1.0% | 22% of blocks gated |
| | EG gate 0.05 | 0.52 | 2 / 3 (1.0) | +1.3% | -1.0% | 6% gated |
| Random-walk break | off | **-0.35** | - | -3.2% | -4.3% | - |
| | z stop 4 | -0.29 | 4 / 16 (0.012) | -3.2% | -4.9% | - |
| | CUSUM halt | -0.17 | 10 / 8 (0.82) | -2.0% | -4.5% | 19/20 (31) |
| | EG gate 0.01 | **0.06** | **15 / 5 (0.041)** | **-0.6%** | **-1.3%** | gated, not alarmed |
| | EG gate 0.05 | -0.03 | 14 / 6 (0.12) | -1.5% | -2.2% | - |
| | CUSUM + gate 0.05 | -0.01 | 14 / 6 (0.12) | -0.9% | -1.6% | 17/20 (26) |
| 4-sigma level shift | off | **0.28** | - | +0.5% | -1.8% | - |
| | z stop 4 | 0.09 | 5 / 15 (0.041) | -0.2% | -2.1% | - |
| | CUSUM halt | 0.17 | 9 / 11 (0.82) | +0.3% | -1.6% | 20/20 (6.5) |
| | EG gate 0.01 | 0.28 | 11 / 9 (0.82) | +0.2% | -1.3% | - |

With the break 30 bars into a block (formation window contaminated for four blocks) the gate's advantage
is smaller and no longer significant: random-walk break Sharpe -0.16 (off) vs 0.11 (gate 0.01), 12 wins /
8 losses (p = 0.50); level shift 0.16 vs 0.20, 14 / 6 (p = 0.12).

Reading:

- **The formation-window gate is the only re-test that pays on a dead pair, and only for a fast pair.**
  With the break on a block boundary it turns the median Sharpe from -0.35 to +0.06, cuts the post-break
  loss from -3.2% to -0.6% and the max drawdown from -4.3% to -1.3%, and wins 15 of 20 seeds (sign p = 0.041,
  one of many paired comparisons in this table with no multiplicity correction, so read it as suggestive). Cost paid halves because the book is flat
  91% of the post-break bars. A new generator seed set reproduces the direction of Oct 29 (a stop is not
  enough) but not its levels: `off` is -0.35 here vs -0.08 there, so medians over 12-20 seeds move a lot.
- **Its premium is large for anything slower.** It gates 20% of healthy half-life-5 blocks (the no-break
  Sharpe moves 0.52 to 0.50, 5 wins / 9 losses, not significant) but 75% at half-life 10 and 92% at half-life
  20: there it is a rule against trading slow pairs, not a break detector. p < 0.05 gates 6% at half-life 5
  and 44% at half-life 10 but helps less (-0.35 to -0.03).
- **The CUSUM is a fast alarm that does not pay.** It catches a 4-sigma level shift in a median of 6.5 bars
  (20/20 seeds) and a random-walk break in 31 bars (19/20), but its Sharpe is not significantly better on a
  dead pair (10 / 8), is worse on a level shift (0.28 to 0.17, which re-formation absorbs anyway), and its
  4% per-block false-alarm rate costs a healthy pair 0.08 Sharpe (loses 11 of 12 paired seeds, p = 0.006).
  Stacking it with the gate does not beat the gate alone (-0.01 vs 0.06).
- **The Oct 29 z stop is the worst book here.** On a healthy pair it loses on 8 of 8 paired seeds and it
  loses to `off` on both break types (4 / 16 and 5 / 15). Treat Oct 29's 7/12 random-walk win as a
  12-seed result that did not replicate on 20 new seeds.

### What the tests check

- CUSUM: hand-computed path, the `rho` scaling is exactly an input rescaling, alarms on a sustained shift
  (either sign) and not on noise, the alarm cannot depend on later bars, NaN carries state, validation.
- Walk-forward: off is bit-identical for OLS and Kalman; the book is flat from `halt_bar`; halts concentrate
  after a planted shift; causal under a late break; a halt never adds trades; a gated block is flat, earns
  nothing and pays nothing; a looser gate never gates more; gate and CUSUM compose.
- Calibration: the default false-alarm rate is < 12% at half-lives 3 and 20, `k` is what controls it, and
  the gate gates > 50% of healthy half-life-20 windows against < 15% at half-life 3.
- The reading above at reduced scale (8 seeds): `test_nov03_claims.py`.

### Weaknesses

- Still synthetic, one pair at a time, half-life 5 only in the break experiment, two break shapes, and 20
  seeds, so most paired comparisons are not significant.
- The gate needs a fast spread; the half-life-10+ premium makes it unusable unless the test is given more
  bars or the gate is conditioned on the pair's own half-life.
- A mid-window break contaminates the formation mean, std and `rho` (the CUSUM was silent on a break placed
  inside a formation window in the first test run), so both re-tests are weakest exactly when a break is
  most likely to be noticed late.
- The Kalman hedge was only checked for plumbing (`rho = 0`), not evaluated.
- The CUSUM drift allowance `k` and level `h` are one null-calibrated pair; a joint calibration over trade
  duration or an exit-by-block rule instead of "flat to block end" was not tried.

## Nov 8 slice: a gate calibrated to the pair's own half-life

Nov 3 left the Engle-Granger gate "unusable unless the test is given more bars or the gate is conditioned
on the pair's own half-life": with 252 formation bars a fixed `p < 0.01` keeps a healthy half-life-10 pair
flat in 75% of blocks. This slice conditions the gate on the half-life and runs the break experiment at
half-lives 5, 10 and 20 (Nov 3 tried 5 only). Reproduce with `python scripts/run_nov08_calibration.py`
(~6 min) and `python scripts/run_nov08_experiments.py` (~6 min); synthetic, seeded, offline. Static OLS
book, 252/63 walk-forward, every traded bar out-of-sample, net of 10 bps per leg. Books, quantiles
{0.95, 0.90}, the 20 seeds (1200-1219) and both break bars were fixed before the first run.

### Method

| Piece | What it does |
| --- | --- |
| `gatecal.calibrated_gate_level(hl, n, quantile)` | Simulates 400 healthy pairs (`make_ou_pair`, own seeds 20000+) with half-life `hl` on `n` bars and returns the `quantile` of their Engle-Granger p-values. A window above that level is worse than 95% (or 90%) of healthy windows for that half-life. Cached on a 5% log grid; an undefined half-life returns 1.0 (never gates) |
| `formation_trading_backtest(gate_quantile=, gate_ref_half_life=)` | Gates the block when the formation EG p exceeds that level. The reference half-life is given, or estimated on the **first** formation window (the half-life the pair was picked with) and frozen, so a later break cannot move it. Records `gate_level`, `gate_ref_half_life`. Off by default, exclusive with `gate_p` |
| `run_nov08_experiments.summarise` | Paired sign tests vs `off` and vs the fixed 0.01 gate, plus a Holm adjustment over every comparison in the table (Nov 3 had none) |

Level at 252 bars, q0.95: 0.001 (HL 3), 0.027 (HL 5), 0.29 (HL 10), 0.67 (HL 20), 0.86 (HL 40).

### Premium and power (healthy seeds 1000-1059, dead seeds 1100-1159; share of formation windows gated)

| Half-life | Fixed 0.01: healthy / dead | q0.95 planted HL: healthy / dead | q0.95 estimated HL: healthy / dead | Median estimated HL |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 4% / 98% | 10% / 99% | 14% / 100% | 2.6 |
| 5 | 20% / 98% | 9% / 96% | 22% / 95% | 4.1 |
| 10 | 75% / 98% | 6% / 68% | 30% / 75% | 6.7 |
| 20 | 92% / 98% | 4% / 30% | 32% / 55% | 10.2 |
| 40 | 97% / 98% | 3% / 13% | 36% / 40% | 13.1 |

("Dead" = the spread is a random walk for the whole path.) The calibration does what it says on the
premium: with the true half-life the gate keeps 3-10% of healthy windows flat at every speed. But it pays
for it in power, and the slower the pair the more it pays: a dead window has a roughly flat p-value, so a
level of 0.67 catches only 30% of them. The level cannot invent information the 252-bar test does not have.
In practice the reference is estimated, and the AR(1) half-life of a 252-bar OLS residual is biased fast
(median 10.2 for a planted 20), so the estimated-reference gate sits between the two.

### Results (20 seeds, Sharpe medians net of costs; wins / losses = paired seeds; p = sign test, Holm-adjusted in brackets)

| Half-life, scenario | off | Fixed 0.01 | q0.95 estimated | q0.95 planted | Healthy blocks gated (fixed / q0.95 est.) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5, no break | **0.70** | 0.60 | 0.68 (vs fixed 7/6) | 0.68 (vs fixed 11/0, p 0.001 [0.055]) | 18% / 21% |
| 5, random walk (bar 756) | -0.31 | 0.07 | 0.12 (vs fixed 10/3, p 0.09) | **0.18** | |
| 5, random walk (bar 786) | -0.23 | 0.15 | **0.33** (vs fixed 10/2, p 0.039 [1.0]) | 0.21 | |
| 10, no break | **0.14** | -0.01 | 0.11 (vs fixed 12/7, p 0.36) | 0.09 | 73% / 21% |
| 10, random walk (bar 756) | -0.60 | **-0.07** | -0.30 (vs fixed 7/12) | -0.39 (vs fixed 3/17, p 0.003 [0.13]) | |
| 10, random walk (bar 786) | -0.44 | **-0.05** | -0.15 (vs fixed 8/11) | -0.30 | |
| 20, no break | -0.41 | **0.00** | -0.37 (vs fixed 3/16, p 0.004 [0.20]) | -0.47 | 94% / 27% |
| 20, random walk (bar 756) | -0.85 | **0.00** | -0.65 (vs fixed 2/17, p 0.001 [0.044]) | -0.79 | |
| 20, random walk (bar 786) | -0.84 | **0.00** | -0.45 (vs fixed 1/18, p < 0.001 [0.005]) | -0.75 | |

4-sigma level shifts follow the same pattern (HL 5: all books 0.33-0.49; HL 20: fixed 0.00 vs calibrated
-0.30 to -0.34, calibrated loses 17-19 of 20 paired seeds). Full table: `run_nov08_experiments.py`.

Reading:

- **The calibrated gate stops starving healthy slow pairs, and that does not pay on this book.** At half-life
  10 it trades 79% of healthy blocks instead of 27% and keeps more of the healthy Sharpe (0.11 vs -0.01 for
  the fixed gate, 12 / 7, not significant), but on a dead half-life-10 pair it loses to the fixed gate on
  median (-0.30 vs -0.07), because it misses a quarter of the dead windows.
- **At half-life 20 the "premium" was nearly free, because the healthy pair loses money anyway.** Ungated, a
  healthy half-life-20 pair has a median Sharpe of -0.41 after costs: with z 2 / 0.5 and blocks forced flat
  every 63 bars, a slow spread rarely reverts inside a block. The fixed gate's 94% gating is then the right
  answer for the wrong reason, and every calibrated book loses to it (Holm p from < 0.001 to 0.20 depending on
  scenario). This is the most important result of the day: the slow-pair problem is the trading rule and
  block length, not only the test's power.
- **At half-life 5 the calibrated gate is roughly a wash with the fixed one.** The planted-reference gate
  keeps the healthy Sharpe better than the fixed gate (11 / 0, Holm 0.055) and the estimated one cuts a
  mid-block dead pair's loss more (0.33 vs 0.15, 10 / 2, p 0.039 uncorrected, Holm 1.0). Neither survives
  the multiplicity correction. The estimated reference (median 4.1 for planted 5) sets a level of 0.005,
  stricter than the fixed 0.01.
- **Ships off.** `gate_quantile` is not a clear out-of-sample win anywhere after the Holm correction and is a
  clear loss on slow pairs. The fixed `gate_p` (also off by default) is unchanged.

### What the tests check

- Level: rises with the half-life, reproducible, monotone in the quantile, equal to the EG p of the seeded
  pairs, gates 3-20% of fresh healthy windows at q0.90, never gates on an undefined reference, validation.
- Walk-forward: off is the legacy book; the fixed gate records its level; the reference is the first
  formation window's half-life and frozen; an explicit reference overrides it; gated blocks are flat and
  cost-free; a slow healthy pair is gated far less than by the fixed gate; causal under a late break;
  exclusive with `gate_p`.
- Calibration at reduced scale (6 seeds, HL 20): premium < 20% vs > 70%, power < 60% vs > 90%, estimated
  reference biased fast: `test_nov08_calibration.py`.
- The reading above at reduced scale (8 seeds, HL 10 and 20, aligned break): `test_nov08_claims.py`.

### Weaknesses

- Still synthetic, one pair at a time, two break shapes, 20 seeds per cell; after the Holm correction only
  the large half-life-20 differences are significant.
- A healthy half-life-20 pair loses money on this book (z 2 / 0.5, 63-bar blocks, forced flat). Before any
  gate can help a slow pair, the trading rule needs a longer block or no forced block-end exit, and that
  was not tried.
- The first-window half-life estimate is biased fast (about half the planted value at 20); a
  median-unbiased reference was not tried, and the planted-reference results suggest it would gate less
  and catch fewer breaks.
- The gate is still a 252-bar test; a longer look-back for the test only (more power on slow spreads, slower
  to see a break) was not tried.
- The Kalman hedge and the CUSUM halt were not re-run at slower half-lives.

## Dec 15 slice: a powered 60-seed replication puts the universe book's per-block entry level ahead in both rows, so it ships ON

Dec 6 (one frozen 10 bps) and Dec 14 (per-seed random cost) both failed H1 for `z_enter="auto"` in
`universe_formation_backtest`, and both times half-life 3 went auto's way. Dec 14's power reading said why: with
Holm over 3 rows a row needs 16 of 20 wins, which a true 75% win rate reaches less than half the time. Its next step
was a pre-registered run of about 60 seeds on the rows where the screen finds pairs. This slice is that run, sized
before it ran with a new module, `statarb.power` (paired two-sided sign-test wins needed, power with ties, seeds for a
target power; it reproduces Dec 14's hand calculation).

Book: Dec 14's (BH screen, OLS hedge, equal weight over all discoveries, 252-bar formation, 63-bar blocks, flat at
block end, no execution delay) on `make_planted_universe` (8 noise assets plus 2 planted pairs, N 1260). Each seed
draws one per-leg cost, log-uniform on [5, 20] bps, from a new stream (`COST_SEED` 1515); the draws on the 60 fresh
seeds (2500-2559) run from 5.08 to 19.67 bps, median 9.80. Rows: half-lives 3 and 5 only. Half-life 8 is dropped
because on Dec 14's seeds the screen kept 0.16 pairs per block there (1.79 and 0.72 at half-lives 3 and 5), so that
row is decided by discovery, not by the entry level. Report-only arm `auto@10` as on Dec 14.
`python scripts/run_dec15_experiments.py` (~5 min on 6 processes); `results/dec15_powered.csv`. The protocol commit
(rules, sizing, dev seeds, written expectation) was pushed before the first evaluation run.

Sizing (written before any seed ran): with Holm over 2 rows a row passes with 40 of 60 wins. Power at a true win
rate of 0.60 / 0.65 / 0.70 / 0.75 is 0.179 / 0.452 / 0.762 / 0.946 (at 20 seeds 0.051 / 0.118 / 0.238 / 0.415).

Rules fixed before the run (Holm over the 2 paired sign tests, ties dropped): **H1** in >= 1 row auto beats fixed
2.0 on median net Sharpe with Holm p < 0.05; **H2** in no row is auto worse with Holm p < 0.05 and a median more than
0.10 below; **H3** pooled over both rows, the median paired difference in total net return is >= 0. Ships ON only
if all three pass. Expectation written before the run: H1 passes at half-life 3, half-life 5 near a coin flip, H2
and H3 pass, ships ON, with about a one-in-three chance that H1 misses again. **H1, H2 and H3 pass, so it ships ON:
the universe book now defaults to `z_enter=None`, which is `"auto"` with the OLS hedge and fixed 2.0 with a Kalman
hedge.** The expectation held on the verdict; half-life 5 also passed, which the expectation did not predict.

### Rows (drawn cost per seed; median net Sharpe; auto better / worse than fixed 2.0)

| half-life | fixed 2.0 | auto | auto better / worse | sign p | Holm p |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1.700 | 1.829 | 42 / 18 | 0.003 | 0.005 |
| 5 | 0.501 | 0.581 | 39 / 20 | 0.018 | 0.018 |

- **H1 passes** in both rows, **H2 passes** (no row worse), **H3 passes**: the pooled median paired total-net-return
  difference is +0.0102.
- Earlier scripts and the screen / borrow / `choice_bps` tests now pin `z_enter=Z_ENTER`, so every committed number
  from Oct 9 to Dec 14 reproduces unchanged.

### Post-hoc readings (decide nothing; written after the verdicts)

`python scripts/run_dec15_experiments.py --posthoc` (seconds); `results/dec15_buckets.csv`,
`results/dec15_misestimate.csv`, `results/dec15_effect.csv`, `results/dec15_pooled_dec14.csv`.

| half-life | drawn cost (bps) | seeds | auto better / worse | median paired diff | auto median level |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | 5-8 | 24 | 17 / 7 | +0.114 | 1.67 |
| 3 | 8-12.5 | 17 | 10 / 7 | +0.026 | 2.05 |
| 3 | 12.5-20 | 19 | 15 / 4 | +0.263 | 2.36 |
| 5 | 5-8 | 24 | 13 / 10 | +0.058 | 1.76 |
| 5 | 8-12.5 | 17 | 12 / 5 | +0.077 | 2.14 |
| 5 | 12.5-20 | 19 | 14 / 5 | +0.107 | 2.47 |

- Auto is ahead in every cost bucket, and its level rises with the drawn cost. The edge is smallest around 10 bps,
  where fixed 2.0 is already close to the formation choice (Dec 6's observation).
- **Knowing the cost is where the edge comes from on these seeds.** `auto@10` (level picked at an assumed 10 bps,
  pays the drawn cost) is level with fixed 2.0 (Holm p 1.000 in both rows), while auto beats `auto@10` 45 / 12 at
  half-life 3 (Holm p < 0.001). Dec 14's 20 seeds had not shown this.
- Effect size: observed win rates 0.700 and 0.661, inside the range the run was sized for. Median paired Sharpe
  difference +0.108 (seeded bootstrap 95% CI 0.038 to 0.242) at half-life 3 and +0.077 (0.025 to 0.143) at 5.
- At half-life 3 auto trades more (median 67 vs 50.5) and pays more cost (0.119 vs 0.101 of capital) but still nets
  more. Dec 14 + Dec 15 on the shared rows (80 seeds): 57 / 23 and 50 / 29.

### What the tests check

`test_power.py`: wins needed, power and seed counts, Dec 14's hand numbers, a simulation check with ties.
`test_dec15_protocol.py`: frozen design, sizing from `statarb.power`, the dropped row's justification, a new cost
stream, fresh seeds, one dev cell. `test_dec15_claims.py`: one cell reproduces, one cost per seed, verdicts recompute.
`test_dec15_posthoc.py`: bucket, misestimate, effect and pooled tables. `test_universe_auto_z_enter.py`: the default
is `"auto"` with OLS and fixed 2.0 with Kalman, tied to this verdict. `test_dec15_readme_numbers.py`: every number in
this section.

### Assumptions and limits

- Synthetic planted universes (8 noise assets, 2 planted pairs with one shared half-life), OLS hedge, BH screen,
  equal weight, no execution delay. Costs are explicit (spread + slippage per leg, drawn per seed) and every Sharpe
  is out of sample (formation-only choices, trading-block returns).
- Auto picks its level knowing the drawn cost. The post-hoc reading says that knowledge carries the edge, so a desk
  that cannot measure its own cost should not expect it (`choice_bps` models that case).
- The cost range and its log-uniform shape are choices, not measured desk costs; one draw per seed confounds cost
  and seed within a bucket.

### Weaknesses / next

- The gain is modest (+0.08 to +0.11 median Sharpe) and only shown on synthetic universes with planted OU pairs.
  It has not been checked on real prices.
- Half-life 8 (and slower) is still decided by discovery: the screen rarely finds those pairs on 252 formation bars.
- `auto` re-picks a level per pair and per block; with exec delay it was mixed on Dec 6, and this run has no delay.
- The universe book still has no carry across blocks, unlike the single-pair book. Next: carry in the universe book.

## Dec 14 slice: under a random cost per seed, the universe book's per-block entry level is ahead but not significantly, so it ships OFF again

Dec 6 tested `z_enter="auto"` in `universe_formation_backtest` at one frozen cost, 10 bps per leg, and its own
sweep showed that 10 bps is where fixed 2.0 already sits at the formation choice. Dec 6's weakness: a protocol that
draws the cost per seed from a range would test what auto is for. This slice is that protocol. It also adds
`choice_bps` to the universe book, so auto can pick its level under an assumed cost while the book pays the real
one (default None = the traded cost; every existing call is unchanged).

Book: Dec 6's (BH screen, OLS hedge, equal weight over all discoveries, 252-bar formation, 63-bar blocks, flat at
block end, no execution delay) on `make_planted_universe` (8 noise assets plus 2 planted pairs, N 1260). Each seed
draws one per-leg cost, log-uniform on [5, 20] bps (`COST_SEED` 1414), shared by every half-life and arm. The draws
on the 20 fresh seeds (2400-2419) run from 5.55 to 19.79 bps, median 9.72. Auto picks its level knowing the drawn
cost. Rows: half-lives 3 / 5 / 8. Report-only arm `auto@10`: the level is picked as if the cost were 10 bps, and
the book pays the drawn cost. `python scripts/run_dec14_experiments.py` (~2 min on 6 processes);
`results/dec14_random_cost.csv`. The protocol commit was pushed before the first evaluation run.

Rules fixed before the run (Dec 6's bar on the same 3 rows, Holm over the 3 paired sign tests): **H1** auto's
median Sharpe is above fixed 2.0 in >= 2 of 3 rows and better with Holm p < 0.05 in >= 1; **H2** in no row is auto
worse with Holm p < 0.05 and a median more than 0.10 below. Ships ON (the universe default becomes auto) only if
both pass. Expectation written before the run (dev seeds 7-9, all cheap draws, 6 wins / 1 loss): ahead in >= 2
rows, but H1 fails on significance because a Holm p < 0.05 needs about 16 of 20 at half-life 3 and Dec 6's sweep
implies about 14-15; H2 passes. **H1 fails and H2 passes, so it ships OFF. The universe book keeps fixed 2.0, and
`z_enter="auto"` stays an explicit opt-in there.** The expectation held.

### Rows (drawn cost per seed; median Sharpe; auto better / worse than fixed 2.0)

| half-life | fixed 2.0 | auto | auto better / worse | sign p | Holm p |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 1.793 | 1.898 | 15 / 5 | 0.041 | 0.124 |
| 5 | 0.764 | 0.779 | 11 / 9 | 0.824 | 1.000 |
| 8 | 0.000 | 0.000 | 8 / 6 | 0.791 | 1.000 |

- **H1 fails:** auto is ahead on median in 2 of 3 rows, but the best row (half-life 3, 15 / 5) has a raw sign p of
  0.041, which is 0.124 after Holm.
- **H2 passes:** no row is significantly worse.
- At half-life 3 auto trades more (median 64 trades vs 47.5) at a lower median level (1.84). At half-life 8 the
  screen finds the planted pairs in few blocks (median 0.12 selected per block), and 4 of 20 seeds are flat for
  the whole sample under fixed 2.0.

### Post-hoc readings (decide nothing; written after the verdicts)

`python scripts/run_dec14_experiments.py --posthoc` (seconds); `results/dec14_buckets.csv`,
`results/dec14_misestimate.csv`, `results/dec14_power.csv`.

| half-life | drawn cost (bps) | seeds | auto better / worse | median paired diff | auto median level |
| ---: | --- | ---: | ---: | ---: | ---: |
| 3 | 5-8 | 8 | 5 / 3 | +0.112 | 1.62 |
| 3 | 8-12.5 | 7 | 6 / 1 | +0.163 | 1.89 |
| 3 | 12.5-20 | 5 | 4 / 1 | +0.290 | 2.09 |

- At half-life 3 auto is ahead in every cost bucket, including the one around 10 bps, and its level rises with the
  drawn cost. So on these seeds the edge does not vanish near 10 bps as it did in Dec 6's sweep. Half-lives 5 and
  8 are mixed in every bucket.
- Misestimated cost: `auto@10` is 14 / 6 against fixed 2.0 at half-life 3 (median 1.890), and no row of auto vs
  `auto@10` has a Holm p below 0.43. Knowing the true cost adds little on these seeds; most of the gain at
  half-life 3 comes from choosing per pair and per block at all.
- Power: with Holm over 3 rows, a row needs 16 of 20 wins. A row whose true win rate is 75% (this run's half-life
  3 rate) gets there with probability 0.415; with 60 seeds the probability is 0.946. The design was underpowered
  for the effect it found.

### What the tests check

`test_universe_choice_bps.py`: None equals the traded cost, a cheaper assumed cost picks lower levels while the
book still pays its cost, ignored for a fixed level, bad values rejected. `test_dec14_protocol.py`: frozen design,
seeded log-uniform cost draw, fresh seeds, one dev cell reproduces. `test_dec14_claims.py`: one cell reproduces, one
cost per seed, verdicts recompute. `test_dec14_posthoc.py`: bucket, misestimate and power tables.
`test_universe_auto_z_enter.py`: the default tied to this verdict. `test_dec14_readme_numbers.py`: every number in
this section.

### Assumptions and limits

- Synthetic planted universes (8 noise assets, 2 planted pairs with one shared half-life), OLS hedge, BH screen,
  equal weight, no execution delay. Costs are explicit (spread + slippage per leg) and every Sharpe is out of sample
  (formation-only choices, trading-block returns).
- The cost range and its log-uniform shape are choices, not measured desk costs. One draw per seed means cost and
  seed are confounded within a bucket (5-8 seeds per bucket).
- 20 seeds: the power reading above says a 75% win rate is detected less than half the time.

### Weaknesses

- Two pre-registered tests (Dec 6, Dec 14) have now failed H1 in the universe book while passing H2, and both
  times half-life 3 went auto's way. A larger pre-registered run (about 60 seeds, from the power reading), limited
  to the rows where the screen finds pairs, would settle it. More seeds on the same rule are honest only if the
  next protocol fixes the count before it runs. Dec 15 ran it (60 seeds, sized first) and auto shipped ON; see that slice.
- Half-life 8 is decided mostly by discovery, not by the entry level (median 0.12 selected pairs per block).
- The universe book still has no carry across blocks, unlike the single-pair book.

## Dec 6 slice: the per-block entry level in the universe re-screen book is behind fixed 2.0 at 10 bps, so it ships OFF there

The Dec 2 and Dec 4 weaknesses both say `universe_formation_backtest` (screen the universe in every formation
window, trade the discoveries) still trades a fixed 2.0, while the single-pair OLS book has picked its entry level
per block since Dec 2. This slice adds `z_enter="auto"` to the universe book: each selected pair picks its level for
each block from {1.5, 2.0, 2.5, 3.0} with `choose_z_enter` on its own formation bars, net of the same costs. It
then tests that against fixed 2.0 under a protocol pushed before the first evaluation run.

Book: BH screen, OLS hedge, equal weight over all discoveries, 252-bar formation, 63-bar blocks, flat at block end,
on `make_planted_universe` (8 random-walk noise assets plus 2 planted pairs, N 1260). Fresh seeds 2300-2319.
Primary rows: half-lives 3 / 5 / 8 at 10 bps per leg. Cost rows: the same half-lives at 5 and 20 bps.
Half-lives 10 and 20 were dropped before the run because the BH screen over 66 candidate pairs finds nothing on
5 of 6 dev runs there, which would leave nothing to test.
`python scripts/run_dec06_experiments.py` (~4 min on 6 processes); `results/dec06_universe_auto_z.csv`.

Rules fixed before the run (the Dec 2 bar scaled to 3 primary rows; Holm within the 3 primary and, separately,
the 6 cost rows): **H1** auto's median Sharpe is above fixed 2.0 in >= 2 of 3 primary rows and better with Holm
p < 0.05 in >= 1; **H2** in none of the 9 rows is auto worse with Holm p < 0.05 and a median more than 0.10 below.
Ships ON (the universe default becomes auto) only if both pass. Expectation (dev seeds 4-6): H1 fails, H2 passes.
**H1 fails and H2 passes, so it ships OFF. The universe book keeps fixed 2.0, and `z_enter="auto"` is an explicit
opt-in there.** The expectation held.

### Primary rows (10 bps per leg; median Sharpe; auto better / worse than fixed 2.0)

| half-life | fixed 2.0 | auto | auto better / worse | Holm p |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 1.498 | 1.413 | 8 / 12 | 1.000 |
| 5 | 0.404 | 0.388 | 9 / 11 | 1.000 |
| 8 | 0.000 | 0.000 | 6 / 8 | 1.000 |

### Cost rows

| half-life | bps per leg | fixed 2.0 | auto | auto better / worse | Holm p |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 5 | 2.610 | 2.980 | 17 / 3 | 0.013 |
| 3 | 20 | -0.299 | 0.078 | 18 / 2 | 0.002 |
| 5 | 5 | 0.841 | 0.914 | 11 / 9 | 1.000 |
| 5 | 20 | -0.411 | -0.195 | 16 / 4 | 0.047 |
| 8 | 5 | 0.084 | 0.058 | 6 / 8 | 1.000 |
| 8 | 20 | -0.302 | -0.144 | 12 / 2 | 0.047 |

- **H1 fails:** auto is not ahead on median in any primary row, and no Holm p is below 1.0.
- **H2 passes:** no row is significantly and materially worse. Auto is significantly better in 4 of 6 cost rows,
  including every 20 bps row.

### Post-hoc readings (decide nothing; written after the verdicts)

`python scripts/run_dec06_experiments.py --posthoc` (~2 min); `results/dec06_band.csv`, `results/dec06_cost_sweep.csv`.
At half-life 3, auto's median band is 1.63 at 5 bps, 1.95 at 10 bps and 2.51 at 20 bps. It trades 85 times against
fixed 2.0's 50.5 at 5 bps, and 25 times at 20 bps. A finer cost sweep at half-life 3 on the same seeds:

| bps per leg | fixed 2.0 | auto | median paired diff | auto better / worse | auto median band |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 2.610 | 2.980 | +0.265 | 17 / 3 | 1.63 |
| 7.5 | 2.008 | 2.079 | +0.022 | 13 / 7 | 1.75 |
| 10 | 1.498 | 1.413 | -0.021 | 8 / 12 | 1.95 |
| 12.5 | 0.998 | 1.073 | +0.112 | 14 / 6 | 2.11 |
| 15 | 0.529 | 0.591 | +0.163 | 15 / 5 | 2.27 |
| 20 | -0.299 | 0.078 | +0.432 | 18 / 2 | 2.51 |

- The frozen 10 bps is the one cost in the sweep where fixed 2.0 already sits at the formation choice (median band
  1.95). There auto can only add choice noise, which is what it does. Away from 10 bps, auto is ahead at every cost.
- So, as on Dec 4, auto is a cost hedge: it pays when the true cost is unknown or far from 10 bps. The decision
  rule tested a single cost, and at that cost there is nothing to hedge. Choosing the decision cost after this
  reading would be fitting it, so the default does not change.
- At half-life 8 the book is flat for the whole sample on 5 of 20 seeds under both arms. In this design the screen
  is the bottleneck, not the entry level.
- One close late (`exec_delay=1`, added in this slice; 10 bps, same seeds; `results/dec06_delay.csv`): the delay
  costs fixed 2.0 more than anything the entry level moves. At half-life 3 the median Sharpe falls 1.498 -> 0.696
  (median paired change -0.725). Under the delay, auto vs fixed 2.0 is 12 / 8 at half-life 3 (0.758 vs 0.696),
  10 / 10 at 5 and 8 / 7 at 8, so there is no clear edge either way.

### What the tests check

`test_universe_auto_z_enter.py`: default unchanged, one-level grid equals the fixed book, levels from the grid,
causality, bad values, the default tied to this verdict, and `exec_delay` (0 is the old book, 1 shifts trading,
causal, validated). `test_dec06_protocol.py`: frozen design, fresh seeds, a dev
cell reproduces. `test_dec06_claims.py`: one cell reproduces, verdicts recompute, the cost-row pattern, the band
moving with cost. `test_dec06_posthoc.py`: band table, cost sweep and the one-close-late reading. `test_dec06_readme_numbers.py`: every number in
this section.

### Assumptions and limits

- Synthetic planted universes (8 noise assets, 2 planted pairs with one shared half-life), OLS hedge, BH screen,
  equal weight, no execution delay in the universe book. Costs are explicit (spread + slippage per leg) and every
  Sharpe is out of sample (formation-only choices, trading-block returns).
- 20 seeds per row, so a true 0.1 Sharpe gap is below what this design can detect.

### Weaknesses

- The decision uses one cost level. That level happens to be where fixed 2.0 is well tuned, so the test cannot
  reward a cost hedge. A protocol that draws the cost per seed from a range would test what auto is for.
- Slow planted pairs are rarely discovered on 252 formation bars, so half-lives above about 8 are untested in the
  universe book.
- `universe_formation_backtest` gained `exec_delay` in this slice (default 0, not part of the decision), but it still
  has no carry across blocks, unlike the single-pair book.

## Dec 4 slice: a static 2.5 entry level does not beat the shipped auto on fresh seeds, so it ships OFF

On Dec 2 a post-hoc reading on that slice's own evaluation seeds found one static 2.5 band beat the newly shipped
`z_enter="auto"` in every half-life row. A level read off the evaluation seeds cannot ship from them, so this slice
is its own pre-registered test: arms `auto` (the shipped OLS default), `z2.5` (the challenger) and `z2.0` (the
pre-Dec 2 book, a reference that decides nothing), on the Dec 2 book (OLS, carry on, 252-bar formation, 63-bar
blocks, stable pairs) with 20 seeds no earlier script used (2200-2219). Primary rows: half-lives 5 / 10 / 20 x
delays 0 / 1 at 10 bps per leg. Cost rows: the same half-lives at 5 and 20 bps per leg, delay 0.
`python scripts/run_dec04_experiments.py` (~60 s); `results/dec04_static_z_enter.csv`,
`results/dec04_block_choices.csv`. The protocol commit was pushed before the first evaluation run.

Rules fixed before the run (the same bar auto cleared on Dec 2; Holm within the 6 primary and, separately, the 6
cost rows): **H1** z2.5's median Sharpe is above auto in >= 4 of 6 primary rows and better with Holm p < 0.05 in
>= 2; **H2** in none of the 12 rows is z2.5 worse with Holm p < 0.05 and a median more than 0.10 below auto. Ships
ON (the OLS default becomes 2.5) only if both pass. Expectation (dev seeds 4-6: 13 wins / 5 losses on primary
rows, 0 / 9 at 20 bps): H1 passes, H2 fails. **H1 and H2 both fail, so it ships OFF; the default stays auto.**
The expectation was wrong about H1: the Dec 2 post-hoc edge did not survive fresh seeds.

### Primary rows (10 bps per leg; median Sharpe; z2.5 better / worse than auto)

| half-life | delay | auto | static 2.5 | z2.5 better / worse | Holm p |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0 | 0.717 | 0.839 | 14 / 6 | 0.692 |
| 5 | 1 | 0.430 | 0.478 | 11 / 9 | 1.000 |
| 10 | 0 | 0.411 | 0.401 | 12 / 8 | 1.000 |
| 10 | 1 | 0.290 | 0.271 | 14 / 6 | 0.692 |
| 20 | 0 | -0.055 | -0.020 | 9 / 11 | 1.000 |
| 20 | 1 | 0.050 | -0.027 | 13 / 7 | 1.000 |

### Cost rows (delay 0)

| half-life | bps per leg | auto | static 2.5 | z2.5 better / worse | Holm p |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 5 | 1.677 | 1.446 | 2 / 18 | 0.002 |
| 5 | 20 | -0.093 | -0.293 | 4 / 16 | 0.035 |
| 10 | 5 | 0.984 | 1.034 | 8 / 12 | 0.526 |
| 10 | 20 | -0.237 | -0.534 | 1 / 19 | 0.000 |
| 20 | 5 | 0.555 | 0.526 | 13 / 7 | 0.526 |
| 20 | 20 | -0.561 | -0.748 | 1 / 19 | 0.000 |

- **H1 fails:** z2.5 is ahead on median in 3 of 6 primary rows and no Holm p is below 0.69. The half-life 5 gain
  (0.717 -> 0.839, 14 / 6) is the largest and is not significant.
- **H2 fails in 4 cost rows.** Auto moves its band with cost (median mean level 1.72 at 5 bps and 2.83 at 20 bps
  for half-life 5); a static band cannot. At 20 bps z2.5 loses 16-19 of 20 seeds in every half-life, and at
  5 bps it loses 18 of 20 at half-life 5 because auto trades a narrower band there. Every 20 bps row still loses
  money under both arms.
- **What ships:** nothing changes. `z_enter=None` is still `"auto"` for the OLS hedge; `z_enter=2.5` is a valid
  explicit choice. A test ties the default to this committed verdict.

### Post-hoc readings (decide nothing; written after the verdicts)

Does the Dec 2 ship (auto over fixed 2.0) hold on these fresh seeds? Same paired test, Holm over the 6 rows:

| half-life | delay | fixed 2.0 | auto | auto better / worse | Holm p |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0 | 0.770 | 0.717 | 9 / 11 | 1.000 |
| 5 | 1 | 0.423 | 0.430 | 11 / 9 | 1.000 |
| 10 | 0 | 0.241 | 0.411 | 16 / 4 | 0.047 |
| 10 | 1 | 0.224 | 0.290 | 10 / 10 | 1.000 |
| 20 | 0 | -0.268 | -0.055 | 18 / 2 | 0.002 |
| 20 | 1 | -0.216 | 0.050 | 17 / 3 | 0.013 |

The Dec 2 rules would pass again (5 of 6 ahead, 3 significant, no significant harm), and half-life 5 same close
is again behind (9 / 11). How good is the per-block choice? Scored against the level that turned out best on each
block's own trading bars (hindsight, never tradable; 320 blocks per half-life, delay 0, 10 bps):

| half-life | match rate (chance 0.25) | one-sided binomial p | Spearman chosen vs best | auto bps / block | static 2.5 bps / block | hindsight oracle bps / block |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.319 | 0.003 | 0.149 | 25.2 | 21.7 | 43.0 |
| 10 | 0.297 | 0.032 | 0.203 | 11.4 | 10.2 | 21.9 |
| 20 | 0.284 | 0.089 | 0.131 | 0.2 | 0.5 | 7.8 |

- The formation choice carries a little information (a few points above chance, rank correlation 0.13-0.20) and
  changes level about every other block. Most of the oracle's extra return is out of reach of 252 formation bars.
- The Dec 2 "static 2.5 beats auto" reading was a winner's-curse pick from the same seeds; on fresh seeds the
  two are level at 10 bps, and auto is the safer default when the cost level is unknown.

### What the tests check

`test_dec04_protocol.py`: frozen design, fresh seeds, the 12 cells, dev observations. `test_dec04_claims.py`: one
cell reproduces, verdicts recompute, the location of the harm rows, auto's band moving with cost.
`test_dec04_posthoc.py`: the replication table, one seed's block choices reproduce, the choice-skill bounds.
`test_auto_z_enter.py`: the default still resolves to auto and follows the committed verdict.
`test_dec04_readme_numbers.py`: every number in this section.

### Weaknesses

- 20 seeds per row: a true 0.1 Sharpe gap between two entry levels is below what this design can detect.
- The match-rate chance level of 0.25 ignores how often each level is chosen and is best (about 0.26 with the
  observed frequencies). Static books carry positions across blocks, so per-block oracle returns are approximate.
- Stable synthetic pairs, OLS only, one grid. `universe_formation_backtest` (re-screen) still trades a fixed 2.0.
  Half-life 5 pairs still pay for auto against fixed 2.0 (two slices now, neither significant).

## Dec 2 slice: a cost-aware entry level per block, and it ships ON (but a static 2.5 would have done better)

The Nov 24 second slice found the half-life 20 row loses money even at the close because its median gross P&L is
below its median cost, and the entry level `Z_ENTER = 2.0` was frozen on Oct 5 as a textbook guess and never
chosen. `z_enter="auto"` picks each block's level from {1.5, 2.0, 2.5, 3.0} by replaying that block's formation
residual net of the same costs and the same execution delay (`choose_z_enter`; ties go to the higher level). It
reads formation bars only, so the choice is causal. Default book (OLS, carry on, 252-bar formation, 63-bar blocks,
10 bps per leg) on stable pairs, half-lives 5 / 10 / 20, delays 0 / 1, 20 new seeds (2100-2119).
`python scripts/run_dec02_experiments.py` (~20 s); `results/dec02_auto_z_enter.csv`, `results/dec02_posthoc.csv`.

Rules fixed before the run (Holm over the 6 paired sign tests, auto vs fixed 2.0): **H1** auto's median Sharpe is
above fixed in >= 4 of 6 rows and better with Holm p < 0.05 in >= 2; **H2** no row is worse with Holm p < 0.05 and a
median more than 0.10 below fixed. Ships ON only if both pass. Expectation (dev seeds 1-3: 8 wins / 10 losses):
H1 fails. **The expectation was wrong: H1 and H2 both pass, so it ships ON.**

| half-life | delay | median Sharpe, fixed 2.0 | auto | auto better / worse | Holm p |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0 | 0.966 | 0.818 | 7 / 13 | 0.790 |
| 5 | 1 | 0.598 | 0.510 | 7 / 13 | 0.790 |
| 10 | 0 | 0.319 | 0.344 | 11 / 9 | 0.824 |
| 10 | 1 | 0.185 | 0.231 | 16 / 4 | 0.047 |
| 20 | 0 | -0.176 | 0.039 | 17 / 3 | 0.015 |
| 20 | 1 | -0.183 | -0.051 | 17 / 3 | 0.015 |

- **What ships:** `formation_trading_backtest(z_enter=None)` now means `"auto"` for the OLS hedge (fixed 2.0 for the
  Kalman hedges, which do not support it). Every earlier experiment script pins `z_enter=Z_ENTER`, so every earlier
  table still reproduces. Pass `z_enter=2.0` for the old book.
- **The regression is real, just not significant:** half-life 5 loses on 13 of 20 seeds in both rows, and the
  same-close median drops by 0.147. H2 only forbids a *significant* material loss. Fast pairs pay for the change.
- Auto trades less and pays less cost in every row. At half-life 20, same close, median cost falls 0.046 -> 0.036,
  and median gross falls only 0.040 -> 0.035.

### Post-hoc readings (decide nothing; written after the verdicts)

| half-life | static 1.5 | static 2.0 | static 2.5 | static 3.0 | auto |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.588 | 0.966 | 0.967 | 0.698 | 0.818 |
| 10 | -0.053 | 0.319 | 0.452 | 0.421 | 0.344 |
| 20 | -0.568 | -0.176 | 0.085 | 0.134 | 0.039 |

- **The gain is mostly a wider band, not adaptivity.** One static 2.5 for the whole run beats auto in all three rows
  (same close, 10 bps) and matches 2.0 on the fast pairs. That level was read off the evaluation seeds, so it cannot
  ship from this slice; it needs its own pre-registered test on fresh seeds.
- **Auto is a cost hedge.** At 5 bps per leg it loses to fixed 2.0 in every row (half-life 10: 1.085 -> 0.925,
  5 / 15). At 20 bps it wins 20 / 0 in every row, but every row still loses money (half-life 5: -0.577 -> -0.003).

### What the tests check

`test_auto_z_enter.py`: the new default, the pin to 2.0, a one-level grid equal to that fixed book, causality (a
change in the last block moves neither the choices nor earlier positions), higher costs choose a higher level,
`z_stop` dropping grid levels, bad values. `test_dec02_protocol.py`: frozen design, fresh seeds, dev observations.
`test_dec02_claims.py` / `test_dec02_posthoc.py`: one cell of each csv reproduces, verdicts recompute, the half-life 5
regression and the post-hoc claims. `test_dec02_readme_numbers.py`: every number in this section.

### Weaknesses

- The level is chosen on 252 in-sample formation bars and jumps between 1.5 and 3.0 from block to block. The static
  2.5 result says the noise in that choice costs Sharpe.
- Fast pairs (half-life 5) lose 7 / 13 under auto. The pass came from the slow and delayed rows.
- Stable synthetic pairs only, one cost level for the decision, OLS only. `universe_formation_backtest` (re-screen)
  still trades a fixed 2.0.

## Nov 24 slice (second): executing one close late, and the slow pairs were already losing

Every slice since Oct 5 lists same-close execution as optimistic (Assumptions) and none measured it.
`exec_delay=1` in `formation_trading_backtest` executes each block's decided book one close later. The carried
position is held through the gap, and stops, gates and halts fire late too. Default book (OLS, carry on, 252-bar
formation, 63-bar blocks, 10 bps per leg) on stable pairs (no drift), half-lives 5 / 10 / 20, 20 new seeds
(2000-2019). `python scripts/run_nov24b_experiments.py` (~4 s); `results/nov24b_exec_delay.csv`.

Rules fixed before the run (Holm over the 3 sign tests): **H1** the delayed median Sharpe is > 0 in all 3 rows;
**H2** in >= 2 rows the delayed median is > 25% below the same-close median, delay worse with Holm p < 0.05.
Expectation (dev seeds 1-2): H1 holds, H2 passes. **Both were wrong.**

| half-life | median Sharpe, same close | one close late | delay better / worse | Holm p |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 0.917 | 0.521 | 1 / 19 | <0.001 |
| 10 | 0.358 | 0.199 | 6 / 14 | 0.231 |
| 20 | -0.058 | -0.112 | 10 / 10 | 1.000 |

- **H1 fails, but not because of the delay:** the half-life 20 row already loses money at the close. With 10 bps
  per leg its median gross P&L (0.041) is below its median cost (0.046).
- **H2 fails:** only half-life 5 is material and significant (-43%). Half-life 10 drops 44%, but 14 / 6 is not
  significant after Holm.
- **The delay costs gross P&L, not turnover.** Trades are identical on 57 of 60 pair-runs (one fewer on 3).
  Median gross falls 0.130 -> 0.115 at half-life 5 while costs stay put. That is why a 12% gross haircut becomes a
  43% Sharpe haircut.
- No default changes (`exec_delay` stays 0, so every earlier slice reproduces). Read the headline Sharpe numbers of
  earlier slices as same-close upper bounds; for fast pairs (half-life 5) the one-close-late figure is about
  half.

### Weaknesses

- One delay (a full close), stable pairs only, 20 seeds. Next-open execution would sit between the two and needs
  open prices the synthetic generator does not produce.
- The final block's forced flat is still executed on time, so the delayed book is slightly flattered.

## Nov 24 slice: a hedge filter that models the drift, and it still does not pay

Nov 22 left a trend-aware filter untried. `kalman_trend_hedge` (hedge `"kalman_llt"` in the walk-forward book) adds
a per-bar drift state to the hedge ratio (`beta_t = beta_(t-1) + g_(t-1)`), so a linear trend is a constant it can
learn rather than a walk it chases. Same pairs and book as Nov 22 (trend from bar 252, 252-bar formation, 63-bar
blocks, carry on, 10 bps per leg, Sharpe net of costs out of sample). Arms: `ols` (default), `kalman` (defaults) and
`kalman_llt` (`q_beta` 1e-8, `q_drift` 1e-12, drift prior sd = 10%/yr of a 1.5 ratio). 20 new seeds (1900-1919).
Reproduce with `python scripts/run_nov24_experiments.py` (~20 s) and `--posthoc`.

Fixed in the script docstring before the first evaluation run (Holm over all 18 sign tests):

- **H1:** `kalman_llt` beats `ols` on median Sharpe in >= 2 of 3 half-life rows at 5%/yr, with Holm p < 0.05.
- **H2:** `kalman_llt` beats the default `kalman` by the same test.
- **H3:** a passing arm that loses to `ols` in all three zero-drift rows is trend-only, not a default.
- A dev check on seeds 1-2 found `q_drift` in {0, 1e-12, 1e-11} gave the same Sharpe to two decimals in all eight
  cells, so only one LLT arm is tested. **Expectation:** H1 passes, H2 fails, H3 calls it trend-only.

### Results (median Sharpe `ols` / `kalman` / `kalman_llt`; LLT wins/losses vs `ols` [Holm p]; vs `kalman` [Holm p])

| Half-life | no drift | 2% per year | 5% per year |
| --- | --- | --- | --- |
| 5 | 0.83 / 0.10 / -0.31 (0/20 [< 0.001]; 1/19 [< 0.001]) | 0.48 / 0.13 / -0.12 (1/19 [< 0.001]; 3/17 [0.018]) | -0.44 / -0.22 / -0.26 (12/8 [1.000]; 7/13 [1.000]) |
| 10 | 0.50 / -0.15 / -0.74 (0/20 [< 0.001]; 1/19 [< 0.001]) | -0.14 / -0.35 / -0.67 (1/19 [< 0.001]; 2/18 [0.004]) | -0.84 / -0.48 / -0.73 (10/10 [1.000]; 5/15 [0.248]) |
| 20 | -0.09 / -0.53 / -1.12 (1/19 [< 0.001]; 1/19 [< 0.001]) | -0.62 / -0.70 / -1.19 (2/18 [0.004]; 2/18 [0.004]) | -1.25 / -0.77 / -1.01 (12/8 [1.000]; 5/15 [0.248]) |

- **H1 fails; the expectation was wrong.** The LLT hedge is ahead of OLS on median in all three 5%/yr rows, but
  only by winning 12/8, 10/10 and 12/8 seeds (Holm p 1.000). It does not separate from OLS where it was built to.
- **H2 fails.** It is behind the default random-walk Kalman hedge on median in all 9 rows.
- **It is expensive when the ratio does not trend.** It loses to OLS with Holm p < 0.01 in every zero and 2%/yr
  row (half-life 5, no drift: 0.83 -> -0.31, 0/20). Nothing ships and no default changes, so every earlier number
  reproduces.

### Post-hoc reading (decides nothing)

At 5%/yr (`results/nov24_drift_learning_posthoc.csv`, medians over seeds): the LLT drift state at the end of each
trading block as a multiple of the planted per-bar drift, the block-mean hedge error relative to the planted ratio,
and median trades.

| Half-life | drift state / planted | hedge error `ols` / `kalman` / `kalman_llt` | trades `ols` / `kalman` / `kalman_llt` |
| --- | ---: | --- | --- |
| 5 | 2.20 | 0.129 / 0.128 / 0.126 | 9.5 / 10 / 10 |
| 10 | 2.25 | 0.129 / 0.128 / 0.125 | 6 / 8 / 9 |
| 20 | 2.23 | 0.131 / 0.126 / 0.124 | 6 / 6 / 7 |

- **The drift state overshoots.** Re-started from the formation OLS every block with a zero drift, it ends each
  63-bar block at about 2.2x the planted drift, and its hedge error is only 2-5% below OLS. With x a random walk, the
  extra state mostly re-labels movement in x as drift, the same identification problem the Nov 22 reading found.

### What the tests check

- The filter is causal, reduces to `kalman_hedge` with a zero drift prior, rejects bad input, and tracks a 5%/yr
  trend better than the slow random-walk filter (`test_kalman_trend.py`); the book accepts `"kalman_llt"` and OLS is
  untouched by `q_drift` (`test_formation_llt.py`).
- Frozen design and fresh seeds, the rules on hand-made rows, one cell reproduces, verdicts recompute
  (`test_nov24_claims.py`); the post-hoc reading recomputes (`test_nov24_posthoc.py`); every number above
  (`test_nov24_readme_numbers.py`).

### Weaknesses

- Still synthetic, one pair, one linear trend, 20 seeds and a few trades per run.
- The filter is re-started every block, so the drift state never sees more than 63 bars. A filter that carries its
  state across blocks was not tested, and would need its own pre-registered run.
- Half-life 20 still loses after costs in every book and row.

## Nov 22 slice: a trending hedge ratio, and neither a moving hedge nor a shorter look-back earns a claim

The Nov 20 slices tested one-off jumps and named a *trending* hedge ratio, where every re-fit lags, as the untested
case where a moving hedge could pay. `make_beta_trend_pair` keeps the same OU spread but moves the ratio linearly by
`drift` per year (relative to 1.5) from bar 252 on, so no formation window is ever clean again. Four books on the
same walk-forward setup (252-bar formation unless noted, 63-bar blocks, carry on, 10 bps per leg, Sharpe net of
costs on out-of-sample blocks): `ols` (default), `ols_f126` (126-bar formation), `kalman` (defaults) and
`kalman_qb8` (`q_beta` 1e-8). Drifts {0, 2%, 5%} per year, half-lives {5, 10, 20}, 20 new seeds (1800-1819).
Reproduce with `python scripts/run_nov22_experiments.py` (~25 s) and `--posthoc`.

Fixed in the script docstring before the first evaluation run (Holm over all 27 challenger-vs-OLS sign tests):

- **H1:** a Kalman arm beats `ols` on median Sharpe in >= 2 of 3 half-life rows at 5%/yr, with Holm p < 0.05.
- **H2:** `ols_f126` beats `ols` by the same test.
- **H3:** a passing arm that loses to `ols` in all three zero-drift rows is called trend-only, not a default.
- A dev check on seeds 1-2 (never used for a decision) showed a 10%/yr drift sends every book below zero, so the
  drifts stop at 5%. **Expectation:** H1 passes for the default Kalman hedge; H2 fails.

### Results (median Sharpe `ols` / `ols_f126` / `kalman` / `kalman_qb8`; each challenger's wins/losses vs `ols` [Holm p over 27 tests])

| Half-life | no drift | 2% per year | 5% per year |
| --- | --- | --- | --- |
| 5 | 0.65 / 0.48 (4/16 [0.189]) / -0.02 (0/20 [< 0.001]) / 0.55 (1/19 [0.001]) | 0.19 / 0.22 (11/9 [1.000]) / -0.20 (2/18 [0.009]) / 0.23 (11/9 [1.000]) | -0.61 / -0.47 (9/11 [1.000]) / -0.24 (19/1 [0.001]) / -0.56 (15/5 [0.579]) |
| 10 | 0.21 / -0.08 (1/19 [0.001]) / -0.32 (2/18 [0.009]) / 0.09 (2/18 [0.009]) | -0.24 / -0.36 (4/16 [0.189]) / -0.63 (3/17 [0.049]) / -0.29 (11/9 [1.000]) | -0.95 / -1.00 (7/13 [1.000]) / -0.69 (15/5 [0.579]) / -0.92 (8/12 [1.000]) |
| 20 | -0.23 / -0.54 (2/18 [0.009]) / -0.58 (5/15 [0.579]) / -0.39 (6/14 [1.000]) | -0.68 / -0.84 (3/17 [0.049]) / -0.90 (3/17 [0.049]) / -0.66 (12/8 [1.000]) | -1.22 / -1.51 (5/15 [0.579]) / -0.99 (13/7 [1.000]) / -1.19 (12/8 [1.000]) |

- **H1 fails; the expectation was wrong.** The default Kalman hedge is ahead of OLS on median in all three 5%/yr
  rows, but clears Holm only at half-life 5 (19/1). At half-lives 10 and 20 it wins 15/5 and 13/7, which is not
  enough after the correction. The slow Kalman hedge passes nowhere.
- **H2 fails.** The 126-bar OLS book clears Holm in no row and loses with Holm p < 0.05 in three.
- **Every book loses money at 5%/yr.** The default Kalman hedge "wins" by losing less (-0.24 vs -0.61 at half-life 5).
  Costs are not why: at half-life 5 the OLS book trades less under the trend (median 21 -> 8 trades) and pays less
  (total cost 0.084 -> 0.032), so the loss is gross.
- **The default Kalman hedge is expensive when nothing trends.** It loses to OLS in every zero-drift and 2%/yr row
  (half-life 5, no drift: 0.65 -> -0.02, 0/20). No default changes: `FORMATION` stays 252
  and `Q_BETA` stays 1e-6, so every earlier number reproduces. Nothing ships.

### Post-hoc readings (decide nothing)

Hedge error per trading block, relative to the planted ratio (`results/nov22_tracking_posthoc.csv`, medians over
seeds, on the trading blocks all arms share):

| Half-life, 5%/yr | `ols` | `ols_f126` | `kalman` | `kalman_qb8` |
| --- | ---: | ---: | ---: | ---: |
| 5: mean abs error / signed error / corr(z, spread) | 0.130 / -0.004 / 0.72 | 0.095 / -0.006 / 0.75 | 0.133 / -0.015 / 0.67 | 0.143 / -0.010 / 0.80 |
| 20: mean abs error / signed error / corr(z, spread) | 0.132 / -0.004 / 0.57 | 0.100 / -0.007 / 0.61 | 0.129 / -0.016 / 0.49 | 0.143 / -0.010 / 0.65 |

- **A trend does not look like a lag here.** Every arm's hedge is off by 9.5-14% of the ratio, but the signed error is
  close to zero. With x a random walk, an OLS fit cannot tell a trending ratio from movement in x, so the error
  changes sign from window to window. The "re-fits lag" picture in the Nov 20 weaknesses was too simple.
- **Sharpe does not follow tracking at 5%/yr, unlike Nov 20.** The default Kalman z tracks the planted spread worst
  in every 5%/yr row, yet has the best median Sharpe there. It also trades less on a stable pair (median 7.5 vs 21 trades
  at half-life 5, no drift). This slice does not isolate why it loses less under the trend.
- **The short look-back's one better median was a window artifact.** The frozen `ols_f126` arm also traded bars
  126-251, before the trend started and before `ols` trades anything. Scored on bars 252+ only
  (`results/nov22_common_span_posthoc.csv`), it loses more seeds than it wins in all 9 rows (half-life 5 at 5%/yr:
  -0.63 vs -0.61, 6/14). This flaw in the frozen design flattered the arm, and H2 still failed.

### What the tests check

- `make_beta_trend_pair` equals the plain pair at zero drift, trends linearly from the start bar, shares the spread
  across drifts, and a 126-bar fit lags a trend less than a 252-bar one in the mean (`test_beta_trend.py`).
- The frozen design, fresh seeds and the three rules on hand-made rows (`test_nov22_protocol.py`); one cell
  reproduces and the verdicts recompute (`test_nov22_claims.py`); both post-hoc readings (`test_nov22_posthoc.py`);
  every number above (`test_nov22_readme_numbers.py`).

### Weaknesses

- Still synthetic, one pair at a time, one linear trend shape, 20 seeds, and a median of 3-29 trades per four-year run, so
  medians move with a few trades.
- The `ols_f126` arm's trading span differed from the others in the frozen design. The common-span re-score is post hoc.
- Neither Kalman `q_beta` was fitted to the trend. A tuned or trend-aware filter (a local-linear-trend state) was not
  tried, and at 5%/yr every book loses money anyway.
- Half-life 20 still loses after costs in every book and row.

## Nov 20 third slice: larger hedge-ratio jumps, and a moving hedge still does not pay

The second slice's tracking reading said a moving hedge would only pay if beta moved more inside one block than a 2%
jump does. This slice tests that directly with 5% and 10% jumps, using the same three books (default Kalman, slow
Kalman `q_beta` 1e-8, OLS) and 20 new seeds (1700-1719). Reproduce with `python scripts/run_nov20c_experiments.py`
(~15 s). The rule, fixed in the script docstring: "a moving hedge pays" may be claimed only if the slow hedge beats
OLS in ≥ 2 of 3 rows at 10%, with Holm p < 0.05. The expectation written before the run was a pass at 10% for
half-lives 10 and 20.

### Results (median Sharpe default Kalman / slow Kalman / OLS; slow-vs-OLS wins/losses [Holm p over 6 rows])

| Half-life | 5% jump | 10% jump |
| --- | --- | --- |
| 5 | -0.05 / 0.45 / 0.34 (8/12 [1.000]) | -0.20 / 0.29 / 0.22 (6/14 [0.692]) |
| 10 | -0.31 / -0.10 / 0.08 (6/14 [0.692]) | -0.31 / -0.18 / -0.08 (6/14 [0.692]) |
| 20 | -0.51 / -0.45 / -0.18 (9/11 [1.000]) | -0.43 / -0.50 / -0.28 (7/13 [0.790]) |

- **The rule fails; the expectation was wrong.** The slow hedge loses to OLS on more seeds than it wins in all 6 rows,
  and no row reaches Holm p < 0.05 in its favour. At half-life 5 its median is higher (0.45 vs 0.34 at 5%), but it
  wins only 8 and 6 of 20 seeds there. A few large wins move the median while most seeds lose.
- The default (faster) Kalman hedge is worse still: it loses to OLS in every row.
- Up to a 10% jump, the static OLS hedge re-fitted every 63 bars remains the better hedge in this simulator. All three
  books lose money at half-life 20.

Weaknesses: one jump shape (a single step), so a trending beta, where re-fitting lags every block, is untested. 20
seeds per row.

## Nov 20 second slice: why the Kalman books lose, and a slower hedge

The Nov 20 Kalman books lost money in 23 of 24 book-rows. This slice asks why. It tests a filter whose hedge ratio
drifts 100x slower (`q_beta` 1e-8 instead of the 1e-6 default) against the default filter and the static OLS book.
Pairs come from `make_beta_jump_pair` (no jump and a 2% jump at bar 786). Other settings: 252-bar formation, 63-bar
blocks, 10 bps per leg, carry on, 20 new seeds (1600-1619). Reproduce with
`python scripts/run_nov20b_experiments.py` (~15 s) and `--posthoc`.

**The first guess was wrong, and was dropped before any evaluation seed was run.** A draft of the script blamed the
random-walk intercept (`q_alpha`) for turning the innovation into white noise. On dev seeds 1-3, fixing the intercept
moved z by at most 0.011, and z had lag-1 autocorrelation ~0.94. The hedge drift did matter: the block z's correlation
with the planted spread was 0.72-0.89 at the default `q_beta` and 0.94-0.96 at 1e-8 (`tests/test_kalman_drift_scale.py`).
The design and rules below were then fixed in the script docstring:

- **H1:** the slow hedge beats default Kalman on median Sharpe in all 6 rows, with Holm p < 0.05 in at least 4.
- **H2:** the slow hedge beats OLS in all three 2%-jump rows; otherwise the Kalman book stays context only.
- `Q_BETA`'s default does not change either way, so every earlier Kalman number stays reproducible.

### Results (median Sharpe default Kalman / slow Kalman / OLS; slow-vs-default wins/losses [Holm p]; slow-vs-OLS wins/losses [Holm p])

| Half-life | no jump | 2% jump |
| --- | --- | --- |
| 5 | -0.07 / 0.72 / 0.89 (19/1 [< 0.001]; 2/18 [0.002]) | 0.04 / 0.64 / 0.71 (19/1 [< 0.001]; 4/16 [0.024]) |
| 10 | -0.48 / 0.15 / 0.43 (18/2 [< 0.001]; 1/19 [< 0.001]) | -0.43 / 0.04 / 0.32 (19/1 [< 0.001]; 3/17 [0.010]) |
| 20 | -0.51 / -0.35 / -0.14 (13/7 [0.263]; 3/17 [0.010]) | -0.62 / -0.27 / -0.11 (19/1 [< 0.001]; 6/14 [0.115]) |

- **H1 passes.** The slow hedge beats the default filter in all 6 rows, with Holm p < 0.05 in 5 of them (half-life
  20 with no jump is 13/7). At half-life 5 with no jump, it goes from -0.07 to
  0.72.
- **H2 fails, so the Kalman book stays context only.** OLS is ahead of the slow hedge in every row, not only the 2%
  ones. The expectation written before the run (H1 passes, H2 fails) held.

### Post-hoc: how well z tracks the planted spread (decides nothing; `results/nov20b_tracking_posthoc.csv`)

Median over seeds of the mean block correlation between z and the true spread (default Kalman / slow Kalman / OLS):

| Half-life | no jump | 2% jump |
| --- | --- | --- |
| 5 | 0.861 / 0.984 / 0.990 | 0.834 / 0.933 / 0.938 |
| 10 | 0.792 / 0.969 / 0.979 | 0.761 / 0.906 / 0.918 |
| 20 | 0.721 / 0.935 / 0.965 | 0.679 / 0.870 / 0.892 |

The Sharpe order follows the tracking order in every cell. Even with a 2% jump, the slow filter tracks no better than
an OLS hedge re-fitted every block (0.933 vs 0.938 at half-life 5). A
moving hedge only pays when the hedge ratio moves more within one 63-bar block than it does here. A larger or a
trending beta move is the obvious next stress; it is not run here.

Weaknesses: the default filter's tuning (`q_beta` 1e-6) was never fitted, and neither was 1e-8. One synthetic pair
family, one jump shape, 20 seeds.

## Nov 20 slice: carried positions when the hedge ratio jumps

Nov 19 found that no carried position flips at the re-fit and said that came from a simulator whose hedge
ratio never moves. This slice makes it move. `make_beta_jump_pair` keeps the same mean-reverting spread but
moves the hedge ratio by a relative `jump` on bar 786, so formation windows that straddle the jump mis-fit
and the re-fits after it move z. Reproduce with `python scripts/run_nov20_experiments.py` (~30 s) and
`--posthoc`. Synthetic, seeded and offline. Static OLS book, 252-bar formation, 63-bar blocks, 10 bps per
leg, 20 new seeds (1500-1519). The books, jumps, rule and a written expectation were fixed in the script
docstring before the first run.

Rule: `carry_over` keeps its no-caveat default only if it beats `off` on median Sharpe in every
(half-life, jump) row of the OLS book. Expectation: flips appear at 2% and the slow pair loses.

### Results (median Sharpe `off` / `carry`; wins / losses for carry; Holm-adjusted sign-test p over all 24 rows)

| Half-life | no jump | 0.5% | 1% | 2% |
| --- | ---: | ---: | ---: | ---: |
| 5 | 0.52 / **0.73** (20/0 [< 0.001]) | 0.51 / **0.63** (19/1 [< 0.001]) | 0.39 / **0.57** (20/0 [< 0.001]) | 0.19 / **0.37** (20/0 [< 0.001]) |
| 10 | 0.04 / **0.31** (20/0 [< 0.001]) | 0.00 / **0.30** (20/0 [< 0.001]) | -0.15 / **0.11** (19/1 [< 0.001]) | -0.22 / **0.05** (20/0 [< 0.001]) |
| 20 | -0.54 / **-0.25** (20/0 [< 0.001]) | -0.55 / **-0.25** (19/1 [< 0.001]) | -0.67 / **-0.27** (19/1 [< 0.001]) | -0.64 / **-0.37** (20/0 [< 0.001]) |

Carried blocks / exits on bar 0 / flips (carry book):

| Half-life | no jump | 0.5% | 1% | 2% |
| --- | ---: | ---: | ---: | ---: |
| 5 | 73 / 20 / 0 | 79 / 22 / 0 | 83 / 23 / 0 | 93 / 24 / 0 |
| 10 | 90 / 25 / 0 | 92 / 25 / 0 | 97 / 26 / 0 | 103 / 30 / 0 |
| 20 | 114 / 37 / 0 | 123 / 36 / 0 | 121 / 36 / 0 | 128 / 40 / 0 |

Post-hoc, 2% jump (`results/nov20_beta_jump_posthoc.csv`; decides nothing): median OLS hedge error and residual std / planted spread std per formation window:

| Half-life | before the jump | straddles the jump | after the jump |
| --- | ---: | ---: | ---: |
| 5 | 1.2% / 0.98 | 7.4% / 1.49 | 1.4% / 0.90 |
| 10 | 1.6% / 0.92 | 7.7% / 1.49 | 1.8% / 0.84 |
| 20 | 2.1% / 0.82 | 7.3% / 1.50 | 2.2% / 0.76 |

Reading:

- **The expectation was wrong.** None of the 1,196 carried OLS blocks flips at any jump size. Carry beats `off` in all 12 OLS rows, so it keeps its default with no
  caveat. The jump costs both books about the same (half-life 5 at 2%: `off` 0.52 → 0.19, `carry` 0.73 →
  0.37), so carry's gain survives it.
- **Why no flip.** A window that straddles the jump mis-fits by 3.5-6x the clean hedge error, and that
  mis-fit lands in the residual: its std is ~1.5x the planted spread's. The next block's z shrinks by a
  third, so a flip would need a ~3.7-sd move of the true spread rather than 2.5. A mis-fit OLS hedge mutes
  z rather than throwing it across. The clean fit's own hedge error (1.2-2.1%) is already the size of a
  1-2% jump, so small jumps disappear into fit noise.
- The Kalman books carry at most 8 blocks per row and lose money in 23 of 24 book-rows. They are context only.

### What the tests check

- `make_beta_jump_pair` is the plain pair at jump 0 and moves only the post-break hedge, and a straddling
  OLS fit has more than twice a clean one's error (`test_beta_jump.py`).
- The reading at reduced scale (8 seeds, half-lives 5 and 20, jumps 0 and 2%), the committed tables against
  the rule, and the post-hoc numbers (`test_nov20_claims.py`, `test_nov20_readme_numbers.py`).

### Weaknesses

- One kind of jump: a step in one hedge ratio, with the spread untouched. A jump that also re-rates the
  spread's mean, or a drifting ratio, is not tested. "No flips" now holds for two simulators, not for real
  pairs.
- The z standardization uses the formation residual std, which is exactly what absorbs the jump. A book that
  standardizes on a robust or recent-window std could flip, and is not tested.
- Jumps above 2% were not in the frozen design, so this says nothing about larger ones.
- Linear costs, borrow 0, half-life-20 still loses after costs. The nested Kalman tuner is still pinned to the
  forced-flat book.

## Nov 19 slice: carry at other cost levels, what happens at the re-fit, and the stops re-run with carry

Nov 11 shipped `carry_over=True` at one cost level and left three questions: carry's gain is partly a cost
saving, so does it survive cheaper execution; how often does a carried position flip at the re-fit (paying
both legs twice); and do the time stop and the CUSUM halt, judged only on the forced-flat book, help once
positions can live across blocks? Reproduce with `python scripts/run_nov19_experiments.py` (~30 s). Synthetic,
seeded and offline; static OLS book, 252-bar formation, 63-bar blocks; 20 new seeds (1400-1419). The books,
cost levels, scenarios and both decision rules were fixed in the script docstring before the first run.

### Method

| Piece | What it does |
| --- | --- |
| `windows["carry_bar0"]` | New diagnostic of `formation_trading_backtest`: what each block does on its first bar with a carried-in position: `hold`, `exit` (new z inside the exit band, or gated / halted) or `flip`. No number changes |
| Cost sweep | `off` vs `carry` at 2.5 / 5 / 10 / 20 bps per leg (split evenly between spread and slippage), half-lives 5 / 10 / 20, no break and a random-walk break on bar 786. Rule: carry stays the default with no caveat only if it beats `off` on median Sharpe in every no-break row at every cost level |
| Stops with carry | `carry` vs `carry + time stop` (formation-chosen OU multiple) vs `carry + CUSUM halt`, 10 bps. Rule: a stop is recommended with carry only if it beats `carry` on median Sharpe in every row |

### Results: cost sweep (median Sharpe `off` / `carry`; wins / losses for carry on paired seeds; Holm-adjusted sign-test p over all 24 rows)

| Half-life, scenario | 2.5 bps | 5 bps | 10 bps | 20 bps |
| --- | ---: | ---: | ---: | ---: |
| 5, no break | 2.05 / **2.14** (17/3 [0.013]) | 1.55 / **1.71** (18/2 [0.003]) | 0.67 / **0.87** (19/1 [< 0.001]) | -0.83 / **-0.69** (19/1 [< 0.001]) |
| 5, random walk (786) | 0.70 / **0.71** (15/5 [0.083]) | 0.39 / **0.49** (19/1 [< 0.001]) | -0.27 / **-0.02** (20/0 [< 0.001]) | -1.19 / **-0.83** (20/0 [< 0.001]) |
| 10, no break | 1.26 / **1.36** (18/2 [0.003]) | 0.88 / **1.01** (19/1 [< 0.001]) | -0.04 / **0.25** (20/0 [< 0.001]) | -1.18 / **-0.95** (20/0 [< 0.001]) |
| 10, random walk (786) | 0.36 / **0.46** (14/6 [0.115]) | 0.02 / **0.19** (20/0 [< 0.001]) | -0.59 / **-0.28** (20/0 [< 0.001]) | -1.46 / **-1.00** (20/0 [< 0.001]) |
| 20, no break | 0.77 / **0.93** (16/4 [0.047]) | 0.28 / **0.57** (19/1 [< 0.001]) | -0.45 / **-0.16** (19/1 [< 0.001]) | -1.41 / **-1.11** (19/1 [< 0.001]) |
| 20, random walk (786) | 0.13 / **0.28** (16/4 [0.047]) | -0.27 / **0.00** (20/0 [< 0.001]) | -0.89 / **-0.51** (20/0 [< 0.001]) | -1.70 / **-1.18** (20/0 [< 0.001]) |

### Results: what a carried position does on the new block's first bar (10 bps)

| Half-life, scenario | carried blocks | hold | exit on bar 0 | flip |
| --- | ---: | ---: | ---: | ---: |
| 5, no break | 76 of 320 | 55 | 21 (28%) | 0 |
| 5, random walk (786) | 131 of 320 | 102 | 29 (22%) | 0 |
| 10, no break | 85 of 320 | 68 | 17 (20%) | 0 |
| 10, random walk (786) | 136 of 320 | 106 | 30 (22%) | 0 |
| 20, no break | 109 of 320 | 80 | 29 (27%) | 0 |
| 20, random walk (786) | 151 of 320 | 114 | 37 (25%) | 0 |

### Results: stops with carry (10 bps; median Sharpe, wins / losses vs `carry`)

| Half-life, scenario | carry | carry + time stop | carry + CUSUM halt |
| --- | ---: | ---: | ---: |
| 5, no break | 0.87 | 0.83 (0/2) | 0.82 (0/7) |
| 5, random walk (786) | -0.02 | -0.01 (2/0) | -0.14 (4/15) |
| 10, no break | 0.25 | 0.25 (0/0) | 0.17 (0/9) |
| 10, random walk (786) | -0.28 | -0.28 (1/0) | -0.42 (1/15) |
| 20, no break | -0.16 | -0.16 (0/2) | -0.29 (0/11) |
| 20, random walk (786) | -0.51 | -0.51 (1/0) | -0.61 (0/15) |

Reading:

- **Carry survives cheap execution, with a smaller gain.** It beats `off` in all 24 rows, so the rule passes and
  the default stays with no cost caveat. The no-break gain is +0.09 to +0.16 Sharpe at 2.5 bps
  against +0.20 to +0.29 at 10 bps, which fits the cost-saving story. At 2.5 bps the fast pair's
  gain is small enough that 8 seeds cannot see it (the reduced-scale test checks that it stays within noise there).
- **The flip worry does not happen here.** None of the 688 carried blocks flips on its first
  bar; 17-37 per row exit at once because the re-fit put the spread back inside the exit band. A
  flip needs the re-fit to move z by more than 2.5 sd, which this simulator never does.
- **Neither stop helps with carry, so both stay off.** The time stop is nearly inert (0-2 seeds change per
  row: carried positions rarely outlive the formation-chosen limit). The CUSUM halt loses in all 6 rows, even
  under the break it was built for: with carry, a halt closes a position that would have reverted in the next
  block.

### What the tests check

- `carry_bar0`: the label matches the carried-in position and the block's first position, is empty for the
  legacy book, and a gated block reports an exit (`test_carry_bar0.py`).
- The reading at reduced scale (8 seeds, half-lives 5 and 20) and the committed tables against both rules
  (`test_nov19_claims.py`).

### Weaknesses

- Still one synthetic pair process. "No flips" is a property of this simulator's re-fits; a real pair with a
  hedge ratio that jumps between formation windows could flip, and the diagnostic is there to count it.
- Costs are linear in turnover; no impact, no fees that differ by leg, and borrow stays at 0.
- A healthy half-life-20 pair still loses at 10 bps with carry (-0.16). It only turns positive
  at 5 bps or below. Slow-spread thresholds (z 2 / 0.5) were again not re-chosen.
- The nested Kalman tuner is still pinned to the forced-flat book.

## Nov 11 slice: carry positions across blocks instead of forcing them flat

Nov 8 found that a healthy half-life-20 pair loses money ungated (median Sharpe -0.41 after costs). The guess
was that the trading rule causes it, not the test: with z 2 / 0.5 and every 63-bar block forced flat, a slow
spread rarely reverts inside a block. This slice tests that guess directly with longer blocks and with no
forced block-end exit. Reproduce with `python scripts/run_nov11_experiments.py` (~1 min). The data is
synthetic, seeded and offline. Static OLS book, 252-bar formation, net of 10 bps per leg. Every traded bar is
out-of-sample, and every book trades the same 1008 bars of a 1260-bar path. The books, half-lives {5, 10, 20},
20 new seeds (1300-1319), the three scenarios and the decision rule were all fixed before the first run.
After the first run one diagnostic was corrected: the forced-exit share had counted a carried position at a
block end as a forced exit. No Sharpe number changed.

### Method

| Piece | What it does |
| --- | --- |
| `mean_reversion_positions(initial_position=, initial_held=)` | Starts the book in a position carried in from an earlier block. The position exits on this series' z, and the time stop counts the bars already held. Flat is the legacy book |
| `formation_trading_backtest(carry_over=)` | Drops the forced flat at every block end except the last. Bar 0 of the next block earns the carried position's return over the boundary under the old hedge, then pays the re-hedge cost (or the exit cost) of moving to the new block's hedge. Borrow accrues over the gap. The position exits on the new block's z (new formation fit). A gated block or a CUSUM halt closes the position. `windows["carried_in"]` records it |
| `run_nov11_experiments` | Compares `off` (forced flat, 63-bar blocks; every earlier slice), 126- and 252-bar blocks, `carry`, and the fixed EG gate 0.01 with and without carry. It reports the share of exits the block end forced, and runs paired sign tests vs `off` with a Holm adjustment over all 45 comparisons |

Decision rule (fixed beforehand): `carry_over` becomes the default only if it beats `off` on median Sharpe
in every half-life's no-break row, with Holm p < 0.05 in at least one, and loses no break row on median
Sharpe. Block length is a parameter and is reported but not shipped.

### Results (20 seeds, Sharpe medians net of costs; wins / losses vs `off` on paired seeds; Holm-adjusted sign-test p in brackets)

| Half-life, scenario | off | 126-bar | 252-bar | carry | EG gate 0.01 | carry + gate | Exits forced by block end (off / carry) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5, no break | 0.63 | 0.55 (13/7) | 0.70 (15/5) | **0.82** (20/0 [< 0.001]) | 0.55 (3/10) | 0.70 (17/3 [0.046]) | 18% / 1% |
| 5, random walk (756) | -0.16 | 0.06 | 0.13 | -0.02 (18/2 [0.011]) | 0.14 | **0.23** (18/2 [0.011]) | 39% / 4% |
| 5, random walk (786) | -0.07 | -0.09 | 0.07 | 0.05 (19/1 [0.001]) | 0.28 | **0.44** (17/3 [0.046]) | 38% / 4% |
| 10, no break | 0.14 | 0.26 | **0.31** | **0.31** (19/0 [< 0.001]) | 0.02 | 0.06 | 27% / 2% |
| 10, random walk (756) | -0.35 | -0.18 | -0.09 | -0.14 (19/1 [0.001]) | -0.00 | **0.00** | 45% / 5% |
| 10, random walk (786) | -0.39 | -0.29 | -0.09 | -0.09 (19/1 [0.001]) | **-0.00** | -0.01 | 46% / 5% |
| 20, no break | -0.53 | -0.29 | -0.08 | -0.18 (20/0 [< 0.001]) | **-0.00** | -0.01 | 46% / 3% |
| 20, random walk (756) | -0.80 | -0.45 | -0.38 | -0.46 (20/0 [< 0.001]) | **0.00** | **0.00** | 60% / 6% |
| 20, random walk (786) | -0.79 | -0.59 | -0.44 | -0.37 (20/0 [< 0.001]) | **0.00** | **0.00** | 59% / 6% |

Reading:

- **The Nov 8 guess was right: the forced exit costs money.** The block end forces 46% of a healthy
  half-life-20 pair's exits (18% at half-life 5). Carrying the position across blocks raises the median
  Sharpe in every one of the 9 rows, on 18-20 of 20 seeds each. Even the fast healthy pair gains (0.63 to
  0.82, 20 / 0), because carrying saves the forced exit and re-entry costs and lets reversions finish.
- **It narrows the slow-pair loss but does not close it.** A healthy half-life-20 pair still has a median
  Sharpe of -0.18 with carry (252-bar blocks: -0.08). z 2 / 0.5 on a spread this slow still pays costs for
  little reversion inside 4 years. The fixed gate, which keeps a slow pair flat 94% of the time, still has
  the best median at half-life 20 (about 0.00). It wins by not trading.
- **Carry and the gate do different jobs, and together they are the best book at half-life 5 under a
  break** (0.23 and 0.44 vs -0.16 and -0.07 for `off`). At half-lives 10-20 the gate dominates, and carry
  adds little on top of it.
- **Ships on.** The pre-registered rule passes: carry beats `off` in all three no-break rows (Holm p <
  0.001 in each) and in all six break rows. `carry_over=True` is now the default of
  `formation_trading_backtest`. Every earlier experiment script, the nested Kalman tuner and the
  legacy-property tests pass `carry_over=False` explicitly, so the numbers published in earlier sections
  still reproduce. Longer blocks also help (252-bar is the best ungated book at half-lives 10 and 20). They
  stay a parameter, because the rule only covered carry.

### What the tests check

- Signals: flat start is the legacy book. A carried long or short is held until z reverts and flips on a
  cross. The time stop counts bars held before the block. A NaN z still forces flat. Validation.
- Walk-forward: carry is the default and `False` is the legacy book (flat at every block end). A slow pair
  carries positions and the final block ends flat. The boundary bar earns exactly the carried return minus
  the re-hedge or exit cost. Costs strictly reduce the carried book. A gated block closes a carried position.
  Carry is causal under a late break. The Kalman hedge also carries.
- The reading above at reduced scale (8 seeds, HL 5 and 20): `test_nov11_claims.py`.

### Weaknesses

- Still synthetic: one pair at a time, one break shape, 20 seeds per cell, and one cost level (10 bps per
  leg). Carry's gain is partly a cost saving, so it would shrink with cheaper execution and grow with
  dearer execution. That was not swept.
- A carried position crosses a re-fit. The new block's hedge and z can disagree with the old ones (a
  long carried into a block whose z says short flips at once and pays both legs). How often that happens
  was not measured.
- A healthy half-life-20 pair still loses after costs. The thresholds (z 2 / 0.5) were never re-chosen
  for slow spreads, and a formation-chosen exit or entry was not tried with carry.
- The nested Kalman tuner, the CUSUM halt and the time stop were not re-run with carry. The tuner is pinned
  to the legacy book.
- Longer blocks were reported but not shipped. Combining 252-bar blocks with carry was not tried.

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

`requirements.txt` lists the same dependencies as `pyproject.toml`: pandas, numpy, scipy, statsmodels, scikit-learn, yfinance, pytest, jupyter.

## Run tests

Tests use **synthetic** cointegrated series only (no network):

```bash
pytest
```

They fail if the OLS hedge does not recover a planted \u03b2, if costs do not strictly reduce Sharpe versus the same path with zero costs, or if a rolling z-score on a stationary spread is not mean-zero.

## Run the notebook

```bash
jupyter notebook notebooks/pairs_trading.ipynb
```

or `jupyter nbconvert --to notebook --execute notebooks/pairs_trading.ipynb`. Same pipeline without Jupyter: `python notebooks/run_pipeline.py`. It tries `yfinance` KO/PEP and falls back to `data/sample_ko_pep.csv`. If that file is missing, `python data/make_sample.py` writes a **synthetic sample** (not KO/PEP market data).

## Layout

```
src/statarb/     cointegration, signals, backtest, data, synth, ou, kalman, screening, formation, rescreen, nested, rank, breakwatch, gatecal
scripts/         run_oct05_experiments.py, run_oct09_experiments.py, run_oct14_experiments.py, run_oct20_experiments.py, run_oct29_experiments.py, run_nov03_experiments.py, run_nov03_calibration.py, run_nov08_experiments.py, run_nov08_calibration.py, run_nov11..nov20c_experiments.py, run_nov22_experiments.py, run_nov24_experiments.py, run_nov24b_experiments.py, run_dec02_experiments.py
tests/           synthetic-data unit tests
notebooks/       walk-forward KO/PEP (or sample) pipeline
data/            make_sample.py + sample_ko_pep.csv (sample, not live)
```

## What is still out of scope

Johansen-traded eigenvectors, execution at the open, borrow recall / locate, taxes, a bundled public tape, and any claim that a backtest Sharpe survives contact with a broker. Ranking/capping of re-screened discoveries and an OU time-stop on formation/re-screen books landed in the Oct 14 slice; joint `q_alpha` tuning, a flat borrow fee and regularised nested selection landed on Oct 20; planted cointegration breaks and an adverse-z stop-loss landed on Oct 29; a CUSUM halt and an Engle-Granger formation gate landed on Nov 3; a half-life-calibrated gate level (`gate_quantile`, off) landed on Nov 8; a per-block cost-aware entry level (`z_enter="auto"`, ON for the OLS book) landed on Dec 2 and survived a static-2.5 challenge on Dec 4; the same choice is opt-in for the universe re-screen book since Dec 6 (it failed its 10 bps test there and a random-cost re-test on Dec 14).
