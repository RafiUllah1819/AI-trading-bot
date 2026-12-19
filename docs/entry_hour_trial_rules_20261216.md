# Entry-hour shadow trial: fixed rules

Agreed on 16 Dec 2026 and written at about 11:20 am PKT, before the first noon window opened.
No selected-hour trade had been entered since 16 Dec 00:00 PKT when this was written.

**Do not change the hours, the strategy list, the scoring or the thresholds because of results
from 16 Dec 2026 onward.** A changed rule starts a new trial with a new start date. The two
sections marked *Clarification* were added when this file was written, to remove ambiguity.

## Question

Do shadow trades entered at 12:00-14:00 and 21:00-22:00 PKT keep making money on new data?

## What is tested

- **Selected hours:** entry time from 12:00 up to but not including 14:00, and from 21:00 up to
  but not including 22:00, Pakistan time (Asia/Karachi).
- **Remaining hours:** every other entry time.
- **Start:** the 16 Dec 2026 noon window.
- **Mode:** shadow only. The trial does not change orders, settings or the demo follower.

## Valid days

- A weekday counts only if the signal monitor was running for at least 90% of **each** window.
- Days that fail are left out of both groups and listed with the reason.
- The trial needs **30 valid days**.

*Clarification.* Downtime is any gap of more than 20 minutes between consecutive
`first_seen_at` / `last_seen_at` values in `experimental_signals`, as in the 16 Dec audit. A day
is scored once all of its trades have closed.

## Fixed strategy list

From `setup_shadow_outcomes`:

- `breakout_retest`
- `h1_engulfing_fibonacci_body`
- `h4_engulfing_fibonacci_body`
- `ict_high_volume_breakout_retest`
- `ict_liquidity_sweep_structure_shift`
- `m15_engulfing_fibonacci_body`
- `m15_m30_momentum_confluence_optional_h1`
- `m15_momentum_optional_h1`
- `m15_rsi14_reversal_shadow`
- `m15_weighted_momentum_research`
- `m1_micro_momentum`
- `m30_engulfing_fibonacci_body`
- `m30_momentum_optional_h1`
- `m30_weighted_momentum_research`
- `m5_breakout_retest_continuation`
- `m5_ema_crossover`
- `m5_opening_range_breakout`
- `m5_rsi14_reversal_shadow`
- `m5_rsi14_sweep_mss_buy_shadow`
- `m5_weighted_momentum_research`
- `trend_following`
- `trend_pullback`

From `forward_exits`, variant `fixed`: `m1_trend_pullback`, `m5_ema9_21_vwap_m1_pullback`.

From `ema_wick_shadow_trade`, symbol `GOLD/M5/swing/5`: `EMA Retest`, `Breakout`.

Excluded: `m5_ema_pullback`, any strategy added later, and the five test strategies enabled on
16 Dec 2026 (`m15_momentum_confirmed`, `m15_momentum_confirmed_session`,
`m30_momentum_optional_h1_target075`, `m30_momentum_optional_h1_trail`,
`m5_opening_range_breakout_local_open`).

The dashboard's entry-hour trial includes later strategies, removes only identical trades and adds
no extra cost, so **its totals are not the score for this trial**.

## Scoring

1. Take each closed trade with its recorded entry time, entry price, stop, target and expiry.
2. Replay it on broker ticks with a **1.5x spread** (the extra split evenly between bid and ask)
   and **$0.10 slippage** against the trade on entry and on stop or expiry exits. Targets get no
   slippage. Size is 0.01 lot, where a $1 move is $1.
3. Count overlapping signals once. In entry order, a trade joins the earliest group with the same
   direction whose **first** entry was at most **5 minutes** earlier and within **$2**. A group's
   P/L is the average of its trades.
4. Assign each group to a window and to a day by its first entry, in PKT.

## Decision after 30 valid days

**Keep** the filter in shadow only if all four are true for the selected hours:

1. Total P/L is above **+$680**.
2. Total P/L is still positive without the three best days.
3. Noon-2 pm and 9-10 pm are each positive on their own.
4. P/L per hour is better than in the remaining hours.

**Drop** it if any of these is true:

- Total P/L is $0 or less.
- Total P/L is negative without the single best day.
- Early stop: total P/L is below **-$150** after 15 valid days.

**Anything else:** extend once, to 60 valid days, with the same hours and rules.

*Clarification.* P/L per hour is the total divided by the hours the monitor was running in that
group on valid days. At 60 days the +$680 threshold becomes **+$945**, from the same calculation;
the other three keep conditions are unchanged. If they are not all met at 60 days, drop the filter.

## Where the numbers come from

Historical entries from 2 to 15 Dec 2026, scored this way, gave the selected hours +$341 over 10
days: an average of $34 a day with a standard deviation of $73. The keep threshold is about 1.7
standard errors above zero (1.70 x $73 x square root of 30). Those hours were picked from the same
history, so $34 a day is probably too optimistic.

## Limits

- A pass supports the filter in shadow only. It is not approval for demo or live orders.
- With one position at a time, the selected hours made only +$105.08 over 2-15 Dec, before extra
  costs. Report that replay next to the score, but it does not decide the result.
- Scoring needs MT5 tick history for the trial dates. Check regularly that it is still available.
