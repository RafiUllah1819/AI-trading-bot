# Portfolio stop losses on Monday 21 Dec 2026

Written down only. Nothing was changed in any strategy, the portfolio or XM because of this note.

## The day

- The portfolio closed 6 trades: 3 won, 3 lost, net **-$3.04**.
- The PC was asleep from 8:28 pm on 20 Dec to 2:33 pm on 21 Dec. The bot rebuilt these trades from candles after it woke. No orders were sent, and XM took no trades all day.
- All times are Pakistan time (PKT). Prices are XM GOLD. Every trade was 0.01 lot with a fixed $15 SL and a $15 TP.

## The three stop losses

| Entry | Strategy | Side | Entry price | Best profit first | SL hit | Move in the 2 hours before entry | Where the entry sat in the 2-hour range |
|---|---|---|---|---|---|---|---|
| 5:49 am | M1 Trend Pullback | BUY | 3,685.78 | +$4.02 at 6:00 am | 6:16 am | +$26 up | 94% (near the top) |
| 7:56 am | M1 Trend Pullback | SELL | 3,647.87 | +$3.73 at 8:20 am | 9:40 am | -$34 down | 7% (near the bottom) |
| 9:55 am | M5 EMA/VWAP M1 Pullback | BUY | 3,668.26 | +$1.11 at 10:01 am | 11:49 am | +$19 up | 91% (near the top) |

The 7:56 am SELL was $22 below VWAP when it entered.

## What went wrong

1. **They entered late, after the move was already done.** Each trade went in the direction of a big move that had just happened, right at its end:
   - the BUYs came near the top of the last 2 hours,
   - the SELL came near the bottom.

   Price turned within 6 to 24 minutes of entry and never gave the trade $5 of room.
2. **The market swung back and forth with no direction.** Gold went from 3,660 up to 3,690, down to 3,645, up to 3,670, and back down to 3,640.
3. **Your +$5 profit lock would not have helped.** None of the three trades reached +$5.

## The time issue

- **Monday open.** Gold reopened at 4:00 am PKT after the weekend. From 4 am to 10 am each hour moved $15 to $28. From 11 am on, each hour moved only $8 to $12. A $15 SL sits inside one hour of normal noise in that morning market.
- **6:00 am PKT: the day's high.** Gold topped at 3,689.80 at exactly 6:00 am PKT. That was the scheduled time of China's loan prime rate (LPR) announcement for December: Monday 21 Dec, 9:00 am China time. The 5:49 am BUY peaked at that minute and then fell to its SL. Its actual result was not found, and a hold was widely expected, so this is a timing match, not a proven cause.
- **The 5:49 am trade was inside your XM night block (12 am to 6 am).** It could never have gone to XM.
- **All three stop losses happened between 5:49 am and 11:49 am PKT.** This is the Asian session, before London opens at about 1 pm PKT.

## What the last 12 days show (watch only, not proven)

These are both strategies with the same fixed $15 SL and TP, 7 to 21 Dec, 214 trades, by time of entry (PKT):

| Entry time | Trades | Net | Stop losses |
|---|---|---|---|
| 12 am - 4 am | 26 | +$89.50 | 10 |
| 4 am - 8 am | 69 | +$133.50 | 30 |
| **8 am - 12 noon** | **18** | **-$60.55** | **11** |
| 12 noon - 5 pm | 32 | +$119.40 | 12 |
| 5 pm - 12 am | 69 | -$16.79 | 35 |

- 8 am to 12 noon is the weakest window so far. In that window the VWAP Pullback won 2 trades and lost 7.
- 18 trades is too few to make a rule from. Watch it for at least two more weeks before changing anything.
- Do not tune the trial from this note.

## Checked on 17 months of history: do not pause 8 am - 12 noon

The user asked whether to pause these two strategies from 8 am to 12 noon PKT. To check, I used the same entries replayed on real ticks:

- Period: 28 Jul 2025 to 6 Dec 2026. This leaves out the days where the window was found.
- Exits: each strategy's own SL, TP and time limit, not the fixed $15.
- Costs: included.

| Entry time (PKT) | M1 Trend Pullback | VWAP Pullback |
|---|---|---|
| 12 am - 4 am | 276 trades, -$95.88 | 235 trades, -$417.60 |
| 4 am - 8 am | 578 trades, -$876.39 | 482 trades, -$543.85 |
| **8 am - 12 noon** | **426 trades, +$75.90** | **388 trades, -$65.85** |
| 12 noon - 5 pm | 507 trades, -$379.56 | 428 trades, -$858.37 |
| 5 pm - 12 am | 1,090 trades, -$559.67 | 904 trades, -$777.71 |

**Decision: no time pause.**
- 8 am to 12 noon was the **best** window for both strategies over 17 months. Pausing it would cut their least-bad hours.
- The 12-day result was almost certainly luck: 9 VWAP trades with 2 wins and 7 losses happen about 9% of the time by chance. With 10 time slices, there is about a 60% chance that at least one looks that bad.
- Over the 17 months, both strategies lost money in most time windows. The time of day is not their main problem.
- Time filters are already being tested properly in the entry-hour trial (`docs/entry_hour_trial_rules_20261216.md`). Wait for its result.
