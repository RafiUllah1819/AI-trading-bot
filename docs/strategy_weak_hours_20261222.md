# Strategy weak-hour watchlist — 22 December 2026

This is a research note, not an XM execution rule. Entry times are Pakistan time
(PKT). Results use the dashboard's latest 15-day shadow-history window and may
include recovered/backfilled observations. A time window must not be promoted to
an XM block until it is confirmed with a larger fresh, chronological sample.

## Special watch windows

| Strategy | Specially weak entry windows | 15-day evidence | Current treatment |
| --- | --- | --- | --- |
| M5 EMA/VWAP M1 Pullback | **09:00–11:59**, then 18:00–20:59 and 03:00–05:59 | 09:00: -$75.30 (7 trades); 18:00: -$15.55 (21); 03:00: -$15.30 (11) | Flag and monitor; do not globally block yet |
| M1 Trend Pullback | **03:00–05:59**, then 09:00–11:59 | 03:00: -$45.45 (15); 09:00: -$15.20 (7) | Flag and monitor; 18:00–20:59 is not weak (+$14.41) |
| M5 EMA 9/15 Base | **18:00–20:59** and 15:00–17:59 | 18:00: -$11.38 (1); 15:00: -$10.25 (2) | Small sample (17 total trades); research warning only |
| EMA 9/21 Breakout Final | **All currently observed windows**, especially 18:00–20:59 | Overall -$27.71 (6 trades); 18:00: -$13.20 (1) | Strategy is unproven; keep shadow/portfolio evidence separate from XM |
| ICT Liquidity Sweep / Structure Shift | **18:00–20:59** and 12:00–14:59; also 09:00–11:59 | 18:00: -$25.49 (5); 12:00: -$25.04 (2); 09:00: -$17.96 (3) | Weak outside 21:00–23:59 in this small sample; research warning only |

## Important interpretation

- **09:00–11:59 PKT is the clearest shared weak period**, especially for the
  M5 EMA/VWAP strategy.
- **18:00–20:59 PKT is strategy-specific:** weak for EMA/VWAP, EMA 9/15 and
  ICT, but M1 Trend Pullback is slightly positive in that window.
- **06:00–08:59 PKT is not generally weak** in the current 15-day records:
  EMA/VWAP is +$74.65 and M1 Trend Pullback is +$59.60.
- These figures describe entry time, not exit time. A trade can close hours later.
- Re-evaluate this note with fresh-only observations before changing execution.

## Safety decision

No strategy rule, portfolio rule, XM setting, SL/TP, or existing entry-hour trial
was changed when this note was created.
