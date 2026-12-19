# GoldBot conditional plan date/time patch

This patch is based on the most recent GoldBot chart/freshness patch.
Back up existing files, then copy the two files into the same project paths. Preserve .env/data.
Restart Next.js using your existing startup script.

Adds: M15 source candle timestamp (Pakistan time), most recent API evaluation (Pakistan time), and a warning if the current broker quote is outside the shown entry zone.
The API does not presently store the first appearance time of each Phase 1 plan. Neither timestamp should be interpreted as that exact first appearance time.
