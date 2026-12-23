"use client";

import { useEffect, useMemo, useRef, useState } from "react";

type Candle = {
  time: number; open: number; high: number; low: number; close: number;
  ema_9?: number | null;
  ema_21?: number | null;
  ema_cross?: "BULLISH" | "BEARISH" | null;
};
type Signal = { event_id: string; source_timeframe: string; direction: "BUY" | "SELL" | null; qualification_status: string; detection_timestamp: string; entry: number | null; stop_loss: number | null; take_profit: number | null };
const periods = ["M5", "M15", "M30", "H1", "H4", "D1"] as const;
type Period = typeof periods[number];
const L = 4, R = 66, T = 16, B = 28;
const UP = "#1aa596", DOWN = "#e5645f", GRID = "#22262f", INK = "#98a1af";
const emaLines = [
  { key: "ema_9", label: "EMA 9", color: "#e2b34f" },
  { key: "ema_21", label: "EMA 21", color: "#6ea0f5" },
] as const;
const fmt = (value: number) => Number.isFinite(value) ? value.toFixed(2) : "—";
const pakistanDateTime = (epochSeconds: number) => new Intl.DateTimeFormat("en-PK", {
  timeZone: "Asia/Karachi",
  dateStyle: "medium",
  timeStyle: "short",
}).format(new Date(epochSeconds * 1000));

const clock = new Intl.DateTimeFormat("en-GB", { timeZone: "Asia/Karachi", hour: "numeric", minute: "2-digit", hour12: true });
const pakistanTime = (epochSeconds: number) => clock.format(new Date(epochSeconds * 1000)).replace(":00", "");
/** Round prices that fit between the lowest and the highest. */
const priceTicks = (low: number, high: number) => {
  const rough = (high - low) / 5;
  if (!(rough > 0)) return [];
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = ([1, 2, 2.5, 5, 10].find(size => size * power >= rough) ?? 10) * power;
  const first = Math.ceil(low / step);
  return Array.from({ length: Math.floor(high / step) - first + 1 }, (_, index) => Number(((first + index) * step).toFixed(2)));
};
const pakistanDay = (epochSeconds: number) => new Intl.DateTimeFormat("en-GB", {
  timeZone: "Asia/Karachi", day: "numeric", month: "short",
}).format(new Date(epochSeconds * 1000));

export default function LiveChart({ api, signals, tall = false }: { api: string; signals: Signal[]; tall?: boolean }) {
  // Drawn at the real width, so the text stays readable on a phone; a narrow screen shows fewer candles.
  const frame = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(1100);
  useEffect(() => {
    if (!frame.current) return;
    const observer = new ResizeObserver(([entry]) => setW(Math.max(260, Math.round(entry.contentRect.width))));
    observer.observe(frame.current);
    return () => observer.disconnect();
  }, []);
  const H = tall ? 520 : 340;
  const shown = Math.min(160, Math.max(30, Math.floor((W - L - R) / 8)));
  const [period, setPeriod] = useState<Period>("M15");
  const [candles, setCandles] = useState<Candle[]>([]);
  // The candle size on screen. It follows `period` only when the new candles arrive, so nothing blinks.
  const [drawn, setDrawn] = useState<Period>("M15");
  const [source, setSource] = useState<"MT5" | "OANDA_PRACTICE">("MT5");
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [hover, setHover] = useState<number | null>(null);
  const [selected, setSelected] = useState<string>("");
  useEffect(() => {
    let active = true;
    const fetchBars = async () => {
      try {
        const response = await fetch(`${api}/api/chart?timeframe=${period}&limit=160`, { cache: "no-store" });
        if (!response.ok) throw new Error(`Chart API returned ${response.status}`);
        const result = await response.json() as {
          candles?: Candle[]; source?: "MT5" | "OANDA_PRACTICE"; notice?: string | null;
        };
        if (!active) return;
        const bars = (result.candles ?? []).filter(c => [c.time,c.open,c.high,c.low,c.close].every(Number.isFinite));
        setSource(result.source ?? "MT5");
        setNotice(result.notice ?? null);
        if (bars.length) { setCandles(bars); setDrawn(period); }
        setError(bars.length ? null : "No closed candles available");
      } catch (e) { if (active) { setError(e instanceof Error ? e.message : "Chart unavailable"); } }
      finally { if (active) setLoading(false); }
    };
    setLoading(true); setHover(null); fetchBars();
    const interval = window.setInterval(fetchBars, 15000);
    return () => { active = false; window.clearInterval(interval); };
  }, [api, period]);
  const plotted = useMemo(() => candles.slice(-shown), [candles, shown]);
  const latestCross = plotted.findLast(c => c.ema_cross);
  const usingBackup = source === "OANDA_PRACTICE";
  const visibleSignals = useMemo(() => usingBackup || notice ? [] : signals.filter(s => s.source_timeframe === drawn && s.direction && s.qualification_status === "QUALIFIED" && plotted.length > 0 && Date.parse(s.detection_timestamp) / 1000 >= plotted[0].time && Date.parse(s.detection_timestamp) / 1000 <= plotted[plotted.length - 1].time + 4 * 3600), [signals, drawn, plotted, usingBackup, notice]);
  const activeSignal = visibleSignals.find(s => s.event_id === selected) ?? visibleSignals[0];
  const { y, low, high } = useMemo(() => {
    const values = plotted.flatMap(c => [
      c.high, c.low, ...emaLines.map(line => c[line.key])
        .filter((value): value is number => value != null),
    ]);
    if (activeSignal) for (const v of [activeSignal.entry, activeSignal.stop_loss, activeSignal.take_profit]) if (v !== null) values.push(v);
    const lo = Math.min(...values), hi = Math.max(...values), span = Math.max(hi - lo, 0.01), pad = span * 0.1;
    return { low: lo-pad, high: hi+pad, y: (p: number) => T + (hi + pad - p) / (span + 2*pad) * (H-T-B) };
  }, [plotted, activeSignal, H]);
  const plotWidth = W-L-R;
  const dx = plotWidth / Math.max(plotted.length,1);
  const xAt = (index: number) => L + (index + 0.5) * dx;
  const current = plotted[hover ?? plotted.length-1];
  const sourceLabel = usingBackup ? "OANDA practice prices" : "XM prices";
  return <section className="card gold-chart" aria-label="Gold chart">
    <header className="card-head"><h2>Gold <small>XAUUSD</small></h2>
      <div className="segmented" role="group" aria-label="Candle size">{periods.map(p => <button key={p} type="button" aria-pressed={period === p} onClick={() => setPeriod(p)}>{p}</button>)}</div></header>
    {error && plotted.length === 0 && <p role="alert" className="gold-chart-error">{error}. Trying again every 15 seconds.</p>}
    {notice && !error && <p role="status" className="gold-chart-note">{notice}</p>}
    {loading && plotted.length === 0 && <p className="gold-chart-note">Loading {period} candles…</p>}
    <div ref={frame} />
    {plotted.length > 0 && <>
      <div className="gold-chart-ohlc">{current ? <><span>Open <b>{fmt(current.open)}</b></span><span>High <b>{fmt(current.high)}</b></span><span>Low <b>{fmt(current.low)}</b></span>
        <span>Close <b className={current.close >= current.open ? "positive" : "negative"}>{fmt(current.close)}</b></span><span>{pakistanDateTime(current.time)}</span></> : null}</div>
      {drawn === "M5" && <p className="gold-chart-note">
        {emaLines.map(line => <span key={line.key} style={{color:line.color}}>
          {line.label} {fmt(current?.[line.key] ?? NaN)}{" "}
        </span>)}
        {latestCross ? <>Last cross: <strong>{latestCross.ema_cross === "BULLISH" ? "BUY" : "SELL"}</strong>, {pakistanDateTime(latestCross.time + 300)}</> : "No cross in view"}
      </p>}
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={drawn === "M5" ? "5-minute chart with EMA 9 and EMA 21 crossovers" : `${drawn} broker candlestick chart with qualified research signal levels`} className="gold-chart-svg" onMouseLeave={() => setHover(null)}>
        {priceTicks(low, high).map(price => <g key={price}><line x1={L} x2={W-R} y1={y(price)} y2={y(price)} stroke={GRID}/><text x={W-R+8} y={y(price)+4} fill={INK} fontSize="12">{price.toLocaleString()}</text></g>)}
        {plotted.map((c,i) => {const x=L+(i+0.5)*dx, color=c.close>=c.open?UP:DOWN;return <g key={c.time}><line x1={x} x2={x} y1={y(c.high)} y2={y(c.low)} stroke={color} strokeWidth="1.4"/><rect x={x-Math.max(1,dx*.31)} y={Math.min(y(c.open),y(c.close))} width={Math.max(2,dx*.62)} height={Math.max(1.5,Math.abs(y(c.open)-y(c.close)))} fill={color}/></g>;})}
        {drawn === "M5" && emaLines.map(line => <polyline key={line.key}
          points={plotted.flatMap((c, i) => {
            const price = c[line.key];
            return price == null ? [] : [`${xAt(i)},${y(price)}`];
          }).join(" ")}
          fill="none" stroke={line.color} strokeWidth={1.7}
        />)}
        {drawn === "M5" && plotted.map((c, i) => {
          if (!c.ema_cross) return null;
          const bullish = c.ema_cross === "BULLISH";
          return <text key={c.time} x={xAt(i)} y={bullish ? y(c.low) + 13 : y(c.high) - 5}
            textAnchor="middle" fill={bullish ? UP : DOWN} fontSize={12}>
            {bullish ? "▲" : "▼"}
          </text>;
        })}
        {activeSignal && ([{label:"Entry",v:activeSignal.entry,color:"#e2b34f"},{label:"SL",v:activeSignal.stop_loss,color:DOWN},{label:"TP",v:activeSignal.take_profit,color:UP}]).filter(x=>x.v!==null).map(line=><g key={line.label}><line x1={L} x2={W-R} y1={y(line.v!)} y2={y(line.v!)} stroke={line.color} strokeDasharray="8 5" strokeWidth="1.5"/><text x={L+7} y={y(line.v!)-5} fill={line.color} fontSize="12">{line.label} {fmt(line.v!)}</text></g>)}
        {plotted.map((c, i) => {
          const every = Math.max(1, Math.ceil(plotted.length * (drawn === "H1" ? 115 : 90) / plotWidth));
          return i % every === Math.floor(every / 2) && <text key={c.time} x={xAt(i)} y={H - 8} fill={INK} fontSize="12" textAnchor="middle">
            {drawn === "H4" || drawn === "D1" ? pakistanDay(c.time) : drawn === "H1" ? `${pakistanDay(c.time)}, ${pakistanTime(c.time)}` : pakistanTime(c.time)}</text>;
        })}
        {hover!==null && <line x1={L+(hover+.5)*dx} x2={L+(hover+.5)*dx} y1={T} y2={H-B} stroke={INK}/>}
        <rect x={L} y={T} width={plotWidth} height={H-T-B} fill="transparent" onMouseMove={e=>{const rect=e.currentTarget.getBoundingClientRect();const fraction=(e.clientX-rect.left)/rect.width;setHover(Math.max(0,Math.min(plotted.length-1,Math.floor(fraction*plotted.length))))}} />
      </svg>
    </>}
    <div className="gold-chart-footer"><span>{loading ? `Loading ${period} candles…`
      : error ? "The last refresh did not arrive. Trying again."
      : `${sourceLabel}, closed candles, Pakistan time`}</span>{!usingBackup && !notice && visibleSignals.length > 0 && <label>Show signal <select value={activeSignal?.event_id ?? ""} onChange={e=>setSelected(e.target.value)}><option value="">Latest</option>{visibleSignals.map(s=><option key={s.event_id} value={s.event_id}>{s.direction}, {new Intl.DateTimeFormat("en-PK", { timeZone: "Asia/Karachi", dateStyle: "short", timeStyle: "short" }).format(new Date(s.detection_timestamp))}</option>)}</select></label>}</div>
    {usingBackup && <p className="gold-chart-note">OANDA midpoint prices and EMA crossovers are for shadow observation.</p>}
  </section>;
}
