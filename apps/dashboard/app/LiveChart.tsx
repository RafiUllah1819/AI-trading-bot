"use client";

import { useEffect, useMemo, useState } from "react";

type Candle = {
  time: number; open: number; high: number; low: number; close: number;
  ema_9?: number | null;
  ema_21?: number | null;
  ema_cross?: "BULLISH" | "BEARISH" | null;
};
type Signal = { event_id: string; source_timeframe: string; direction: "BUY" | "SELL" | null; qualification_status: string; detection_timestamp: string; entry: number | null; stop_loss: number | null; take_profit: number | null };
const periods = ["M5", "M15", "M30", "H1", "H4", "D1"] as const;
type Period = typeof periods[number];
const W = 1100, H = 400, L = 12, R = 78, T = 24, B = 36;
const emaLines = [
  { key: "ema_9", label: "EMA 9", color: "#f2c74d" },
  { key: "ema_21", label: "EMA 21", color: "#548eff" },
] as const;
const fmt = (value: number) => Number.isFinite(value) ? value.toFixed(2) : "—";
const pakistanDateTime = (epochSeconds: number) => new Intl.DateTimeFormat("en-PK", {
  timeZone: "Asia/Karachi",
  dateStyle: "medium",
  timeStyle: "short",
}).format(new Date(epochSeconds * 1000));
const pakistanTime = (epochSeconds: number) => new Intl.DateTimeFormat("en-PK", {
  timeZone: "Asia/Karachi",
  hour: "2-digit",
  minute: "2-digit",
}).format(new Date(epochSeconds * 1000));

export default function LiveChart({ api, signals }: { api: string; signals: Signal[] }) {
  const [period, setPeriod] = useState<Period>("M15");
  const [candles, setCandles] = useState<Candle[]>([]);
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
        setCandles(bars); setError(bars.length ? null : "No closed candles available");
      } catch (e) { if (active) { setError(e instanceof Error ? e.message : "Chart unavailable"); setCandles([]); } }
      finally { if (active) setLoading(false); }
    };
    setLoading(true); setCandles([]); setHover(null); fetchBars();
    const interval = window.setInterval(fetchBars, 15000);
    return () => { active = false; window.clearInterval(interval); };
  }, [api, period]);
  const plotted = useMemo(() => candles.slice(-110), [candles]);
  const latestCross = plotted.findLast(c => c.ema_cross);
  const usingBackup = source === "OANDA_PRACTICE";
  const visibleSignals = useMemo(() => usingBackup || notice ? [] : signals.filter(s => s.source_timeframe === period && s.direction && s.qualification_status === "QUALIFIED" && plotted.length > 0 && Date.parse(s.detection_timestamp) / 1000 >= plotted[0].time && Date.parse(s.detection_timestamp) / 1000 <= plotted[plotted.length - 1].time + 4 * 3600), [signals, period, plotted, usingBackup, notice]);
  const activeSignal = visibleSignals.find(s => s.event_id === selected) ?? visibleSignals[0];
  const { y, low, high } = useMemo(() => {
    const values = plotted.flatMap(c => [
      c.high, c.low, ...emaLines.map(line => c[line.key])
        .filter((value): value is number => value != null),
    ]);
    if (activeSignal) for (const v of [activeSignal.entry, activeSignal.stop_loss, activeSignal.take_profit]) if (v !== null) values.push(v);
    const lo = Math.min(...values), hi = Math.max(...values), span = Math.max(hi - lo, 0.01), pad = span * 0.1;
    return { low: lo-pad, high: hi+pad, y: (p: number) => T + (hi + pad - p) / (span + 2*pad) * (H-T-B) };
  }, [plotted, activeSignal]);
  const plotWidth = W-L-R;
  const dx = plotWidth / Math.max(plotted.length,1);
  const xAt = (index: number) => L + (index + 0.5) * dx;
  const current = plotted[hover ?? plotted.length-1];
  const sourceLabel = usingBackup ? "OANDA Practice fallback" : "XM / MT5";
  return <section className="panel gold-chart-panel" aria-label="XAUUSD chart">
    <div className="gold-chart-header"><div><p className="eyebrow">MARKET CHART · READ ONLY</p><h2>XAUUSD <span>{sourceLabel} closed candles</span></h2></div>
      <div className="gold-chart-periods">{periods.map(p => <button key={p} type="button" className={period===p?"active":""} onClick={() => setPeriod(p)}>{p}</button>)}</div></div>
    {error && <p role="alert" className="gold-chart-error">{error}. Check the price feed and dashboard API.</p>}
    {notice && !error && <p role="status" className="gold-chart-note">{notice}</p>}
    {loading && <p className="gold-chart-note">Loading {period} candles…</p>}
    {plotted.length > 0 && <>
      <div className="gold-chart-ohlc">{current ? <>O {fmt(current.open)} · H {fmt(current.high)} · L {fmt(current.low)} · C <strong style={{color:current.close>=current.open?"#53c49a":"#ef6b72"}}>{fmt(current.close)}</strong> · {pakistanDateTime(current.time)} PKT</> : null}</div>
      {period === "M5" && <p className="gold-chart-note">
        {emaLines.map(line => <span key={line.key} style={{color:line.color}}>
          {line.label} {fmt(current?.[line.key] ?? NaN)} ·{" "}
        </span>)}
        {latestCross ? <>Latest cross · <strong>{latestCross.ema_cross} {latestCross.ema_cross === "BULLISH" ? "BUY" : "SELL"}</strong> · {pakistanDateTime(latestCross.time + 300)} PKT (close)</> : "No crossover in view"}
      </p>}
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={period === "M5" ? "5-minute chart with EMA 9 and EMA 21 crossovers" : `${period} broker candlestick chart with qualified research signal levels`} className="gold-chart-svg" onMouseLeave={() => setHover(null)}>
        {Array.from({length:6}, (_,i) => { const price=low+(high-low)*i/5;return <g key={i}><line x1={L} x2={W-R} y1={y(price)} y2={y(price)} stroke="#293039" strokeDasharray="3 5"/><text x={W-R+9} y={y(price)+4} fill="#9ca4ae" fontSize="12">{fmt(price)}</text></g>; })}
        {plotted.map((c,i) => {const x=L+(i+0.5)*dx, color=c.close>=c.open?"#53c49a":"#ef6b72";return <g key={c.time}><line x1={x} x2={x} y1={y(c.high)} y2={y(c.low)} stroke={color} strokeWidth="1.4"/><rect x={x-Math.max(1,dx*.31)} y={Math.min(y(c.open),y(c.close))} width={Math.max(2,dx*.62)} height={Math.max(1.5,Math.abs(y(c.open)-y(c.close)))} fill={color}/></g>;})}
        {period === "M5" && emaLines.map(line => <polyline key={line.key}
          points={plotted.flatMap((c, i) => {
            const price = c[line.key];
            return price == null ? [] : [`${xAt(i)},${y(price)}`];
          }).join(" ")}
          fill="none" stroke={line.color} strokeWidth={1.7}
        />)}
        {period === "M5" && plotted.map((c, i) => {
          if (!c.ema_cross) return null;
          const bullish = c.ema_cross === "BULLISH";
          return <text key={c.time} x={xAt(i)} y={bullish ? y(c.low) + 13 : y(c.high) - 5}
            textAnchor="middle" fill={bullish ? "#53c49a" : "#ef6b72"} fontSize={12}>
            {bullish ? "▲" : "▼"}
          </text>;
        })}
        {activeSignal && ([{label:"ENTRY",v:activeSignal.entry,color:"#d6aa4c"},{label:"SL",v:activeSignal.stop_loss,color:"#ef6b72"},{label:"TP",v:activeSignal.take_profit,color:"#53c49a"}]).filter(x=>x.v!==null).map(line=><g key={line.label}><line x1={L} x2={W-R} y1={y(line.v!)} y2={y(line.v!)} stroke={line.color} strokeDasharray="8 5" strokeWidth="1.5"/><text x={L+7} y={y(line.v!)-5} fill={line.color} fontSize="12">{line.label} {fmt(line.v!)}</text></g>)}
        {plotted.filter((_,i)=>i%Math.max(1,Math.floor(plotted.length/7))===0).map(c=>{const i=plotted.indexOf(c);return <text key={c.time} x={L+(i+.5)*dx} y={H-8} fill="#88929e" fontSize="11" textAnchor="middle">{pakistanTime(c.time)}</text>})}
        {hover!==null && <line x1={L+(hover+.5)*dx} x2={L+(hover+.5)*dx} y1={T} y2={H-B} stroke="#89939e" strokeDasharray="3 4"/>}
        <rect x={L} y={T} width={plotWidth} height={H-T-B} fill="transparent" onMouseMove={e=>{const rect=e.currentTarget.getBoundingClientRect();const fraction=(e.clientX-rect.left)/rect.width;setHover(Math.max(0,Math.min(plotted.length-1,Math.floor(fraction*plotted.length))))}} />
      </svg>
    </>}
    <div className="gold-chart-footer"><span>{sourceLabel} · Pakistan time (PKT) · refresh 15s</span>{!usingBackup && !notice && <label>Qualified signal overlay: <select value={activeSignal?.event_id ?? ""} onChange={e=>setSelected(e.target.value)}><option value="">{visibleSignals.length?"Latest qualified":"No qualified signals"}</option>{visibleSignals.map(s=><option key={s.event_id} value={s.event_id}>{s.direction} · {new Intl.DateTimeFormat("en-PK", { timeZone: "Asia/Karachi", dateStyle: "short", timeStyle: "short" }).format(new Date(s.detection_timestamp))} PKT</option>)}</select></label>}</div>
    {usingBackup && <p className="gold-chart-note">OANDA midpoint prices and EMA crossovers are for shadow observation.</p>}
  </section>;
}
