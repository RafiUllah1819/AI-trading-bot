"use client";

export type DayResult = { date: string; label: string; pnl: number; trades: number };

const money = (value: number) => `${value > 0 ? "+" : value < 0 ? "-" : ""}$${Math.abs(value).toLocaleString(undefined, {
  minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;

/** A round step that splits the range into about four parts. */
const roundStep = (range: number) => {
  const rough = range / 4;
  const power = 10 ** Math.floor(Math.log10(rough));
  return ([1, 2, 5, 10].find(size => size * power >= rough) ?? 10) * power;
};

/** Profit or loss per day: up from the zero line for a profit, down for a loss. */
export default function DayBars({ days, label }: { days: DayResult[]; label: string }) {
  if (days.length === 0) return <p className="signal-footnote">No closed trades yet.</p>;
  const most = Math.max(...days.map(day => day.pnl), 0);
  const least = Math.min(...days.map(day => day.pnl), 0);
  const step = roundStep(Math.max(most - least, 1));
  const top = Math.ceil(most / step) * step;
  const bottom = Math.floor(least / step) * step;
  const span = Math.max(top - bottom, step);
  const at = (value: number) => (value - bottom) / span * 100;
  const ticks = Array.from({ length: Math.round(span / step) + 1 }, (_, index) => bottom + index * step);
  const isZero = (tick: number) => Math.abs(tick) < step / 2;
  const every = Math.ceil(days.length / 8);
  return <div className="day-bars" role="group" aria-label={label}>
    <div className="day-bars-plot">
      {ticks.map(tick => <div key={tick} className={`day-tick ${isZero(tick) ? "zero" : ""}`} style={{ bottom: `${at(tick)}%` }}>
        <span>{isZero(tick) ? "$0" : `${tick < 0 ? "-" : ""}$${Number(Math.abs(tick).toFixed(2)).toLocaleString()}`}</span></div>)}
      <div className="day-columns">{days.map((day, index) => {
        const height = Math.abs(day.pnl) / span * 100;
        const trades = `${day.trades} ${day.trades === 1 ? "trade" : "trades"}`;
        const edge = index < days.length / 3 ? "start" : index >= days.length * 2 / 3 ? "end" : "";
        return <div key={day.date} className="day-column" tabIndex={0} role="img"
          aria-label={`${day.label}: ${money(day.pnl)}, ${trades}`}>
          <i className={day.pnl < 0 ? "loss" : "gain"}
            style={{ height: `${height}%`, bottom: `${day.pnl < 0 ? at(0) - height : at(0)}%` }} />
          <span className={`day-tip ${edge}`} aria-hidden="true"><strong>{money(day.pnl)}</strong>{day.label} · {trades}</span>
        </div>;
      })}</div>
    </div>
    <div className="day-labels" aria-hidden="true">{days.map((day, index) =>
      <span key={day.date}>{(days.length - 1 - index) % every === 0 ? day.label : ""}</span>)}</div>
  </div>;
}
