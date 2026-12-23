"use client";

import {
  ChartCandlestick, Clock3, FlaskConical, Layers, LayoutDashboard, Menu, Radio, ShieldCheck, TrendingUp, Wallet, X,
  type LucideIcon,
} from "lucide-react";
import { useEffect, useState, useSyncExternalStore } from "react";

type NavItem = { id: string; label: string; icon: LucideIcon; children?: { id: string; label: string }[] };

const navGroups: { label: string | null; items: NavItem[] }[] = [
  { label: null, items: [
    { id: "home", label: "Home", icon: LayoutDashboard },
    { id: "trades", label: "Trades", icon: Wallet, children: [
      { id: "shadow", label: "Shadow trades" },
      { id: "portfolio", label: "Portfolio trades" },
      { id: "xm", label: "XM demo trades" },
    ] },
    { id: "signals", label: "Signals", icon: Radio },
    { id: "strategies", label: "Strategies", icon: Layers },
    { id: "chart", label: "Chart", icon: ChartCandlestick },
  ] },
  { label: "Results", items: [
    { id: "performance", label: "Performance", icon: TrendingUp },
    { id: "trial", label: "Entry-hour trial", icon: Clock3 },
  ] },
  { label: "More", items: [
    { id: "research", label: "Research", icon: FlaskConical },
    { id: "status", label: "Bot status", icon: ShieldCheck },
  ] },
];

const pages = navGroups.flatMap(group => group.items);

const watchHash = (notify: () => void) => {
  window.addEventListener("hashchange", notify);
  return () => window.removeEventListener("hashchange", notify);
};

/** The open page lives in the address, so refresh and the back button keep your place. */
export function useRoute() {
  const hash = useSyncExternalStore(watchHash, () => window.location.hash, () => "");
  const [id, sub = ""] = hash.replace(/^#\/?/, "").split("/");
  const page = pages.find(item => item.id === id) ?? pages[0];
  const child = page.children?.find(item => item.id === sub) ?? page.children?.[0];
  return { page: page.id, title: child?.label ?? page.label, sub: child?.id ?? (page.id === id ? sub : "") };
}

export function Sidebar({ page, sub, connected, status, openTrades }: {
  page: string; sub: string; connected: boolean | null; status: string; openTrades: Record<string, number>;
}) {
  const [open, setOpen] = useState(false);
  useEffect(() => setOpen(false), [page, sub]);
  useEffect(() => {
    if (!open) return;
    const close = (event: KeyboardEvent) => { if (event.key === "Escape") setOpen(false); };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [open]);
  return <>
    <div className="mobile-bar">
      <button type="button" className="icon-button" aria-expanded={open} aria-controls="sidebar"
        aria-label={open ? "Close menu" : "Open menu"} onClick={() => setOpen(value => !value)}>
        {open ? <X size={20} /> : <Menu size={20} />}</button>
      <span className="brand"><i aria-hidden="true" />GoldBot</span>
    </div>
    {open && <div className="sidebar-backdrop" onClick={() => setOpen(false)} />}
    <aside id="sidebar" className={`sidebar ${open ? "open" : ""}`}>
      <a className="brand" href="#home"><i aria-hidden="true" />GoldBot</a>
      <nav aria-label="Main menu">{navGroups.map(group => <div className="nav-group" key={group.label ?? "main"}>
        {group.label && <p>{group.label}</p>}
        {group.items.map(({ id, label, icon: Icon, children }) => <div key={id}>
          <a className={`nav-item ${page === id ? "active" : ""}`} href={`#${id}`}
            aria-current={page === id && !children ? "page" : undefined}>
            <Icon size={18} aria-hidden="true" /><span>{label}</span></a>
          {children && <div className="nav-children">{children.map(item => {
            const here = page === id && sub === item.id;
            return <a key={item.id} className={here ? "active" : ""} href={`#${id}/${item.id}`}
              aria-current={here ? "page" : undefined}>
              <i className={`type-dot ${item.id}`} aria-hidden="true" /><span>{item.label}</span>
              {!!openTrades[item.id] && <em title={`${openTrades[item.id]} open now`}>{openTrades[item.id]}</em>}</a>;
          })}</div>}
        </div>)}
      </div>)}</nav>
      <a className="sidebar-status" href="#status"><span className={`status-dot ${connected == null ? "" : connected ? "ok" : "bad"}`} aria-hidden="true" />
        <span>{connected == null ? "Connecting…" : connected ? "MT5 connected" : "MT5 not connected"}<small>{status}</small></span></a>
    </aside>
  </>;
}
