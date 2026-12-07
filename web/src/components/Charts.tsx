// One time-series chart for every page (weight, balance, blood pressure, blood sugar,
// symptoms, lab results), drawn as SVG.
//
// Mark specs (dataviz skill): 2px round lines; dots r=4 with a 2px white ring; bars at most
// 12px wide with a 4px rounded data end and a square baseline; hairline solid grid; text in
// ink tokens, never the series color. Hover/focus: a crosshair snaps to the nearest date on
// line charts and one tooltip lists every series there; bars are their own (wider) hit
// targets. Arrow keys move the same readout. Every chart also has a table view on its page.
// Colors: green #1B8A5F / amber #D9892B and green / violet #7A4FC9 pass the palette
// validator (CVD and normal-vision separation); amber's low contrast is covered by bar
// direction, labels, and the table view.
import { useEffect, useId, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent, type RefObject } from "react";

export const GREEN = "#1B8A5F";
export const AMBER = "#D9892B";
export const VIOLET = "#7A4FC9";
const SLATE = "#5A6B63";
const GRID = "#E4EEE8";
const BAND = "#E3F1E9";

export type Point = { t: number; y: number; color?: string };
export type Series = { name: string; color: string; points: Point[]; line?: boolean; endLabel?: (p: Point) => string };
export type Bar = { t: number; y: number; color: string };
export type Rule = { y: number; label: string };
export type TipRow = { value: string; name: string; color?: string };
export type Tip = { title: string; rows: TipRow[] };

type Props = {
  label: string; // accessible name: what the chart shows
  start: number; // ms
  end: number;
  yMin: number;
  yMax: number;
  yFormat?: (v: number) => string;
  yTicks?: number[];
  series?: Series[];
  bars?: Bar[];
  band?: { lo: number; hi: number };
  rules?: Rule[];
  zeroLine?: boolean;
  tip: (t: number) => Tip | null;
  xFormat?: "day" | "month";
  height?: number;
};

const PAD = { top: 16, right: 44, bottom: 26, left: 44 };

export function niceTicks(min: number, max: number, count = 4): number[] {
  const span = max - min || 1;
  const raw = span / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? raw;
  const out: number[] = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

function useWidth(): [RefObject<HTMLDivElement>, number] {
  const ref = useRef<HTMLDivElement>(null);
  const [w, setW] = useState(600);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setW(Math.max(240, Math.round(e.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, w];
}

const fmtDay = (t: number) => new Date(t).toLocaleDateString("en-US", { month: "short", day: "numeric" });
const fmtMonth = (t: number) => new Date(t).toLocaleDateString("en-US", { month: "short", year: "numeric" });

export function TimeChart(p: Props) {
  const [ref, width] = useWidth();
  const height = p.height ?? 220;
  const id = useId();
  const innerW = width - PAD.left - PAD.right;
  const innerH = height - PAD.top - PAD.bottom;
  const x = (t: number) => PAD.left + ((t - p.start) / (p.end - p.start || 1)) * innerW;
  const y = (v: number) => PAD.top + (1 - (v - p.yMin) / (p.yMax - p.yMin || 1)) * innerH;
  const yFmt = p.yFormat ?? ((v: number) => v.toLocaleString("en-US"));
  const ticks = p.yTicks ?? niceTicks(p.yMin, p.yMax);
  const xs = useMemo(() => {
    const all = new Set<number>();
    for (const s of p.series ?? []) for (const pt of s.points) all.add(pt.t);
    for (const b of p.bars ?? []) all.add(b.t);
    return [...all].sort((a, b) => a - b);
  }, [p.series, p.bars]);
  const [active, setActive] = useState<number | null>(null);
  const xTicks = useMemo(() => {
    const n = Math.max(2, Math.min(5, Math.floor(innerW / 90)));
    return Array.from({ length: n }, (_, i) => p.start + ((p.end - p.start) * i) / (n - 1));
  }, [p.start, p.end, innerW]);
  const fmtX = p.xFormat === "month" ? fmtMonth : fmtDay;

  const nearest = (px: number) => {
    let best = -1;
    let dist = Infinity;
    xs.forEach((t, i) => {
      const d = Math.abs(x(t) - px);
      if (d < dist) {
        dist = d;
        best = i;
      }
    });
    return best >= 0 && dist < 48 ? best : null;
  };
  const onMove = (e: PointerEvent<SVGRectElement>) => {
    const box = (e.currentTarget.ownerSVGElement as SVGSVGElement).getBoundingClientRect();
    setActive(nearest(((e.clientX - box.left) / box.width) * width));
  };
  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (!xs.length) return;
    if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
      e.preventDefault();
      const step = e.key === "ArrowRight" ? 1 : -1;
      setActive((a) => (a === null ? (step > 0 ? 0 : xs.length - 1) : Math.min(xs.length - 1, Math.max(0, a + step))));
    } else if (e.key === "Escape") setActive(null);
  };

  const at = active !== null ? xs[active] : null;
  const tip = at !== null ? p.tip(at) : null;
  const barW = Math.max(4, Math.min(12, (innerW / Math.max(1, (p.end - p.start) / 86_400_000)) * 0.55));
  const zero = y(Math.max(p.yMin, Math.min(p.yMax, 0)));
  const tipLeft = at !== null ? x(at) : 0;

  return (
    <div className="chart" ref={ref} tabIndex={0} role="group" aria-label={`${p.label}. Use the arrow keys to read values.`} onKeyDown={onKey} onBlur={() => setActive(null)}>
      <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
        <defs>
          <clipPath id={`clip${id}`}>
            <rect x={PAD.left} y={PAD.top - 6} width={innerW} height={innerH + 12} />
          </clipPath>
        </defs>
        {p.band && (
          <rect
            x={PAD.left}
            width={innerW}
            y={y(Math.min(p.yMax, p.band.hi))}
            height={Math.max(0, y(Math.max(p.yMin, p.band.lo)) - y(Math.min(p.yMax, p.band.hi)))}
            fill={BAND}
          />
        )}
        {ticks.map((v) => (
          <g key={v}>
            <line x1={PAD.left} x2={PAD.left + innerW} y1={y(v)} y2={y(v)} stroke={GRID} strokeWidth={1} />
            <text x={PAD.left - 8} y={y(v)} dy="0.32em" textAnchor="end" className="tick">
              {yFmt(v)}
            </text>
          </g>
        ))}
        {xTicks.map((t, i) => (
          <text key={t} x={x(t)} y={height - 6} textAnchor={i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"} className="tick">
            {fmtX(t)}
          </text>
        ))}
        {p.zeroLine && <line x1={PAD.left} x2={PAD.left + innerW} y1={zero} y2={zero} stroke="#C9D9D0" strokeWidth={1} />}
        {(p.rules ?? []).map((r) => (
          <g key={r.label}>
            <line x1={PAD.left} x2={PAD.left + innerW} y1={y(r.y)} y2={y(r.y)} stroke={SLATE} strokeWidth={1} />
            <text x={PAD.left + 4} y={y(r.y) - 5} className="rule-label">
              {r.label}
            </text>
          </g>
        ))}
        <g clipPath={`url(#clip${id})`}>
          {(p.bars ?? []).map((b) => {
            const top = y(Math.max(0, b.y));
            const bottom = y(Math.min(0, b.y));
            const h = Math.max(1, bottom - top);
            const r = Math.min(4, h, barW / 2);
            const up = b.y >= 0;
            const bx = x(b.t) - barW / 2;
            // 4px rounded at the data end, square at the zero baseline.
            const d = up
              ? `M${bx},${bottom}V${top + r}Q${bx},${top} ${bx + r},${top}H${bx + barW - r}Q${bx + barW},${top} ${bx + barW},${top + r}V${bottom}Z`
              : `M${bx},${top}V${bottom - r}Q${bx},${bottom} ${bx + r},${bottom}H${bx + barW - r}Q${bx + barW},${bottom} ${bx + barW},${bottom - r}V${top}Z`;
            return <path key={b.t} d={d} fill={b.color} opacity={at === null || at === b.t ? 1 : 0.55} />;
          })}
          {at !== null && !p.bars?.length && <line x1={x(at)} x2={x(at)} y1={PAD.top} y2={PAD.top + innerH} stroke={SLATE} strokeWidth={1} />}
          {(p.series ?? []).map((s) =>
            s.line === false || s.points.length < 2 ? null : (
              <polyline
                key={s.name}
                points={s.points.map((pt) => `${x(pt.t)},${y(pt.y)}`).join(" ")}
                fill="none"
                stroke={s.color}
                strokeWidth={2}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            ),
          )}
          {(p.series ?? []).flatMap((s) =>
            s.points.map((pt) => (
              <circle key={`${s.name}-${pt.t}-${pt.y}`} cx={x(pt.t)} cy={y(pt.y)} r={at === pt.t ? 5.5 : 4} fill={pt.color ?? s.color} stroke="#fff" strokeWidth={2} />
            )),
          )}
        </g>
        {(p.series ?? []).map((s) => {
          const last = s.points[s.points.length - 1];
          return last && s.endLabel ? (
            <text key={s.name} x={Math.min(x(last.t) + 8, width - 2)} y={y(last.y)} dy="0.32em" className="end-label" textAnchor={x(last.t) + 40 > width ? "end" : "start"}>
              {s.endLabel(last)}
            </text>
          ) : null;
        })}
        <rect
          x={PAD.left}
          y={PAD.top}
          width={innerW}
          height={innerH}
          fill="transparent"
          onPointerMove={onMove}
          onPointerLeave={() => setActive(null)}
          style={{ cursor: xs.length ? "crosshair" : "default" }}
        />
      </svg>
      {tip && (
        <div className="chart-tip" style={{ left: Math.min(Math.max(tipLeft, 90), width - 90) }} role="status">
          <div className="tip-title">{tip.title}</div>
          {tip.rows.map((r) => (
            <div key={r.name} className="tip-row">
              {r.color && <i style={{ background: r.color }} />}
              <b>{r.value}</b>
              <span>{r.name}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/** A legend that mirrors the marks: short line keys for lines, swatches for bars/bands. */
export function Legend({ items }: { items: { label: string; color: string; kind?: "line" | "swatch" | "band" | "rule" }[] }) {
  return (
    <div className="legend">
      {items.map((it) => (
        <span key={it.label}>
          <i className={`key ${it.kind ?? "swatch"}`} style={it.kind === "band" ? { background: BAND } : it.kind === "rule" ? { borderColor: SLATE } : { background: it.color }} />
          {it.label}
        </span>
      ))}
    </div>
  );
}

export const DAY_MS = 86_400_000;
/** A local-noon timestamp for an ISO date (date-only strings parse as UTC midnight). */
export function noon(iso: string, time?: string): number {
  const [yy, mm, dd] = iso.slice(0, 10).split("-").map(Number);
  if (time) {
    const [h, m] = time.split(":").map(Number);
    return new Date(yy, mm - 1, dd, h || 0, m || 0).getTime();
  }
  return new Date(yy, mm - 1, dd, 12).getTime();
}

