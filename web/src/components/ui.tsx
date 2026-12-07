// Small shared pieces: icons, cards, stat tiles, pills, page headers, toasts, tables.
import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from "react";
import { go } from "../lib/router";

/** A Material Symbols icon (the subset loaded in index.html). Decorative unless labelled. */
export function Icon({ name, label }: { name: string; label?: string }) {
  return (
    <span className="msi" aria-hidden={label ? undefined : true} aria-label={label} role={label ? "img" : undefined}>
      {name}
    </span>
  );
}

/** A 24×24 stroked line icon (the care team's role icons). */
export function Glyph({ children }: { children: ReactNode }) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true" className="glyph">
      {children}
    </svg>
  );
}

export function Card({ children, className = "", tone }: { children: ReactNode; className?: string; tone?: "allergy" | "danger" }) {
  return <section className={`card ${tone ? `card-${tone}` : ""} ${className}`}>{children}</section>;
}

export function CardTitle({ children, count, note }: { children: ReactNode; count?: number | string; note?: string }) {
  return (
    <h3 className="card-title">
      {children}
      {count !== undefined && count !== "" && <span className="count">{count}</span>}
      {note && <span className="plain">{note}</span>}
    </h3>
  );
}

export function None({ children }: { children: ReactNode }) {
  return <p className="none">{children}</p>;
}

export function Fine({ children, className = "" }: { children: ReactNode; className?: string }) {
  return <p className={`fine ${className}`}>{children}</p>;
}

export function Kpi({ label, value, unit, sub, children }: { label: string; value: ReactNode; unit?: string; sub?: ReactNode; children?: ReactNode }) {
  return (
    <div className="kpi">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">
        {value}
        {unit && <small>{unit}</small>}
      </div>
      {children}
      {sub && <div className="kpi-sub">{sub}</div>}
    </div>
  );
}

export type Tone = "ok" | "wait" | "bad";
export function Pill({ tone, children }: { tone: Tone; children: ReactNode }) {
  return <i className={`pill ${tone}`}>{children}</i>;
}

export function Meter({ share, over = false, label }: { share: number; over?: boolean; label: string }) {
  return (
    <div className={`meter${over ? " over" : ""}`} role="img" aria-label={label}>
      <i style={{ width: `${Math.round(Math.min(1, Math.max(0, share)) * 100)}%` }} />
    </div>
  );
}

export function PageHead({ eyebrow, title, children, meta }: { eyebrow: string; title: string; children?: ReactNode; meta?: ReactNode }) {
  return (
    <header className="page-head">
      <div className="eyebrow">{eyebrow}</div>
      <h1>{title}</h1>
      {children && <p>{children}</p>}
      {meta && <div className="meta">{meta}</div>}
    </header>
  );
}

export function Back({ hasConversation, label }: { hasConversation: boolean; label?: string }) {
  return (
    <button type="button" className="back" onClick={() => go({ view: "chat", sessionId: lastSession() })}>
      <Icon name="arrow_back" />
      {label ?? (hasConversation ? "Back to the conversation" : "Start a conversation")}
    </button>
  );
}

let last: string | null = null;
export const rememberSession = (id: string | null) => {
  last = id;
};
export const lastSession = () => last;

export function ErrorText({ children }: { children: ReactNode }) {
  return children ? (
    <p className="err" role="alert">
      {children}
    </p>
  ) : null;
}

/** A disclosure with a plain table, for the numbers behind a chart. */
export function DataTable({ summary, columns, rows }: { summary: string; columns: string[]; rows: (string | number | null | undefined)[][] }) {
  if (!rows.length) return null;
  return (
    <details className="table-box">
      <summary>{summary}</summary>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              {columns.map((c) => (
                <th key={c} scope="col">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>
                {r.map((v, j) => (
                  <td key={j}>{v === null || v === undefined || v === "" ? "—" : v}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

// --- toasts ------------------------------------------------------------------------------

const ToastCtx = createContext<(msg: string) => void>(() => {});
export const useToast = () => useContext(ToastCtx);

export function ToastHost({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<{ id: number; msg: string }[]>([]);
  const next = useRef(0);
  const show = useCallback((msg: string) => {
    const id = ++next.current;
    setItems((xs) => [...xs, { id, msg }]);
    setTimeout(() => setItems((xs) => xs.filter((x) => x.id !== id)), 3800);
  }, []);
  return (
    <ToastCtx.Provider value={show}>
      {children}
      <div className="toasts" role="status" aria-live="polite">
        {items.map((t) => (
          <div key={t.id} className="toast">
            <Icon name="check" />
            {t.msg}
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  );
}

/** Close on Escape (for drawers and dialogs). */
export function useEscape(active: boolean, onEscape: () => void): void {
  useEffect(() => {
    if (!active) return;
    const fn = (e: KeyboardEvent) => e.key === "Escape" && onEscape();
    window.addEventListener("keydown", fn);
    return () => window.removeEventListener("keydown", fn);
  }, [active, onEscape]);
}
