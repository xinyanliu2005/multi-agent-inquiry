// Dates, numbers, and units. All calorie and range arithmetic happens in the API; these
// only convert units and format.

export const KG_PER_LB = 0.45359237;
export const MG_DL_PER_MMOL = 18.016;

/** "2026-12-05" as a local date (not UTC midnight, which shows a day early in the US). */
export function localDate(iso: string): Date {
  const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
  return new Date(y, (m || 1) - 1, d || 1, 12);
}

export function isoDay(d: Date): string {
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

export function today(): string {
  return isoDay(new Date());
}

export function addDays(iso: string, n: number): string {
  const d = localDate(iso);
  d.setDate(d.getDate() + n);
  return isoDay(d);
}

export function shortDate(iso: string | null | undefined): string {
  if (!iso) return "";
  const d = iso.length > 10 ? new Date(iso) : localDate(iso);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

export function longDay(iso: string): string {
  return localDate(iso).toLocaleDateString("en-US", { weekday: "long", month: "long", day: "numeric" });
}

export function fullDate(iso: string): string {
  return localDate(iso).toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

export function kcal(n: number | null | undefined): string {
  return n === null || n === undefined ? "—" : n.toLocaleString("en-US").replace("-", "−");
}

export function signed(n: number): string {
  const s = Math.abs(n).toLocaleString("en-US");
  return n > 0 ? `+${s}` : n < 0 ? `−${s}` : "0";
}

export type Units = "imperial" | "metric";
export const unitLabel = (u: Units) => (u === "imperial" ? "lb" : "kg");
export const toUnits = (kg: number, u: Units) => (u === "imperial" ? kg / KG_PER_LB : kg);
export const fromUnits = (v: number, u: Units) => (u === "imperial" ? v * KG_PER_LB : v);

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;
}

/** A reply as one plain line for previews: no Markdown markers, cut at a word. */
export function plain(text: string, limit = 320): string {
  const flat = text.replace(/[*_`#>]+/g, "").split(/\s+/).join(" ").trim();
  if (flat.length <= limit) return flat;
  const cut = flat.slice(0, limit);
  return cut.slice(0, cut.lastIndexOf(" ")) + "…";
}
