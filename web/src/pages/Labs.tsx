// Lab results over time: the same test across every report. The API matches tests
// conservatively (same name or printed abbreviation, same unit, never converted), so a chart
// never mixes mg/dL with mmol/L. Points carry their report and page.
import { useState } from "react";
import { AMBER, DAY_MS, GREEN, Legend, noon, TimeChart } from "../components/Charts";
import { Back, Card, CardTitle, DataTable, Fine, Icon, lastSession, None, PageHead, Pill } from "../components/ui";
import { useApi } from "../lib/api";
import { fullDate } from "../lib/format";
import { go, startConversation } from "../lib/router";
import type { Document, LabPoint, LabSeries } from "../lib/types";

const FLAGS: Record<string, string> = { high: "High", low: "Low", abnormal: "Abnormal", normal: "In range", unknown: "" };
const flagged = (p: LabPoint) => ["high", "low", "abnormal"].includes(p.flag);
const label = (s: LabSeries) => (s.unit ? `${s.name} (${s.unit})` : s.name);

function Overview({ series }: { series: LabSeries[] }) {
  return (
    <div>
      {series.map((s) => {
        const latest = s.latest;
        const flag = FLAGS[latest.flag] ?? "";
        let change: string;
        if (s.change === null) change = `${s.points.length} result${s.points.length === 1 ? "" : "s"}`;
        else {
          const arrow = s.change > 0 ? "↑" : s.change < 0 ? "↓" : "→";
          const numeric = s.points.filter((p) => p.value !== null);
          const before = numeric[numeric.length - 2];
          change = `${arrow} ${Math.abs(s.change)} since ${before ? fullDate(before.date) : "the last report"}`;
        }
        return (
          <div className="lab-row" key={s.key}>
            <span>{s.name}</span>
            <b>
              {latest.text} <small>{s.unit}</small>
            </b>
            {flag ? <Pill tone={flagged(latest) ? "wait" : "ok"}>{flag}</Pill> : <span />}
            <small>
              {change} · {fullDate(latest.date)}
            </small>
          </div>
        );
      })}
    </div>
  );
}

function LabChart({ s }: { s: LabSeries }) {
  const points = s.points.filter((p) => p.value !== null);
  const first = noon(points[0].date);
  const last = noon(points[points.length - 1].date);
  const pad = Math.max(14 * DAY_MS, (last - first) / 10);
  const values = [...points.map((p) => p.value as number), ...[s.low, s.high].filter((v): v is number => v !== null)];
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const margin = (hi - lo) * 0.15 || Math.abs(hi) * 0.1 || 1;
  const yMin = lo >= 0 ? Math.max(0, lo - margin) : lo - margin;
  const yMax = hi + margin * 1.8;
  const byT = new Map(points.map((p) => [noon(p.date), p]));
  const rng = s.latest.reference_range;
  const span = last - first;
  return (
    <>
      <Legend
        items={[
          ...(rng ? [{ label: `Reference range ${rng} (newest report)`, color: "", kind: "band" as const }] : []),
          { label: "In range", color: GREEN },
          { label: "Outside the range", color: AMBER },
        ]}
      />
      <TimeChart
        label={`${label(s)} across your reports`}
        start={first - pad}
        end={last + pad}
        yMin={yMin}
        yMax={yMax}
        xFormat={span > 120 * DAY_MS ? "month" : "day"}
        band={s.low !== null || s.high !== null ? { lo: s.low ?? yMin, hi: s.high ?? yMax } : undefined}
        series={[
          {
            name: s.name,
            color: "#C9D9D0",
            points: points.map((p) => ({ t: noon(p.date), y: p.value as number, color: flagged(p) ? AMBER : GREEN })),
            endLabel: () => `${s.latest.text} ${s.unit}`.trim(),
          },
        ]}
        tip={(t) => {
          const p = byT.get(t);
          return p
            ? {
                title: fullDate(p.date),
                rows: [
                  { value: `${p.text} ${s.unit}`.trim(), name: FLAGS[p.flag] || "Not marked", color: flagged(p) ? AMBER : GREEN },
                  { value: `p. ${p.page}`, name: p.filename },
                ],
              }
            : null;
        }}
      />
    </>
  );
}

export default function Labs() {
  const { data } = useApi<{ series: LabSeries[] }>("/api/me/labs");
  const docs = useApi<Document[]>("/api/documents").data ?? [];
  const series = data?.series ?? [];
  const charted = series.filter((s) => s.numeric >= 1);
  const [pick, setPick] = useState<string>("");
  const s = charted.find((x) => x.key === pick) ?? charted[0];
  const ready = docs.filter((d) => d.status === "ready").length;
  const trends = series.filter((x) => x.numeric >= 2).length;
  return (
    <>
      <Back hasConversation={Boolean(lastSession())} />
      <PageHead
        eyebrow="Your lab results"
        title="Lab results over time"
        meta={series.length ? `${series.length} tests from ${ready} report${ready === 1 ? "" : "s"}; ${trends} with more than one result.` : undefined}
      >
        Every result from the lab reports you've attached, test by test, so you can see how a value has changed. Ask the AI Results Guide about any of them.
      </PageHead>
      {!data ? (
        <div className="boot">Loading your results…</div>
      ) : !series.length ? (
        <Card>
          <CardTitle>No lab results yet</CardTitle>
          <None>Attach a lab report (PDF) with the paperclip button in a conversation. Once it's read, its results appear here, and a second report of the same tests draws a trend.</None>
          <button type="button" className="btn primary" onClick={() => go({ view: "chat" })}>
            <Icon name="add" /> Start a conversation
          </button>
        </Card>
      ) : (
        <>
          <Card>
            {s ? (
              <>
                <label className="field" style={{ maxWidth: 420, marginBottom: 10 }}>
                  Test
                  <select value={s.key} onChange={(e) => setPick(e.target.value)}>
                    {charted.map((x) => (
                      <option key={x.key} value={x.key}>
                        {label(x)}
                      </option>
                    ))}
                  </select>
                </label>
                <LabChart key={s.key} s={s} />
                <DataTable
                  summary="Show these results as a table"
                  columns={["Date", "Result", "Reference range", "Flag", "Report", "Page"]}
                  rows={[...s.points].reverse().map((p) => [p.date, `${p.text} ${s.unit}`.trim(), p.reference_range, FLAGS[p.flag], p.filename, p.page])}
                />
                <button
                  type="button"
                  className="btn ghost"
                  style={{ marginTop: 8 }}
                  onClick={() => startConversation({ text: `How has my ${s.name} changed across my reports?`, agent: "report" })}
                >
                  <Icon name="forum" /> Ask the AI Results Guide about {s.name}
                </button>
              </>
            ) : (
              <None>None of your results are numbers that can be charted.</None>
            )}
          </Card>
          <Card>
            <CardTitle>All tests</CardTitle>
            <Overview series={series} />
          </Card>
          <Fine className="spaced">
            Tests are matched by name and unit only, and values aren't converted between units. Different labs can use different methods and reference ranges, so small changes, or
            changes between labs, may not mean much. Your doctor can tell you which changes matter.
          </Fine>
          <button type="button" className="btn ghost" onClick={() => go({ view: "data" })}>
            <Icon name="description" /> Manage reports
          </button>
        </>
      )}
    </>
  );
}
