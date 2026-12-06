// Blood pressure, blood sugar and a symptom diary. Each reading comes back classified by the
// API (inquiry.vitals: AHA blood pressure categories, usual blood sugar targets), so this page
// converts units and draws. Red only for the severe-reading guidance.
import { useState, type FormEvent, type ReactNode } from "react";
import { AMBER, DAY_MS, GREEN, Legend, noon, TimeChart, VIOLET } from "../components/Charts";
import { Back, Card, CardTitle, DataTable, ErrorText, Fine, Icon, Kpi, lastSession, None, PageHead, Pill, useToast, type Tone } from "../components/ui";
import { request, useAction, useApi } from "../lib/api";
import { addDays, localDate, MG_DL_PER_MMOL, today } from "../lib/format";
import type { Level, Reading } from "../lib/types";

const TIMING: Record<string, string> = { fasting: "Fasting", before_meal: "Before a meal", after_meal: "1–2 h after a meal", bedtime: "Bedtime", other: "Other" };
const TONE: Record<string, Tone> = { ok: "ok", watch: "wait", high: "wait", urgent: "bad" };
const DAYS = 30;
type GUnit = "mg/dL" | "mmol/L";

const showG = (mg: number, u: GUnit) => (u === "mmol/L" ? (mg / MG_DL_PER_MMOL).toFixed(1) : mg.toFixed(0));
const LevelPill = ({ level }: { level?: Level }) => (level ? <Pill tone={TONE[level.tone] ?? "wait"}>{level.label}</Pill> : null);
function when(r: Reading): string {
  const label = r.date === today() ? "Today" : localDate(r.date).toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" });
  return r.time ? `${label} ${r.time}` : label;
}
const at = (r: Reading) => noon(r.date, r.time);
const tipTitle = (t: number) => new Date(t).toLocaleString("en-US", { weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
const nowTime = () => {
  const d = new Date();
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
};

function Alert({ readings, unit }: { readings: Reading[]; unit: GUnit }) {
  const recent = addDays(today(), -1);
  const out: ReactNode[] = [];
  for (const kind of ["bp", "glucose"] as const) {
    const latest = [...readings].reverse().find((r) => r.kind === kind);
    if (!latest?.level || latest.level.tone !== "urgent" || latest.date < recent) continue;
    const value = kind === "bp" ? `${latest.systolic}/${latest.diastolic} mmHg` : `${showG(latest.mg_dl ?? 0, unit)} ${unit}`;
    out.push(
      <div className="alarm-card" role="alert" key={kind}>
        <b>
          {latest.level.label}: {value}
        </b>
        <span>{latest.level.advice}</span>
      </div>,
    );
  }
  return <>{out}</>;
}

function Tiles({ readings, unit }: { readings: Reading[]; unit: GUnit }) {
  const since = addDays(today(), -13);
  const recent = readings.filter((r) => r.date >= since);
  const bp = recent.filter((r) => r.kind === "bp");
  const sugar = recent.filter((r) => r.kind === "glucose");
  const sym = recent.filter((r) => r.kind === "symptom");
  const avg = (xs: number[]) => Math.round(xs.reduce((a, b) => a + b, 0) / xs.length);
  const counts = new Map<string, number>();
  for (const r of sym) {
    const k = (r.symptom ?? "").replace(/^./, (c) => c.toUpperCase());
    counts.set(k, (counts.get(k) ?? 0) + 1);
  }
  const top = [...counts.entries()].sort((a, b) => b[1] - a[1])[0];
  const lastBp = bp[bp.length - 1];
  const lastG = sugar[sugar.length - 1];
  return (
    <div className="kpis k3">
      {lastBp ? (
        <Kpi
          label="Blood pressure"
          value={`${lastBp.systolic}/${lastBp.diastolic}`}
          unit="mmHg"
          sub={
            <>
              <LevelPill level={lastBp.level} /> 14-day average {avg(bp.map((r) => r.systolic ?? 0))}/{avg(bp.map((r) => r.diastolic ?? 0))}
            </>
          }
        />
      ) : (
        <Kpi label="Blood pressure" value="—" sub="No readings in the last 14 days" />
      )}
      {lastG ? (
        <Kpi
          label="Blood sugar"
          value={showG(lastG.mg_dl ?? 0, unit)}
          unit={unit}
          sub={
            <>
              <LevelPill level={lastG.level} /> {TIMING[lastG.timing ?? "other"]}
            </>
          }
        />
      ) : (
        <Kpi label="Blood sugar" value="—" sub="No readings in the last 14 days" />
      )}
      {top ? <Kpi label="Symptom diary" value={sym.length} unit="entries" sub={`Most often: ${top[0]} (${top[1]}×)`} /> : <Kpi label="Symptom diary" value="—" sub="Nothing logged in the last 14 days" />}
    </div>
  );
}

function ReadingRow({ r, unit }: { r: Reading; unit: GUnit }) {
  const toast = useToast();
  const act = useAction();
  const main =
    r.kind === "bp"
      ? `${r.systolic}/${r.diastolic} mmHg${r.pulse ? ` · pulse ${r.pulse}` : ""}`
      : r.kind === "glucose"
        ? `${showG(r.mg_dl ?? 0, unit)} ${unit} · ${TIMING[r.timing ?? "other"].toLowerCase()}`
        : `${r.symptom} · ${r.severity}/10`;
  return (
    <div className="entry">
      <div className="text">
        {main} <LevelPill level={r.level} />
        <small>
          {when(r)}
          {r.note ? ` · ${r.note}` : ""}
        </small>
      </div>
      <button
        type="button"
        className="icon-btn remove"
        aria-label="Remove this reading"
        title="Remove"
        disabled={act.busy}
        onClick={async () => {
          const ok = await act.run(() => request("DELETE", `/api/me/trackers/${r.id}`));
          if (ok !== undefined) toast("Removed");
        }}
      >
        <Icon name="close" />
      </button>
    </div>
  );
}

function List({ rows, unit, empty }: { rows: Reading[]; unit: GUnit; empty: string }) {
  if (!rows.length) return <None>{empty}</None>;
  return (
    <>
      {rows
        .slice(-12)
        .reverse()
        .map((r) => (
          <ReadingRow key={r.id} r={r} unit={unit} />
        ))}
      {rows.length > 12 && <None>{rows.length - 12} older readings are in the table below.</None>}
    </>
  );
}

function WhenFields({ day, time, setDay, setTime }: { day: string; time: string; setDay: (v: string) => void; setTime: (v: string) => void }) {
  return (
    <>
      <label className="field">
        Date
        <input type="date" value={day} min={addDays(today(), -365)} max={today()} onChange={(e) => e.target.value && setDay(e.target.value)} />
      </label>
      <label className="field">
        Time
        <input type="time" value={time} onChange={(e) => setTime(e.target.value)} />
      </label>
    </>
  );
}

function AddForm({ kind, unit, known }: { kind: "bp" | "glucose" | "symptom"; unit: GUnit; known: string[] }) {
  const toast = useToast();
  const [a, setA] = useState("");
  const [b, setB] = useState("");
  const [c, setC] = useState("");
  const [timing, setTiming] = useState("fasting");
  const [severity, setSeverity] = useState(4);
  const [day, setDay] = useState(today());
  const [time, setTime] = useState(nowTime());
  const [note, setNote] = useState("");
  const act = useAction();
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    let path = "";
    let body: Record<string, unknown> = { day, time, note };
    let done = "";
    if (kind === "bp") {
      if (!a || !b) return void act.run(() => Promise.reject(new Error("Enter both numbers.")));
      path = "/api/me/trackers/bp";
      body = { ...body, systolic: Number(a), diastolic: Number(b), pulse: c ? Number(c) : null };
      done = "Blood pressure added";
    } else if (kind === "glucose") {
      if (!a) return void act.run(() => Promise.reject(new Error("Enter your blood sugar.")));
      const mg = unit === "mmol/L" ? Number(a) * MG_DL_PER_MMOL : Number(a);
      path = "/api/me/trackers/glucose";
      body = { ...body, mg_dl: +mg.toFixed(1), timing };
      done = "Blood sugar added";
    } else {
      if (!a.trim()) return void act.run(() => Promise.reject(new Error("Say which symptom.")));
      path = "/api/me/trackers/symptom";
      body = { ...body, symptom: a.trim(), severity };
      done = "Added to your diary";
    }
    const ok = await act.run(() => request("POST", path, body, "Couldn't save that. Please check the values and try again."));
    if (ok !== undefined) {
      setA("");
      setB("");
      setC("");
      setNote("");
      setTime(nowTime());
      toast(done);
    }
  };
  return (
    <form className="stack" onSubmit={submit}>
      {kind === "bp" && (
        <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(110px, 1fr))" }}>
          <label className="field" title="Systolic">
            Top number
            <input type="number" min={50} max={300} value={a} onChange={(e) => setA(e.target.value)} placeholder="120" />
          </label>
          <label className="field" title="Diastolic">
            Bottom number
            <input type="number" min={30} max={200} value={b} onChange={(e) => setB(e.target.value)} placeholder="80" />
          </label>
          <label className="field">
            Pulse
            <input type="number" min={20} max={250} value={c} onChange={(e) => setC(e.target.value)} placeholder="optional" />
          </label>
          <WhenFields day={day} time={time} setDay={setDay} setTime={setTime} />
        </div>
      )}
      {kind === "glucose" && (
        <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(130px, 1fr))" }}>
          <label className="field">
            Blood sugar ({unit})
            <input type="number" step={unit === "mmol/L" ? 0.1 : 1} min={unit === "mmol/L" ? 0.6 : 10} max={unit === "mmol/L" ? 44 : 800} value={a} onChange={(e) => setA(e.target.value)} placeholder={unit === "mmol/L" ? "5.5" : "100"} />
          </label>
          <label className="field">
            When
            <select value={timing} onChange={(e) => setTiming(e.target.value)}>
              {Object.entries(TIMING).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
            </select>
          </label>
          <WhenFields day={day} time={time} setDay={setDay} setTime={setTime} />
        </div>
      )}
      {kind === "symptom" && (
        <div className="grid" style={{ gridTemplateColumns: "repeat(auto-fit, minmax(130px, 1fr))" }}>
          <label className="field">
            Symptom
            <input value={a} onChange={(e) => setA(e.target.value)} maxLength={80} placeholder={known.length ? known.slice(0, 3).join(", ") : "e.g. headache, knee pain, cough"} list="known-symptoms" />
            <datalist id="known-symptoms">
              {known.map((k) => (
                <option key={k} value={k} />
              ))}
            </datalist>
          </label>
          <label className="field">
            How bad: {severity}/10
            <input type="range" min={0} max={10} value={severity} onChange={(e) => setSeverity(Number(e.target.value))} style={{ accentColor: "var(--pine)", minHeight: 40 }} />
          </label>
          <WhenFields day={day} time={time} setDay={setDay} setTime={setTime} />
        </div>
      )}
      <label className="field">
        Note (optional)
        <input value={note} onChange={(e) => setNote(e.target.value)} maxLength={200} placeholder={kind === "bp" ? "e.g. after a walk, left arm" : kind === "glucose" ? "e.g. after pasta dinner" : "What helped or made it worse?"} />
      </label>
      <div>
        <button type="submit" className="btn primary" disabled={act.busy}>
          <Icon name="add" /> {kind === "symptom" ? "Add to diary" : "Add reading"}
        </button>
      </div>
      <ErrorText>{act.error}</ErrorText>
    </form>
  );
}

function BpChart({ rows, start, end }: { rows: Reading[]; start: number; end: number }) {
  const sys = rows.map((r) => ({ t: at(r), y: r.systolic ?? 0 }));
  const dia = rows.map((r) => ({ t: at(r), y: r.diastolic ?? 0 }));
  const all = [...sys, ...dia].map((p) => p.y);
  const byT = new Map(rows.map((r) => [at(r), r]));
  return (
    <>
      <Legend
        items={[
          { label: "Top number (systolic)", color: GREEN, kind: "line" },
          { label: "Bottom number (diastolic)", color: VIOLET, kind: "line" },
          { label: "130/80, where stage 1 starts", color: "", kind: "rule" },
        ]}
      />
      <TimeChart
        label="Blood pressure over the last 30 days: top and bottom numbers in mmHg"
        start={start}
        end={end}
        yMin={Math.min(60, Math.min(...all) - 5)}
        yMax={Math.max(150, Math.max(...all) + 5)}
        rules={[
          { y: 130, label: "130" },
          { y: 80, label: "80" },
        ]}
        series={[
          { name: "Top (systolic)", color: GREEN, points: sys },
          { name: "Bottom (diastolic)", color: VIOLET, points: dia },
        ]}
        tip={(t) => {
          const r = byT.get(t);
          return r
            ? {
                title: tipTitle(t),
                rows: [
                  { value: `${r.systolic}/${r.diastolic} mmHg`, name: "Reading" },
                  { value: r.level?.label ?? "", name: "Range" },
                ],
              }
            : null;
        }}
      />
    </>
  );
}

function GlucoseChart({ rows, start, end, unit }: { rows: Reading[]; start: number; end: number; unit: GUnit }) {
  const conv = (v: number) => (unit === "mmol/L" ? +(v / MG_DL_PER_MMOL).toFixed(1) : Math.round(v));
  const pts = rows.map((r) => ({ t: at(r), y: conv(r.mg_dl ?? 0), color: r.level?.tone === "ok" ? GREEN : AMBER }));
  const byT = new Map(rows.map((r) => [at(r), r]));
  const top = Math.max(...pts.map((p) => p.y), conv(200)) * 1.08;
  return (
    <>
      <Legend
        items={[
          { label: `${showG(70, unit)}–${showG(130, unit)} before meals`, color: "", kind: "band" },
          { label: `${showG(180, unit)} after meals`, color: "", kind: "rule" },
          { label: "In the usual range for its timing", color: GREEN },
          { label: `Outside it (${unit})`, color: AMBER },
        ]}
      />
      <TimeChart
        label={`Blood sugar over the last 30 days in ${unit}`}
        start={start}
        end={end}
        yMin={0}
        yMax={top}
        band={{ lo: conv(70), hi: conv(130) }}
        rules={[{ y: conv(180), label: `${showG(180, unit)} after meals` }]}
        series={[{ name: "Blood sugar", color: "#C9D9D0", points: pts }]}
        tip={(t) => {
          const r = byT.get(t);
          return r
            ? {
                title: tipTitle(t),
                rows: [
                  { value: `${showG(r.mg_dl ?? 0, unit)} ${unit}`, name: TIMING[r.timing ?? "other"], color: r.level?.tone === "ok" ? GREEN : AMBER },
                  { value: r.level?.label ?? "", name: "Range" },
                ],
              }
            : null;
        }}
      />
    </>
  );
}

function SymptomChart({ rows, start, end }: { rows: Reading[]; start: number; end: number }) {
  const pts = rows.map((r) => ({ t: at(r), y: r.severity ?? 0 }));
  const byT = new Map(rows.map((r) => [at(r), r]));
  return (
    <TimeChart
      label="Symptom severity from 0 to 10 over the last 30 days"
      start={start}
      end={end}
      yMin={0}
      yMax={10}
      yTicks={[0, 5, 10]}
      series={[{ name: "Severity", color: GREEN, points: pts }]}
      tip={(t) => {
        const r = byT.get(t);
        return r ? { title: tipTitle(t), rows: [{ value: `${r.severity}/10`, name: r.symptom ?? "", color: GREEN }, ...(r.note ? [{ value: "", name: r.note }] : [])] } : null;
      }}
    />
  );
}

export default function Trackers() {
  const toast = useToast();
  const { data } = useApi<{ readings: Reading[] }>("/api/me/trackers?days=366");
  const [tab, setTab] = useState<"bp" | "glucose" | "symptom">("bp");
  const [unit, setUnit] = useState<GUnit>("mg/dL");
  const [pick, setPick] = useState("All");
  const [sure, setSure] = useState(false);
  const del = useAction();
  const readings = data?.readings ?? [];
  const since = addDays(today(), -(DAYS - 1));
  const shown = readings.filter((r) => r.date >= since);
  const end = noon(today()) + DAY_MS / 2;
  const start = noon(since) - DAY_MS / 2;
  const diary = readings.filter((r) => r.kind === "symptom");
  const cap = (s: string) => s.replace(/^./, (c) => c.toUpperCase());
  const names = [...new Set(diary.map((r) => cap(r.symptom ?? "")))].sort();
  const matches = (r: Reading) => pick === "All" || cap(r.symptom ?? "") === pick;
  const of = (k: Reading["kind"]) => readings.filter((r) => r.kind === k);

  return (
    <>
      <Back hasConversation={Boolean(lastSession())} />
      <PageHead eyebrow="Your trackers" title="Blood pressure, blood sugar, and symptoms">
        Log readings you take at home. The app shows which range each one is in, and your AI care team can look at them when you ask, or when they help answer a question.
      </PageHead>
      {!data ? (
        <div className="boot">Loading your readings…</div>
      ) : (
        <>
          <Alert readings={readings} unit={unit} />
          <Tiles readings={readings} unit={unit} />
          <div className="tabs" role="tablist">
            {(
              [
                ["bp", "Blood pressure"],
                ["glucose", "Blood sugar"],
                ["symptom", "Symptom diary"],
              ] as const
            ).map(([k, label]) => (
              <button key={k} type="button" role="tab" aria-selected={tab === k} onClick={() => setTab(k)}>
                {label}
              </button>
            ))}
          </div>

          {tab === "bp" && (
            <div role="tabpanel">
              <Card>
                <CardTitle note={`last ${DAYS} days`}>Blood pressure</CardTitle>
                {shown.some((r) => r.kind === "bp") ? <BpChart rows={shown.filter((r) => r.kind === "bp")} start={start} end={end} /> : <None>Add a reading to see your trend.</None>}
              </Card>
              <Card>
                <CardTitle>Add a reading</CardTitle>
                <AddForm kind="bp" unit={unit} known={[]} />
              </Card>
              <Card>
                <CardTitle>Recent readings</CardTitle>
                <List rows={of("bp")} unit={unit} empty="No readings yet." />
              </Card>
              <DataTable
                summary="Show every reading as a table"
                columns={["Date", "Time", "Systolic", "Diastolic", "Pulse", "Range", "Note"]}
                rows={of("bp").reverse().map((r) => [r.date, r.time, r.systolic, r.diastolic, r.pulse, r.level?.label, r.note])}
              />
              <Fine className="spaced">
                Ranges follow the American Heart Association. Sit quietly for 5 minutes before measuring, with your arm supported at heart level. One high reading isn't a diagnosis:
                your doctor looks at the pattern.
              </Fine>
            </div>
          )}

          {tab === "glucose" && (
            <div role="tabpanel">
              <div className="seg" role="group" aria-label="Blood sugar units" style={{ marginBottom: 12 }}>
                {(["mg/dL", "mmol/L"] as const).map((u) => (
                  <button key={u} type="button" aria-pressed={unit === u} onClick={() => setUnit(u)}>
                    {u}
                  </button>
                ))}
              </div>
              <Card>
                <CardTitle note={`last ${DAYS} days`}>Blood sugar</CardTitle>
                {shown.some((r) => r.kind === "glucose") ? (
                  <GlucoseChart rows={shown.filter((r) => r.kind === "glucose")} start={start} end={end} unit={unit} />
                ) : (
                  <None>Add a reading to see your trend.</None>
                )}
              </Card>
              <Card>
                <CardTitle>Add a reading</CardTitle>
                <AddForm key={unit} kind="glucose" unit={unit} known={[]} />
              </Card>
              <Card>
                <CardTitle>Recent readings</CardTitle>
                <List rows={of("glucose")} unit={unit} empty="No readings yet." />
              </Card>
              <DataTable
                summary="Show every reading as a table"
                columns={["Date", "Time", `Blood sugar (${unit})`, "When", "Range", "Note"]}
                rows={of("glucose").reverse().map((r) => [r.date, r.time, showG(r.mg_dl ?? 0, unit), TIMING[r.timing ?? "other"], r.level?.label, r.note])}
              />
              <Fine className="spaced">
                The colors use common targets for adults with diabetes: up to 130 mg/dL (7.2 mmol/L) when fasting or before a meal, and under 180 (10 mmol/L) one to two hours
                after. Below 70 (3.9 mmol/L) is low. Your own targets may differ, so follow the plan from your care team.
              </Fine>
            </div>
          )}

          {tab === "symptom" && (
            <div role="tabpanel">
              {names.length > 0 && (
                <div className="chips-pick" role="group" aria-label="Symptom">
                  {["All", ...names].map((n) => (
                    <button key={n} type="button" aria-pressed={pick === n} onClick={() => setPick(n)}>
                      {n}
                    </button>
                  ))}
                </div>
              )}
              <Card>
                <CardTitle note={`last ${DAYS} days`}>Severity</CardTitle>
                {shown.some((r) => r.kind === "symptom" && matches(r)) ? (
                  <SymptomChart rows={shown.filter((r) => r.kind === "symptom" && matches(r))} start={start} end={end} />
                ) : (
                  <None>Add an entry to see how it changes.</None>
                )}
              </Card>
              <Card>
                <CardTitle>Add an entry</CardTitle>
                <AddForm kind="symptom" unit={unit} known={names} />
              </Card>
              <Card>
                <CardTitle>Recent entries</CardTitle>
                <List rows={diary.filter(matches)} unit={unit} empty="Nothing logged yet." />
              </Card>
              <DataTable
                summary="Show every reading as a table"
                columns={["Date", "Time", "Symptom", "Severity (0–10)", "Note"]}
                rows={[...diary].reverse().map((r) => [r.date, r.time, r.symptom, r.severity, r.note])}
              />
            </div>
          )}

          <details className="more">
            <summary>Delete tracker data</summary>
            <div className="inner">
              <label className="check">
                <input type="checkbox" checked={sure} onChange={(e) => setSure(e.target.checked)} />
                Yes, delete every blood pressure, blood sugar, and symptom entry
              </label>
              <div style={{ marginTop: 8 }}>
                <button
                  type="button"
                  className="btn danger"
                  disabled={!sure || del.busy}
                  onClick={async () => {
                    const ok = await del.run(() => request("DELETE", "/api/me/trackers"));
                    if (ok !== undefined) {
                      setSure(false);
                      toast("Tracker data deleted");
                    }
                  }}
                >
                  <Icon name="delete" /> Delete all tracker data
                </button>
              </div>
              <ErrorText>{del.error}</ErrorText>
            </div>
          </details>
        </>
      )}
    </>
  );
}
