// Weight and food: plan setup, the daily log, stat tiles, two trend charts, and the
// "Plan tomorrow" hand-off to the AI Nutrition Coach. All calorie arithmetic is the API's
// (inquiry.nutrition.energy); this page converts units and draws.
import { useMemo, useState, type FormEvent } from "react";
import { AMBER, DAY_MS, GREEN, Legend, noon, TimeChart } from "../components/Charts";
import { Back, Card, CardTitle, DataTable, ErrorText, Fine, Icon, Kpi, lastSession, Meter, None, PageHead, useToast } from "../components/ui";
import { request, useAction, useApi } from "../lib/api";
import { addDays, fromUnits, kcal, KG_PER_LB, localDate, longDay, signed, today, toUnits, unitLabel, type Units } from "../lib/format";
import { startConversation } from "../lib/router";
import type { HealthRecord, WeightEntry, WeightOverview, WeightPlan } from "../lib/types";

const MEALS: Record<string, string> = { breakfast: "Breakfast", lunch: "Lunch", dinner: "Dinner", snack: "Snacks" };
const SEX: Record<string, string> = { female: "Female", male: "Male", unspecified: "Prefer not to say" };
const PACE: Record<Units, [number, string][]> = {
  imperial: [
    [0, "Keep my current weight"],
    [0.227, "0.5 lb a week (gentle)"],
    [0.454, "1 lb a week (steady)"],
    [0.68, "1.5 lb a week"],
    [0.907, "2 lb a week (the most we allow)"],
  ],
  metric: [
    [0, "Keep my current weight"],
    [0.25, "0.25 kg a week (gentle)"],
    [0.5, "0.5 kg a week (steady)"],
    [0.75, "0.75 kg a week"],
    [1, "1 kg a week (the most we allow)"],
  ],
};

function defaultMeal(): string {
  const h = new Date().getHours();
  return h < 11 ? "breakfast" : h < 15 ? "lunch" : h < 21 ? "dinner" : "snack";
}

function Tiles({ data, units }: { data: WeightOverview; units: Units }) {
  const { day, plan, latest_weight: latest, change_7d_kg: change } = data;
  const u = unitLabel(units);
  const weightKg = day.weight_kg ?? latest?.kg ?? null;
  let weightSub: React.ReactNode;
  if (change) {
    const good = change < 0 && (plan?.goal_kg ?? 0) < (weightKg ?? 0);
    weightSub = (
      <>
        <span className={good ? "good" : ""}>
          {change < 0 ? "↓" : "↑"} {Math.abs(toUnits(change, units)).toFixed(1)} {u}
        </span>{" "}
        vs 7 days ago
      </>
    );
  } else if (!day.weight_kg && latest) weightSub = `Last logged ${localDate(latest.date).toLocaleDateString("en-US", { month: "short", day: "numeric" })}`;
  else weightSub = weightKg ? "Logged this day" : "Log a weight to see your trend";

  const hasFood = day.food.length > 0;
  const target = day.target;
  const over = target !== null && day.eaten > target;
  const eatenSub = target && hasFood ? (over ? <><span className="warn">↑ {(day.eaten - target).toLocaleString()} over</span> a {target.toLocaleString()} kcal target</> : `of a ${target.toLocaleString()} kcal target`) : target ? `Target ${target.toLocaleString()} kcal` : "Log your weight to get a target";
  const burntSub = day.burnt !== null ? `${kcal(day.maintenance)} baseline + ${kcal(day.exercised)} exercise` : "Needs a weight to calculate";
  let balanceValue = "—";
  let balanceSub = "Log food to see your balance";
  if (day.balance !== null) {
    const amount = Math.abs(day.balance) / 7700 / (units === "imperial" ? KG_PER_LB : 1);
    const kind = day.balance < 0 ? "Deficit" : day.balance > 0 ? "Surplus" : "Even";
    const soFar = day.date === today() && kind !== "Even" ? " so far" : "";
    balanceValue = signed(day.balance);
    balanceSub = `${kind}${soFar} · about ${amount.toFixed(2)} ${u}`;
  }
  return (
    <div className="kpis">
      <Kpi label="Weight" value={weightKg ? toUnits(weightKg, units).toFixed(1) : "—"} unit={weightKg ? u : undefined} sub={weightSub} />
      <Kpi label="Eaten" value={kcal(hasFood ? day.eaten : null)} unit="kcal" sub={eatenSub}>
        {target && hasFood ? <Meter share={day.eaten / target} over={over} label={`${day.eaten} of ${target} kcal`} /> : null}
      </Kpi>
      <Kpi label="Burnt" value={kcal(day.burnt)} unit="kcal" sub={burntSub} />
      <Kpi label="Balance" value={balanceValue} unit={day.balance !== null ? "kcal" : undefined} sub={balanceSub} />
    </div>
  );
}

function LogEntry({ e }: { e: WeightEntry }) {
  const toast = useToast();
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState(String(e.kcal ?? 0));
  const act = useAction();
  let detail = "";
  if (e.kind === "food" && e.items?.length) {
    detail = "AI estimate: " + e.items.map((i) => `${i.name} (${i.portion}) ${i.kcal}`).join(" · ");
    if (e.confidence === "low") detail += " · rough guess";
  } else if (e.kind === "exercise" && e.activity) detail = `${e.activity} · ${e.minutes} min · at your weight`;
  else if (e.source === "entered") detail = "Entered by you";
  if (editing)
    return (
      <div className="entry">
        <form
          onSubmit={async (ev) => {
            ev.preventDefault();
            const ok = await act.run(() => request("PATCH", `/api/me/weight/entries/${e.id}`, { kcal: Math.round(Number(value)) }));
            if (ok !== undefined) {
              setEditing(false);
              toast("Calories updated");
            }
          }}
        >
          <input className="text" type="number" min={0} max={5000} step={10} value={value} onChange={(x) => setValue(x.target.value)} aria-label="Calories" autoFocus />
          <button type="submit" className="btn primary" disabled={act.busy}>
            Save
          </button>
          <button type="button" className="btn" onClick={() => setEditing(false)}>
            Cancel
          </button>
          <ErrorText>{act.error}</ErrorText>
        </form>
      </div>
    );
  return (
    <div className="entry">
      <div className="text">
        {e.text}
        {detail && <small>{detail}</small>}
      </div>
      <span className="amount">{kcal(e.kcal)}</span>
      <button type="button" className="icon-btn" onClick={() => setEditing(true)} aria-label={`Edit calories for ${e.text}`} title="Edit calories">
        <Icon name="edit" />
      </button>
      <button
        type="button"
        className="icon-btn remove"
        aria-label={`Remove ${e.text}`}
        title="Remove"
        onClick={async () => {
          const ok = await act.run(() => request("DELETE", `/api/me/weight/entries/${e.id}`));
          if (ok !== undefined) toast("Removed");
        }}
      >
        <Icon name="close" />
      </button>
    </div>
  );
}

function FoodCard({ data, day }: { data: WeightOverview; day: string }) {
  const toast = useToast();
  const food = data.day.food;
  const [meal, setMeal] = useState(defaultMeal());
  const [text, setText] = useState("");
  const [typed, setTyped] = useState("");
  const act = useAction();
  const add = async (e: FormEvent) => {
    e.preventDefault();
    if (!text.trim()) return;
    const body: Record<string, unknown> = { meal, text };
    if (typed !== "") body.kcal = Math.round(Number(typed));
    const r = await act.run(() => request<{ kcal: number }>("POST", `/api/me/weight/days/${day}/food`, body, "Couldn't add that. Please try again."));
    if (r) {
      setText("");
      setTyped("");
      toast(`Added to ${MEALS[meal].toLowerCase()} · ${r.kcal.toLocaleString()} kcal`);
    }
  };
  return (
    <Card>
      <CardTitle count={food.length ? `${kcal(data.day.eaten)} kcal` : undefined}>Food</CardTitle>
      {!food.length && <None>Nothing logged for this day yet. Describe what you ate; the AI estimates the calories and you can change them.</None>}
      {Object.entries(MEALS).map(([key, label]) => {
        const items = food.filter((f) => f.meal === key);
        if (!items.length) return null;
        const total = items.reduce((n, f) => n + (f.kcal ?? 0), 0);
        return (
          <div key={key}>
            <div className="meal">
              {label}
              <span>{total.toLocaleString()} kcal</span>
            </div>
            {items.map((f) => (
              <LogEntry key={f.id} e={f} />
            ))}
          </div>
        );
      })}
      <form className="stack add-row" onSubmit={add}>
        <div className="grid" style={{ gridTemplateColumns: "minmax(0,1.2fr) minmax(0,3fr)" }}>
          <label className="field">
            Meal
            <select value={meal} onChange={(e) => setMeal(e.target.value)}>
              {Object.entries(MEALS).map(([k, v]) => (
                <option key={k} value={k}>
                  {v}
                </option>
              ))}
            </select>
          </label>
          <label className="field">
            What did you eat?
            <input value={text} onChange={(e) => setText(e.target.value)} placeholder="e.g. 2 eggs and toast with butter" maxLength={300} />
          </label>
        </div>
        <div className="inline">
          <label className="field" style={{ maxWidth: 200 }}>
            Calories (optional)
            <input type="number" min={0} max={5000} step={10} value={typed} onChange={(e) => setTyped(e.target.value)} placeholder="AI estimates" />
          </label>
          <button type="submit" className="btn primary" disabled={act.busy || !text.trim()}>
            {act.busy ? "Estimating calories…" : "Add"}
          </button>
        </div>
        <ErrorText>{act.error}</ErrorText>
      </form>
    </Card>
  );
}

function WeightCard({ data, day, units }: { data: WeightOverview; day: string; units: Units }) {
  const toast = useToast();
  const logged = data.day.weight_kg;
  const prefill = logged ?? data.latest_weight?.kg ?? null;
  const [value, setValue] = useState(prefill ? toUnits(prefill, units).toFixed(1) : "");
  const act = useAction();
  return (
    <Card>
      <CardTitle>Weight</CardTitle>
      <form
        className="inline"
        onSubmit={async (e) => {
          e.preventDefault();
          if (!value) return;
          const ok = await act.run(() => request("PUT", `/api/me/weight/days/${day}/weight`, { weight_kg: +fromUnits(Number(value), units).toFixed(2) }));
          if (ok !== undefined) toast("Weight saved");
        }}
      >
        <label className="field">
          Weight ({unitLabel(units)})
          <input type="number" step={0.1} min={units === "imperial" ? 50 : 25} max={units === "imperial" ? 770 : 350} value={value} onChange={(e) => setValue(e.target.value)} placeholder={units === "imperial" ? "e.g. 165.0" : "e.g. 75.0"} />
        </label>
        <button type="submit" className="btn primary" disabled={act.busy || !value}>
          Save
        </button>
      </form>
      <ErrorText>{act.error}</ErrorText>
      <None>{logged ? "Logged for this day." : "Not logged for this day yet."}</None>
    </Card>
  );
}

function ExerciseCard({ data, day }: { data: WeightOverview; day: string }) {
  const toast = useToast();
  const items = data.day.exercise;
  const [text, setText] = useState("");
  const [typed, setTyped] = useState("");
  const act = useAction();
  return (
    <Card>
      <CardTitle count={items.length ? `${kcal(data.day.exercised)} kcal` : undefined}>Exercise</CardTitle>
      {!items.length && <None>Optional. Workouts are added on top of your baseline.</None>}
      {items.map((x) => (
        <LogEntry key={x.id} e={x} />
      ))}
      <form
        className="stack add-row"
        onSubmit={async (e) => {
          e.preventDefault();
          if (!text.trim()) return;
          const body: Record<string, unknown> = { text };
          if (typed !== "") body.kcal = Math.round(Number(typed));
          const r = await act.run(() => request<{ kcal: number }>("POST", `/api/me/weight/days/${day}/exercise`, body, "Couldn't add that. Please try again."));
          if (r) {
            setText("");
            setTyped("");
            toast(`Exercise added · ${r.kcal.toLocaleString()} kcal`);
          }
        }}
      >
        <label className="field">
          Activity
          <input value={text} onChange={(e) => setText(e.target.value)} placeholder="e.g. 30 min brisk walk" maxLength={300} />
        </label>
        <div className="inline">
          <label className="field">
            Calories (optional)
            <input type="number" min={0} max={3000} step={10} value={typed} onChange={(e) => setTyped(e.target.value)} placeholder="AI estimates" />
          </label>
          <button type="submit" className="btn" disabled={act.busy || !text.trim()}>
            {act.busy ? "Estimating…" : "Add"}
          </button>
        </div>
        <ErrorText>{act.error}</ErrorText>
      </form>
    </Card>
  );
}

function Trends({ data, units }: { data: WeightOverview; units: Units }) {
  const trend = data.trend;
  const u = unitLabel(units);
  const start = noon(trend[0].date) - DAY_MS / 2;
  const end = noon(trend[trend.length - 1].date) + DAY_MS / 2;
  const weights = trend.filter((t) => t.weight_kg !== null).map((t) => ({ t: noon(t.date), y: +toUnits(t.weight_kg as number, units).toFixed(1) }));
  const days = trend.filter((t) => t.balance !== null);
  const byT = useMemo(() => new Map(trend.map((t) => [noon(t.date), t])), [trend]);
  const goal = +toUnits(data.plan!.goal_kg, units).toFixed(1);
  const pad = units === "imperial" ? 2 : 1;
  const ws = weights.map((w) => w.y);
  const yMin = Math.floor(Math.min(...ws, goal) - pad);
  const yMax = Math.ceil(Math.max(...ws, goal) + pad);
  const bal = days.map((d) => d.balance as number);
  const bMax = Math.max(100, ...bal.map(Math.abs));
  const dateTitle = (t: number) => new Date(t).toLocaleDateString("en-US", { weekday: "short", month: "short", day: "numeric" });
  return (
    <>
      <div className="cards">
        <Card>
          <CardTitle note={`last 30 days, ${u}`}>Weight</CardTitle>
          {!weights.length ? (
            <None>Log your weight to see the trend.</None>
          ) : (
            <TimeChart
              label={`Weight over the last 30 days, in ${u}, with your goal of ${goal} ${u}`}
              start={start}
              end={end}
              yMin={yMin}
              yMax={yMax}
              yFormat={(v) => v.toFixed(0)}
              rules={[{ y: goal, label: `Goal ${goal} ${u}` }]}
              series={[{ name: "Weight", color: GREEN, points: weights, endLabel: (p) => `${p.y.toFixed(1)}` }]}
              tip={(t) => {
                const w = weights.find((x) => x.t === t);
                return w ? { title: dateTitle(t), rows: [{ value: `${w.y.toFixed(1)} ${u}`, name: "Weight", color: GREEN }] } : null;
              }}
            />
          )}
        </Card>
        <Card>
          <CardTitle note="kcal">Daily balance</CardTitle>
          <Legend
            items={[
              { label: "Deficit (ate less than you burnt)", color: GREEN },
              { label: "Surplus", color: AMBER },
            ]}
          />
          {!days.length ? (
            <None>Log food to see each day's balance.</None>
          ) : (
            <TimeChart
              label="Daily calorie balance over the last 30 days: below zero is a deficit, above zero a surplus"
              start={start}
              end={end}
              yMin={-bMax * 1.1}
              yMax={bMax * 1.1}
              zeroLine
              bars={days.map((d) => ({ t: noon(d.date), y: d.balance as number, color: (d.balance as number) < 0 ? GREEN : AMBER }))}
              tip={(t) => {
                const d = byT.get(t);
                if (!d || d.balance === null) return null;
                return {
                  title: dateTitle(t),
                  rows: [
                    { value: `${signed(d.balance)} kcal`, name: d.balance < 0 ? "Deficit" : "Surplus", color: d.balance < 0 ? GREEN : AMBER },
                    { value: kcal(d.eaten), name: "Eaten" },
                    { value: kcal(d.burnt), name: "Burnt" },
                  ],
                };
              }}
            />
          )}
        </Card>
      </div>
      <DataTable
        summary="Show these numbers as a table"
        columns={["Date", `Weight (${u})`, "Eaten (kcal)", "Burnt (kcal)", "Balance (kcal)"]}
        rows={[...trend].reverse().map((t) => [t.date, t.weight_kg !== null ? toUnits(t.weight_kg, units).toFixed(1) : null, t.balance !== null ? kcal(t.eaten) : null, kcal(t.burnt), t.balance !== null ? signed(t.balance) : null])}
      />
    </>
  );
}

function PlanForm({ data, record }: { data: WeightOverview; record?: HealthRecord }) {
  const toast = useToast();
  const plan = data.plan;
  const first = !plan;
  const recordSex = (record?.sections.find((s) => s.section === "sex")?.entries[0]?.text ?? "").toLowerCase();
  const [units, setUnits] = useState<Units>(plan?.units ?? "imperial");
  const inches = plan ? plan.height_cm / 2.54 : 0;
  const [feet, setFeet] = useState(plan ? String(Math.floor(inches / 12)) : "");
  const [inch, setInch] = useState(plan ? (inches % 12).toFixed(1) : "");
  const [cm, setCm] = useState(plan ? String(plan.height_cm) : "");
  const [birth, setBirth] = useState(plan ? String(plan.birth_year) : "");
  const [sex, setSex] = useState<WeightPlan["sex"]>(plan?.sex ?? (recordSex.includes("female") ? "female" : recordSex.includes("male") ? "male" : "female"));
  const [activity, setActivity] = useState(plan?.activity ?? "light");
  const [current, setCurrent] = useState("");
  const [goal, setGoal] = useState(plan ? toUnits(plan.goal_kg, plan.units).toFixed(1) : "");
  const paces = PACE[units];
  const startPace = plan?.pace_kg_week ?? (units === "imperial" ? 0.454 : 0.5);
  const [pace, setPace] = useState(paces.reduce((best, p) => (Math.abs(p[0] - startPace) < Math.abs(best[0] - startPace) ? p : best))[0]);
  const [screening, setScreening] = useState(Boolean(plan?.screening_ok));
  const act = useAction();
  const u = unitLabel(units);
  const switchUnits = (next: Units) => {
    if (next === units) return;
    const conv = (v: string) => (v ? toUnits(fromUnits(Number(v), units), next).toFixed(1) : "");
    setGoal(conv(goal));
    setCurrent(conv(current));
    if (next === "metric" && feet) setCm(String(Math.round((Number(feet) * 12 + Number(inch || 0)) * 2.54)));
    if (next === "imperial" && cm) {
      const i = Number(cm) / 2.54;
      setFeet(String(Math.floor(i / 12)));
      setInch((i % 12).toFixed(1));
    }
    const near = PACE[next].reduce((best, p) => (Math.abs(p[0] - pace) < Math.abs(best[0] - pace) ? p : best));
    setPace(near[0]);
    setUnits(next);
  };
  const save = async (e: FormEvent) => {
    e.preventDefault();
    const heightCm = units === "imperial" ? (feet ? (Number(feet) * 12 + Number(inch || 0)) * 2.54 : 0) : Number(cm);
    if (!heightCm || !birth || !goal) {
      act.run(() => Promise.reject(new Error("Please fill in height, birth year, and goal weight.")));
      return;
    }
    const ok = await act.run(async () => {
      await request("PUT", "/api/me/weight/plan", {
        height_cm: +heightCm.toFixed(1),
        birth_year: Number(birth),
        sex,
        activity,
        goal_kg: +fromUnits(Number(goal), units).toFixed(2),
        pace_kg_week: pace,
        units,
        screening_ok: screening,
      });
      if (current) await request("PUT", `/api/me/weight/days/${today()}/weight`, { weight_kg: +fromUnits(Number(current), units).toFixed(2) });
      return true;
    });
    if (ok) toast(first ? "Plan saved" : "Plan updated");
  };
  const labels = data.activity_labels ?? {};
  return (
    <form className="stack" onSubmit={save}>
      <div className="seg" role="group" aria-label="Units">
        <button type="button" aria-pressed={units === "imperial"} onClick={() => switchUnits("imperial")}>
          Pounds, feet and inches
        </button>
        <button type="button" aria-pressed={units === "metric"} onClick={() => switchUnits("metric")}>
          Kilograms, centimeters
        </button>
      </div>
      <div className="grid g3">
        {units === "imperial" ? (
          <>
            <label className="field">
              Height (feet)
              <input type="number" min={3} max={8} value={feet} onChange={(e) => setFeet(e.target.value)} placeholder="e.g. 5" />
            </label>
            <label className="field">
              and inches
              <input type="number" min={0} max={11.9} step={0.5} value={inch} onChange={(e) => setInch(e.target.value)} placeholder="e.g. 6" />
            </label>
          </>
        ) : (
          <label className="field" style={{ gridColumn: "span 2" }}>
            Height (cm)
            <input type="number" min={100} max={250} value={cm} onChange={(e) => setCm(e.target.value)} placeholder="e.g. 168" />
          </label>
        )}
        <label className="field">
          Birth year
          <input type="number" min={1900} max={new Date().getFullYear()} value={birth} onChange={(e) => setBirth(e.target.value)} placeholder="e.g. 1982" />
        </label>
      </div>
      <div className="grid g2">
        <label className="field">
          Sex (for the calorie formula)
          <select value={sex} onChange={(e) => setSex(e.target.value as WeightPlan["sex"])}>
            {Object.entries(SEX).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
        </label>
        <label className="field">
          Daily activity, not counting workouts
          <select value={activity} onChange={(e) => setActivity(e.target.value)}>
            {Object.entries(labels).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="grid g3">
        {(first || !data.latest_weight) && (
          <label className="field">
            Current weight ({u})
            <input type="number" step={0.1} min={25} max={770} value={current} onChange={(e) => setCurrent(e.target.value)} placeholder={units === "imperial" ? "e.g. 165.0" : "e.g. 75.0"} />
          </label>
        )}
        <label className="field">
          Goal weight ({u})
          <input type="number" step={0.1} min={25} max={770} value={goal} onChange={(e) => setGoal(e.target.value)} placeholder={units === "imperial" ? "e.g. 150.0" : "e.g. 68.0"} />
        </label>
        <label className="field">
          Pace
          <select value={pace} onChange={(e) => setPace(Number(e.target.value))}>
            {paces.map(([v, label]) => (
              <option key={v} value={v}>
                {label}
              </option>
            ))}
          </select>
        </label>
      </div>
      {data.min_goal_kg && (
        <Fine>
          Lowest goal for your height: {toUnits(data.min_goal_kg, units).toFixed(1)} {u} (BMI 18.5).
        </Fine>
      )}
      <label className="check">
        <input type="checkbox" checked={screening} onChange={(e) => setScreening(e.target.checked)} />
        None of these apply to me: pregnant or breastfeeding, an eating disorder now or in the past, under 18.
      </label>
      <div>
        <button type="submit" className="btn primary" disabled={act.busy}>
          <Icon name="check" /> {first ? "Save my plan" : "Update my plan"}
        </button>
      </div>
      <ErrorText>{act.error}</ErrorText>
    </form>
  );
}

function Footer() {
  return (
    <Fine className="spaced">
      Calories are estimates. Targets never go below 1,200 kcal a day (1,500 for men or if sex isn't given) or more than 1,000 below your baseline, and goals stay at a healthy
      weight for your height. If you have a medical condition, take medicines affected by diet, or have had an eating disorder, talk to your doctor or a registered dietitian
      before changing how you eat.
    </Fine>
  );
}

export default function Weight() {
  const toast = useToast();
  const [day, setDay] = useState(today());
  const isToday = day === today();
  const { data } = useApi<WeightOverview>(isToday ? "/api/me/weight" : `/api/me/weight?day=${day}`);
  const record = useApi<HealthRecord>("/api/me/record").data;
  const [sure, setSure] = useState(false);
  const del = useAction();
  const head = (
    <>
      <Back hasConversation={Boolean(lastSession())} />
      <PageHead eyebrow="Your weight plan" title="Weight and food">
        Log your weight and what you eat each day. The app works out the calories you burn and your daily balance, and your AI Nutrition Coach can suggest what to eat tomorrow.
      </PageHead>
    </>
  );
  if (!data) return <>{head}<div className="boot">Loading…</div></>;
  if (!data.plan)
    return (
      <>
        {head}
        <Card>
          <CardTitle>Set up your plan</CardTitle>
          <None>Your height, age, sex, and daily activity give your baseline calorie burn. Your goal and pace set a daily target that never goes below a safe minimum.</None>
          <PlanForm data={data} record={record} />
        </Card>
        <Footer />
      </>
    );
  const units = data.plan.units;
  const which = isToday ? `today (${longDay(day)})` : longDay(day);
  const target = data.day.target;
  return (
    <>
      {head}
      <div className="inline" style={{ marginBottom: 12 }}>
        <label className="field" style={{ maxWidth: 220 }}>
          Day
          <input type="date" value={day} min={addDays(today(), -365)} max={today()} onChange={(e) => e.target.value && setDay(e.target.value)} />
        </label>
        {!isToday && (
          <button type="button" className="btn ghost" onClick={() => setDay(today())}>
            Back to today
          </button>
        )}
      </div>
      <Tiles data={data} units={units} />
      <div className="cards c32">
        <div className="col">
          <FoodCard key={`f-${day}`} data={data} day={day} />
        </div>
        <div className="col">
          <WeightCard key={`w-${day}-${data.day.weight_kg}-${units}`} data={data} day={day} units={units} />
          <ExerciseCard key={`x-${day}`} data={data} day={day} />
        </div>
      </div>
      <div className="cta">
        <div>
          <div className="cta-t">What should I eat tomorrow?</div>
          <div className="cta-s">
            Your AI Nutrition Coach reviews {which} and suggests meals{target ? ` that add up to about ${target.toLocaleString()} kcal.` : "."} It checks your health record for
            allergies first.
          </div>
        </div>
        <button
          type="button"
          className="btn primary"
          onClick={() => startConversation({ text: `Please review my food and exercise for ${which} and suggest what I should eat tomorrow.`, agent: "nutrition" })}
        >
          <Icon name="restaurant" /> Plan tomorrow
        </button>
      </div>
      <Trends data={data} units={units} />
      <details className="more">
        <summary>Plan settings</summary>
        <div className="inner">
          <PlanForm key={JSON.stringify(data.plan)} data={data} record={record} />
          <hr style={{ border: 0, borderTop: "1px solid var(--line-soft)", margin: "16px 0" }} />
          <label className="check">
            <input type="checkbox" checked={sure} onChange={(e) => setSure(e.target.checked)} />
            Yes, delete my weight plan and every logged day
          </label>
          <div style={{ marginTop: 8 }}>
            <button
              type="button"
              className="btn danger"
              disabled={!sure || del.busy}
              onClick={async () => {
                const ok = await del.run(() => request("DELETE", "/api/me/weight"));
                if (ok !== undefined) toast("Weight plan deleted");
              }}
            >
              <Icon name="delete" /> Delete weight plan and log
            </button>
          </div>
          <ErrorText>{del.error}</ErrorText>
        </div>
      </details>
      <Footer />
    </>
  );
}
