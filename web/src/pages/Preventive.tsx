// Preventive care checklist from MyHealthfinder (HHS). Its terms ask apps to show its logo and
// a link with the content and not to alter it: titles and categories appear as the API
// returns them, each item links to health.gov, and nothing here is written by a model.
import { useState, type FormEvent } from "react";
import { Back, Card, CardTitle, ErrorText, Fine, Icon, lastSession, None, PageHead, useToast } from "../components/ui";
import { request, useAction, useApi } from "../lib/api";
import { startConversation } from "../lib/router";
import type { HealthRecord, Preventive as PreventiveData, WeightOverview } from "../lib/types";

const SCREENINGS = "Screenings/visits/vaccines";
const LOGO = "https://odphp.health.gov/themes/custom/healthfinder/images/MyHF.svg";
const HOME = "https://odphp.health.gov/myhealthfinder";

function Attribution({ rec }: { rec: PreventiveData["recommendations"] }) {
  return (
    <>
      <a className="mhf" href={rec?.home || HOME} target="_blank" rel="noopener noreferrer">
        <img src={rec?.logo || LOGO} alt="MyHealthfinder" />
      </a>
      <Fine>
        Recommendations from MyHealthfinder, U.S. Department of Health and Human Services (Office of Disease Prevention and Health Promotion), based on the U.S. Preventive
        Services Task Force, CDC (ACIP), and HRSA. They're general: your doctor may suggest a different schedule for you.
      </Fine>
    </>
  );
}

function guess(record?: HealthRecord, weight?: WeightOverview): { age?: number; sex?: string } {
  const plan = weight?.plan;
  let sex = plan?.sex === "female" || plan?.sex === "male" ? plan.sex : undefined;
  if (!sex) {
    const t = (record?.sections.find((s) => s.section === "sex")?.entries[0]?.text ?? "").toLowerCase();
    sex = t.includes("female") || t.includes("woman") ? "female" : t.includes("male") ? "male" : undefined;
  }
  return { age: plan?.birth_year ? new Date().getFullYear() - plan.birth_year : undefined, sex };
}

function ProfileForm({ current, initial }: { current: PreventiveData["profile"]; initial: { age?: number; sex?: string } }) {
  const toast = useToast();
  const [age, setAge] = useState(String(current?.age ?? initial.age ?? ""));
  const [sex, setSex] = useState(current?.sex ?? initial.sex ?? "");
  const [pregnant, setPregnant] = useState(Boolean(current?.pregnant));
  const [active, setActive] = useState(Boolean(current?.sexually_active));
  const [tobacco, setTobacco] = useState(Boolean(current?.tobacco_use));
  const act = useAction();
  const submit = async (e: FormEvent) => {
    e.preventDefault();
    if (!age || !sex) return void act.run(() => Promise.reject(new Error("Enter your age and sex.")));
    const ok = await act.run(() =>
      request("PUT", "/api/me/preventive/profile", { age: Number(age), sex, pregnant: pregnant && sex === "female", sexually_active: active, tobacco_use: tobacco }, "Couldn't save that. Please try again."),
    );
    if (ok !== undefined) toast("Checklist updated");
  };
  return (
    <form className="stack" onSubmit={submit}>
      <div className="grid g2">
        <label className="field">
          Age
          <input type="number" min={1} max={120} value={age} onChange={(e) => setAge(e.target.value)} placeholder="Your age" />
        </label>
        <fieldset className="field" style={{ border: 0, padding: 0, margin: 0 }} title="MyHealthfinder bases some screenings (for example cervical or prostate cancer) on this.">
          <legend style={{ padding: 0, marginBottom: 4 }}>Sex assigned at birth</legend>
          <div className="seg">
            {["female", "male"].map((s) => (
              <button key={s} type="button" aria-pressed={sex === s} onClick={() => setSex(s)}>
                {s[0].toUpperCase() + s.slice(1)}
              </button>
            ))}
          </div>
        </fieldset>
      </div>
      {sex === "female" && (
        <label className="check">
          <input type="checkbox" checked={pregnant} onChange={(e) => setPregnant(e.target.checked)} /> I'm pregnant
        </label>
      )}
      <label className="check">
        <input type="checkbox" checked={active} onChange={(e) => setActive(e.target.checked)} /> I'm sexually active
      </label>
      <label className="check">
        <input type="checkbox" checked={tobacco} onChange={(e) => setTobacco(e.target.checked)} /> I smoke or use tobacco
      </label>
      <Fine>These answers are sent to MyHealthfinder only to get your list, and saved with your checklist so you don't have to enter them again.</Fine>
      <div>
        <button type="submit" className="btn primary" disabled={act.busy}>
          <Icon name="checklist" /> Show my checklist
        </button>
      </div>
      <ErrorText>{act.error}</ErrorText>
    </form>
  );
}

function Item({ item, tick }: { item: { id: string; title: string; url: string }; tick?: { on: string } }) {
  const toast = useToast();
  const act = useAction();
  return (
    <div className={`entry${tick ? " done" : ""}`}>
      <label className="check" style={{ flex: "none" }}>
        <input
          type="checkbox"
          checked={Boolean(tick)}
          disabled={act.busy}
          aria-label={`Mark "${item.title}" done`}
          onChange={async (e) => {
            const done = e.target.checked;
            const ok = await act.run(() => request("PUT", `/api/me/preventive/items/${item.id}`, { done }));
            if (ok !== undefined) toast(done ? "Marked done" : "Unmarked");
          }}
        />
      </label>
      <div className="text">
        <a href={item.url} target="_blank" rel="noopener noreferrer">
          {item.title}
        </a>
        {tick && <small>Done {tick.on}</small>}
      </div>
    </div>
  );
}

export default function Preventive() {
  const toast = useToast();
  const { data } = useApi<PreventiveData>("/api/me/preventive");
  const record = useApi<HealthRecord>("/api/me/record").data;
  const weight = useApi<WeightOverview>("/api/me/weight").data;
  const del = useAction();
  const head = (
    <>
      <Back hasConversation={Boolean(lastSession())} />
      <PageHead eyebrow="Preventive care" title="Screenings, vaccines, and checkups">
        What's recommended for someone your age and sex, from the U.S. Department of Health and Human Services. Tick off what you've done to keep track.
      </PageHead>
    </>
  );
  if (!data) return <>{head}<div className="boot">Loading your checklist…</div></>;
  const rec = data.recommendations;
  if (!data.profile)
    return (
      <>
        {head}
        <Card>
          <CardTitle>A few questions first</CardTitle>
          <None>Recommendations depend on your age, sex, and a few health habits.</None>
          <ProfileForm current={null} initial={guess(record, weight)} />
        </Card>
        <Attribution rec={null} />
      </>
    );
  if (!rec)
    return (
      <>
        {head}
        <div className="warn-card">{data.error || "Couldn't load your checklist. Please try again later."}</div>
        <details className="more">
          <summary>Change my answers</summary>
          <div className="inner">
            <ProfileForm current={data.profile} initial={{}} />
          </div>
        </details>
        <Attribution rec={null} />
      </>
    );
  const items = rec.items;
  const screenings = items.filter((i) => i.category === SCREENINGS);
  const finished = screenings.filter((i) => data.done[i.id]).length;
  const cats = rec.categories.filter((c) => items.some((i) => i.category === c.name));
  const others = cats.filter((c) => c.name !== SCREENINGS);
  return (
    <>
      {head}
      <div className="page-head" style={{ marginTop: -8 }}>
        <div className="meta">
          {rec.heading} {finished} of {screenings.length} screenings, visits, and vaccines marked done.
        </div>
      </div>
      {cats
        .filter((c) => c.name === SCREENINGS)
        .map((c) => (
          <Card key={c.name}>
            <CardTitle>{c.name}</CardTitle>
            {c.heading && <None>{c.heading}</None>}
            {screenings.map((i) => (
              <Item key={i.id} item={i} tick={data.done[i.id]} />
            ))}
          </Card>
        ))}
      <div className="cards" style={{ marginTop: 14 }}>
        {others.map((c) => (
          <Card key={c.name}>
            <CardTitle>{c.name}</CardTitle>
            {c.heading && <None>{c.heading}</None>}
            <ul className="links">
              {items
                .filter((i) => i.category === c.name)
                .map((i) => (
                  <li key={i.id}>
                    <a href={i.url} target="_blank" rel="noopener noreferrer">
                      {i.title}
                    </a>
                  </li>
                ))}
            </ul>
          </Card>
        ))}
      </div>
      <button
        type="button"
        className="btn ghost"
        style={{ marginTop: 10 }}
        onClick={() => startConversation({ text: "Which of my recommended screenings and vaccines should I ask my doctor about first?", agent: "knowledge" })}
      >
        <Icon name="forum" /> Ask the AI Health Librarian about my checklist
      </button>
      <details className="more">
        <summary>Change my answers</summary>
        <div className="inner">
          <ProfileForm key={JSON.stringify(data.profile)} current={data.profile} initial={{}} />
          <hr style={{ border: 0, borderTop: "1px solid var(--line-soft)", margin: "16px 0" }} />
          <button
            type="button"
            className="btn danger"
            disabled={del.busy}
            onClick={async () => {
              const ok = await del.run(() => request("DELETE", "/api/me/preventive"));
              if (ok !== undefined) toast("Checklist deleted");
            }}
          >
            <Icon name="delete" /> Delete my checklist
          </button>
          <ErrorText>{del.error}</ErrorText>
        </div>
      </details>
      {rec.about && (
        <details className="more">
          <summary>About these recommendations</summary>
          <div className="inner">
            <Fine>{rec.about}</Fine>
          </div>
        </details>
      )}
      <Attribution rec={rec} />
    </>
  );
}
