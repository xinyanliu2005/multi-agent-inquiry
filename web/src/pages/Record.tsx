// The health record: "About you" (one-value sections), six list sections, and the
// conversation memory switch with its summaries.
import { useState, type FormEvent } from "react";
import { Back, Card, CardTitle, ErrorText, Fine, Icon, lastSession, None, PageHead, useToast } from "../components/ui";
import { request, useAction, useApi } from "../lib/api";
import { shortDate } from "../lib/format";
import type { Episode, HealthRecord, RecordEntry } from "../lib/types";

const LISTS: Record<string, string> = {
  allergies: "e.g. Penicillin (rash)",
  medications: "e.g. Metformin 500 mg, twice a day",
  chronic_conditions: "e.g. Type 2 diabetes, since 2019",
  surgeries: "e.g. Appendix removed, 2015",
  family_history: "e.g. Father: heart attack at 58",
  notes: "e.g. I work night shifts",
};
const ABOUT: Record<string, string> = { age_range: "e.g. 40-49", sex: "e.g. Female", pregnancy_status: "e.g. Not pregnant" };

function EntryRow({ e }: { e: RecordEntry }) {
  const toast = useToast();
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState(e.text);
  const act = useAction();
  const save = async (ev: FormEvent) => {
    ev.preventDefault();
    const ok = await act.run(() => request("PATCH", `/api/me/record/${e.id}`, { text: value }, "Please enter some text, up to 300 characters."));
    if (ok !== undefined) {
      setEditing(false);
      toast("Saved");
    }
  };
  const remove = async () => {
    const ok = await act.run(() => request("DELETE", `/api/me/record/${e.id}`));
    if (ok !== undefined) toast("Removed from your health record");
  };
  if (editing)
    return (
      <div className="entry">
        <form onSubmit={save}>
          <input className="text" value={value} onChange={(x) => setValue(x.target.value)} maxLength={300} aria-label="Edit entry" autoFocus />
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
  const origin = e.source === "patient_confirmed" ? "From a conversation" : "Added by you";
  const when = shortDate(e.updated_at);
  return (
    <div className="entry">
      <div className="text">
        {e.text}
        <small>
          {origin}
          {when && ` · ${when}`}
        </small>
      </div>
      <button type="button" className="icon-btn" onClick={() => setEditing(true)} aria-label={`Edit ${e.text}`} title="Edit">
        <Icon name="edit" />
      </button>
      <button type="button" className="icon-btn remove" onClick={() => void remove()} aria-label={`Remove ${e.text}`} title="Remove" disabled={act.busy}>
        <Icon name="close" />
      </button>
    </div>
  );
}

function ListCard({ section, label, entries }: { section: string; label: string; entries: RecordEntry[] }) {
  const toast = useToast();
  const [text, setText] = useState("");
  const act = useAction();
  const add = async (e: FormEvent) => {
    e.preventDefault();
    if (!text.trim()) return;
    const ok = await act.run(() => request("POST", "/api/me/record", { section, text }, "Please enter some text, up to 300 characters."));
    if (ok !== undefined) {
      setText("");
      toast(`Added to ${label.toLowerCase()}`);
    }
  };
  return (
    <Card tone={section === "allergies" ? "allergy" : undefined}>
      <CardTitle count={entries.length || undefined}>{label}</CardTitle>
      {!entries.length && <None>Nothing added yet.</None>}
      {entries.map((e) => (
        <EntryRow key={e.id} e={e} />
      ))}
      <form className="inline add-row" onSubmit={add}>
        <input className="text" value={text} onChange={(e) => setText(e.target.value)} placeholder={LISTS[section]} maxLength={300} aria-label={`Add to ${label.toLowerCase()}`} />
        <button type="submit" className="btn" disabled={act.busy || !text.trim()}>
          Add
        </button>
      </form>
      <ErrorText>{act.error}</ErrorText>
    </Card>
  );
}

function AboutCard({ sections }: { sections: Record<string, HealthRecord["sections"][number]> }) {
  const toast = useToast();
  const current = Object.fromEntries(Object.keys(ABOUT).map((k) => [k, sections[k]?.entries[0]?.text ?? ""]));
  const [values, setValues] = useState<Record<string, string>>(current);
  const act = useAction();
  const save = async (e: FormEvent) => {
    e.preventDefault();
    const ok = await act.run(async () => {
      for (const k of Object.keys(ABOUT)) {
        const v = (values[k] ?? "").trim();
        if (v === current[k]) continue;
        if (v) await request("POST", "/api/me/record", { section: k, text: v }, `Couldn't save ${sections[k]?.label.toLowerCase() ?? k}.`);
        else await request("DELETE", `/api/me/record/${k}`);
      }
      return true;
    });
    if (ok) toast("Saved");
  };
  return (
    <Card>
      <CardTitle>About you</CardTitle>
      <form className="stack" onSubmit={save}>
        <div className="grid g3">
          {Object.entries(ABOUT).map(([k, hint]) => (
            <label key={k} className="field">
              {sections[k]?.label ?? k}
              <input value={values[k] ?? ""} placeholder={hint} maxLength={100} onChange={(e) => setValues({ ...values, [k]: e.target.value })} />
            </label>
          ))}
        </div>
        <div>
          <button type="submit" className="btn primary" disabled={act.busy}>
            <Icon name="check" /> Save
          </button>
        </div>
        <ErrorText>{act.error}</ErrorText>
      </form>
    </Card>
  );
}

function PastConversations() {
  const toast = useToast();
  const settings = useApi<{ conversation_memory: boolean }>("/api/me/settings").data;
  const on = settings?.conversation_memory ?? true;
  const episodes = useApi<Episode[]>(on ? "/api/me/episodes" : null).data ?? [];
  const act = useAction();
  const flip = async (wanted: boolean) => {
    const r = await act.run(() => request<{ summaries_deleted?: number }>("PUT", "/api/me/settings", { conversation_memory: wanted }, "Couldn't change that setting. Please try again."));
    if (!r) return;
    const n = r.summaries_deleted ?? 0;
    toast(wanted ? "Conversation memory turned on" : `Conversation memory turned off; ${n} ${n === 1 ? "summary" : "summaries"} deleted`);
  };
  return (
    <Card>
      <CardTitle count={on && episodes.length ? episodes.length : undefined}>From your past conversations</CardTitle>
      <label className="switch" title="When on, short summaries of your conversations help your care team in later ones. Turning it off deletes the saved summaries and stops new ones.">
        <input type="checkbox" role="switch" checked={on} disabled={act.busy || !settings} onChange={(e) => void flip(e.target.checked)} />
        Remember my conversations
      </label>
      <ErrorText>{act.error}</ErrorText>
      {!on ? (
        <None>Off. Your care team won't recall earlier conversations, and none are summarized. Your health record is still used.</None>
      ) : (
        <>
          <None>Short summaries your care team can recall in later conversations. Deleting a conversation also deletes its summary.</None>
          {!episodes.length && <None>Nothing yet. Conversations are summarized once they have a couple of exchanges.</None>}
          {episodes.slice(0, 8).map((e, i) => (
            <div className="episode" key={i}>
              <b>{e.title || e.topic}</b>
              <small>{shortDate(e.ended_at)}</small>
              <p>{e.summary}</p>
            </div>
          ))}
        </>
      )}
    </Card>
  );
}

export default function Record() {
  const { data: record } = useApi<HealthRecord>("/api/me/record");
  if (!record) return <div className="boot">Loading your health record…</div>;
  const sections = Object.fromEntries(record.sections.map((s) => [s.section, s]));
  const updated = shortDate(record.updated_at);
  const keys = Object.keys(LISTS);
  return (
    <>
      <Back hasConversation={Boolean(lastSession())} />
      <PageHead eyebrow="Your health record" title="What your care team knows about you" meta={updated && `Last updated ${updated}`}>
        Add the details you'd like your AI care team to keep in mind. They read this when it helps answer your questions, and facts you confirm in a conversation appear here
        too. Change or remove anything at any time.
      </PageHead>
      <AboutCard key={JSON.stringify(Object.keys(ABOUT).map((k) => sections[k]?.entries[0]?.text))} sections={sections} />
      {[0, 2, 4].map((i) => (
        <div className="cards" key={i}>
          {keys.slice(i, i + 2).map((k) => (
            <ListCard key={k} section={k} label={sections[k]?.label ?? k} entries={sections[k]?.entries ?? []} />
          ))}
        </div>
      ))}
      <PastConversations />
      <Fine className="spaced">Entries come from you and aren't checked by a clinician. They don't replace your medical records at a hospital or clinic.</Fine>
    </>
  );
}
