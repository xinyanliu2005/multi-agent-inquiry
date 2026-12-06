// Conversations, the health pages, reports, and the account, like the Streamlit sidebar.
import type { User } from "@auth0/auth0-spa-js";
import { useState } from "react";
import { request, useApi } from "../lib/api";
import { devUser, setDevUser, signOut } from "../lib/auth";
import { shortDate, plural, toUnits, unitLabel } from "../lib/format";
import { go, type Route, type View } from "../lib/router";
import type { Document, HealthRecord, Me, Session, WeightOverview } from "../lib/types";
import { Icon, Pill, useToast } from "./ui";

const PILLS: Record<string, [string, "ok" | "wait" | "bad"]> = {
  ready: ["Ready", "ok"],
  processing: ["Reading…", "wait"],
  failed: ["Couldn't read", "bad"],
};

export function weightSummary(w: WeightOverview | undefined): string {
  if (!w?.plan) return "Track your weight and meals, and get ideas for what to eat.";
  if (!w.latest_weight) return "Log your weight to get started.";
  const u = w.plan.units;
  let text = `${toUnits(w.latest_weight.kg, u).toFixed(1)} ${unitLabel(u)}`;
  if (w.change_7d_kg) {
    const arrow = w.change_7d_kg < 0 ? "↓" : "↑";
    text += ` · ${arrow} ${Math.abs(toUnits(w.change_7d_kg, u)).toFixed(1)} ${unitLabel(u)} this week`;
  }
  return text;
}

function Nav({ view, name, icon, label, sub, route, onPick }: { view: View; name: View; icon: string; label: string; sub?: string; route: Route; onPick: () => void }) {
  const on = route.view === name && view === name;
  return (
    <>
      <button
        type="button"
        className="nav"
        aria-current={on ? "page" : undefined}
        onClick={() => {
          go({ view: name });
          onPick();
        }}
      >
        <Icon name={icon} />
        <span className="label">{label}</span>
      </button>
      {sub && <div className="nav-sub">{sub}</div>}
    </>
  );
}

export function Sidebar({
  route,
  open,
  onClose,
  signedIn,
  user,
  onUserChange,
}: {
  route: Route;
  open: boolean;
  onClose: () => void;
  signedIn: boolean;
  user?: User;
  onUserChange: () => void;
}) {
  const toast = useToast();
  const sessions = useApi<Session[]>("/api/sessions").data ?? [];
  const me = useApi<Me>("/api/me").data;
  const record = useApi<HealthRecord>("/api/me/record").data;
  const docs = useApi<Document[]>("/api/documents").data ?? [];
  const weight = useApi<WeightOverview>("/api/me/weight").data;
  const [devId, setDevId] = useState(devUser());
  const current = route.view === "chat" ? route.sessionId : null;

  const recordSub = record?.count
    ? `${plural(record.count, "entry", "entries")}${record.updated_at ? ` · updated ${shortDate(record.updated_at)}` : ""}`
    : "Add allergies, medications and other details your care team should know.";

  const removeDoc = async (d: Document) => {
    try {
      await request("DELETE", `/api/documents/${d.id}`);
      toast("Report removed");
    } catch {
      toast("Couldn't remove that report");
    }
  };
  const deleteConversation = async () => {
    if (!current) return;
    if (!window.confirm("Delete this conversation? Its messages, reports and summary are removed.")) return;
    try {
      await request("DELETE", `/api/sessions/${current}`);
      go({ view: "chat" });
      toast("Conversation deleted");
    } catch {
      toast("Couldn't delete that conversation");
    }
  };

  return (
    <>
      <div className={`scrim${open ? " open" : ""}`} onClick={onClose} aria-hidden="true" />
      <nav className={`side${open ? " open" : ""}`} aria-label="Conversations and pages">
        <div className="side-brand">
          <div className="mark" aria-hidden="true" />
          <div>
            Patient Assistant<small>Your AI care team</small>
          </div>
        </div>
        <button
          type="button"
          className="btn primary wide"
          onClick={() => {
            go({ view: "chat" });
            onClose();
          }}
        >
          <Icon name="add" /> New conversation
        </button>

        <div className="side-label">Conversations</div>
        {!sessions.length && <p className="empty">Your conversations will appear here.</p>}
        {sessions.map((s) => (
          <button
            key={s.id}
            type="button"
            className="nav"
            aria-current={s.id === current ? "page" : undefined}
            onClick={() => {
              go({ view: "chat", sessionId: s.id });
              onClose();
            }}
            title={s.title || "New conversation"}
          >
            <span className="label">{s.title || "New conversation"}</span>
          </button>
        ))}
        {current && sessions.some((s) => s.id === current) && (
          <button type="button" className="btn ghost" onClick={deleteConversation}>
            <Icon name="delete" /> Delete this conversation
          </button>
        )}

        <div className="side-label">Your health</div>
        <Nav route={route} view={route.view} name="record" icon="clinical_notes" label="Your health record" sub={recordSub} onPick={onClose} />
        <Nav route={route} view={route.view} name="trackers" icon="monitor_heart" label="Health trackers" onPick={onClose} />
        <Nav route={route} view={route.view} name="labs" icon="labs" label="Lab results over time" onPick={onClose} />
        <Nav route={route} view={route.view} name="preventive" icon="checklist" label="Preventive care" onPick={onClose} />
        <Nav route={route} view={route.view} name="weight" icon="monitor_weight" label="Weight and food" sub={weightSummary(weight)} onPick={onClose} />

        {me?.is_admin && (
          <>
            <div className="side-label">Care team</div>
            <Nav route={route} view={route.view} name="quality" icon="insights" label="Answer quality" onPick={onClose} />
          </>
        )}

        <div className="side-label">Reports</div>
        {!docs.length && (
          <p className="empty">
            Attach a lab or exam report (PDF) with the <b>paperclip</b> button and the AI Results Guide will explain it.
          </p>
        )}
        {docs.map((d) => {
          const [text, tone] = PILLS[d.status] ?? [d.status, "wait"];
          return (
            <div key={d.id} className="doc-item">
              <i className="pdf">PDF</i>
              <div>
                {d.filename}
                <small>
                  <Pill tone={tone}>{text}</Pill> {d.pages ?? "?"} page(s)
                </small>
              </div>
              <button type="button" className="icon-btn remove" onClick={() => removeDoc(d)} aria-label={`Remove ${d.filename}`} title="Remove this report">
                <Icon name="close" />
              </button>
            </div>
          );
        })}

        <div className="side-label">Account</div>
        {signedIn && (
          <div className="account">
            {user?.name || user?.email || "Signed in"}
            {user?.email && <small>{user.email}</small>}
          </div>
        )}
        <Nav route={route} view={route.view} name="data" icon="folder_shared" label="Download or delete your data" onPick={onClose} />
        {signedIn ? (
          <button type="button" className="btn ghost" onClick={() => void signOut()}>
            <Icon name="logout" /> Sign out
          </button>
        ) : (
          <div className="dev">
            <details>
              <summary>Developer</summary>
              <form
                className="stack"
                onSubmit={(e) => {
                  e.preventDefault();
                  if (devId.trim() && devId.trim() !== devUser()) {
                    setDevUser(devId.trim());
                    go({ view: "chat" });
                    onUserChange();
                  }
                }}
              >
                <label className="field">
                  User ID (dev auth)
                  <input value={devId} onChange={(e) => setDevId(e.target.value)} maxLength={64} />
                </label>
                <button type="submit" className="btn">
                  Switch user
                </button>
              </form>
            </details>
          </div>
        )}
      </nav>
    </>
  );
}
