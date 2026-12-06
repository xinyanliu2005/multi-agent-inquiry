// Your data: download everything the app keeps (JSON + each PDF), or delete all of it.
import { useState } from "react";
import { Back, Card, CardTitle, ErrorText, Fine, Icon, lastSession, None, PageHead, useToast } from "../components/ui";
import { download, request, saveBlob, useAction, useApi } from "../lib/api";
import { today } from "../lib/format";
import { go } from "../lib/router";
import type { Document } from "../lib/types";

const KEPT: [string, string][] = [
  ["Conversations", "every message you sent and every reply, with which AI role answered"],
  ["Health record", "allergies, medications, conditions and the other details you keep"],
  ["Reports", "the PDFs you attached and what the app read from them"],
  ["Trackers and weight plan", "blood pressure, blood sugar, symptoms, weight, food, exercise"],
  ["Preventive care", "your checklist answers and what you ticked off"],
  ["Conversation summaries", "the short notes that let the care team recall earlier chats"],
  ["Ratings", "the thumbs up or down you gave replies, and any comments"],
];

export default function Data({ signedIn }: { signedIn: boolean }) {
  const toast = useToast();
  const docs = useApi<Document[]>("/api/documents").data ?? [];
  const [typed, setTyped] = useState("");
  const get = useAction();
  const del = useAction();
  const pdf = useAction();
  return (
    <>
      <Back hasConversation={Boolean(lastSession())} label="Back" />
      <PageHead eyebrow="Your data" title="Download or delete your data">
        Everything the app keeps about you, in one file you can save or take to another service. Or remove all of it.
      </PageHead>
      <div className="cards c32">
        <Card>
          <CardTitle>Download your data</CardTitle>
          <ul className="kept">
            {KEPT.map(([a, b]) => (
              <li key={a}>
                <b>{a}</b>: {b}
              </li>
            ))}
          </ul>
          <button
            type="button"
            className="btn primary"
            disabled={get.busy}
            onClick={async () => {
              const blob = await get.run(() => download("/api/me/export"));
              if (blob) saveBlob(blob, `my-health-data-${today()}.json`);
            }}
          >
            <Icon name="download" /> {get.busy ? "Collecting your data…" : "Download (JSON)"}
          </button>
          <ErrorText>{get.error}</ErrorText>
          <Fine className="spaced">The file is JSON, a plain-text format other apps can read. It lists your reports; get the PDFs themselves under Your reports.</Fine>
        </Card>
        <Card>
          <CardTitle>Your reports</CardTitle>
          {!docs.length && <None>No reports attached.</None>}
          {docs.map((d) => (
            <div className="entry" key={d.id}>
              <div className="text">
                {d.filename}
                <small>{d.pages ?? "?"} page(s)</small>
              </div>
              <button
                type="button"
                className="icon-btn"
                aria-label={`Download ${d.filename}`}
                title="Save the PDF"
                disabled={pdf.busy}
                onClick={async () => {
                  const blob = await pdf.run(() => download(`/api/documents/${d.id}/file`));
                  if (blob) saveBlob(blob, d.filename);
                }}
              >
                <Icon name="download" />
              </button>
            </div>
          ))}
          <ErrorText>{pdf.error}</ErrorText>
        </Card>
      </div>
      <Card tone="danger">
        <CardTitle>Delete everything</CardTitle>
        <None>
          This removes all of the above from the app, right away and for good: every conversation, your health record, reports, trackers, weight plan, checklist, summaries, and
          ratings. It can't be undone, so download your data first if you want a copy.
        </None>
        <div className="inline" style={{ maxWidth: 460 }}>
          <label className="field">
            Type DELETE to confirm
            <input value={typed} onChange={(e) => setTyped(e.target.value)} maxLength={10} autoComplete="off" />
          </label>
          <button
            type="button"
            className="btn danger"
            disabled={typed.trim() !== "DELETE" || del.busy}
            onClick={async () => {
              const n = await del.run(() => request<{ conversations: number; documents: number; records: number }>("DELETE", "/api/me", { confirm: "DELETE" }, "Couldn't delete everything. Please try again."));
              if (n) {
                setTyped("");
                toast(`Deleted ${n.conversations} conversations, ${n.documents} reports, and ${n.records} other items`);
                go({ view: "chat" });
              }
            }}
          >
            <Icon name="delete_forever" /> {del.busy ? "Deleting…" : "Delete all my data"}
          </button>
        </div>
        <ErrorText>{del.error}</ErrorText>
        <Fine className="spaced">
          {signedIn && "Your sign-in account (email and password, kept by our sign-in provider) isn't part of this: signing in again starts an empty record. "}
          Messages already sent to the AI model provider follow its own retention rules.
        </Fine>
      </Card>
    </>
  );
}
