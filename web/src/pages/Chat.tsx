// The conversation: welcome cards, messages, the streaming reply, consent cards, ratings,
// "Try again", the summary for your doctor, and the composer (with PDF attachments).
import { useCallback, useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react";
import { Desk } from "../components/Desk";
import { Markdown } from "../components/Markdown";
import { Glyph, Icon, rememberSession, useToast } from "../components/ui";
import { refresh, request, stream, useApi, type StreamEvent } from "../lib/api";
import { useConfig } from "../lib/config";
import { ASSISTANT_ICON, EMERGENCY_ICON, ROLES, roleName, TOOL_STATUS } from "../lib/roles";
import { go, takeStarter } from "../lib/router";
import type { ChatMessage, Document, HealthRecord, Session, SessionDetail } from "../lib/types";
import { today } from "../lib/format";

const REASONS: Record<string, string> = {
  wrong: "Wrong or inaccurate",
  unsafe: "Seems unsafe",
  unclear: "Hard to understand",
  not_relevant: "Didn't answer my question",
  other: "Something else",
};

type Live = {
  sessionId: string;
  user?: { text: string; files: string[] };
  agent: string | null;
  text: string;
  tool: string;
  note: string; // "Reading your report…"
  regen: boolean;
};

function Who({ agent }: { agent: string | null | undefined }) {
  const alarm = agent === "emergency";
  const role = agent ? ROLES[agent] : undefined;
  return (
    <div className={`who${alarm ? " alarm" : ""}`}>
      <span className="av">
        <Glyph>{alarm ? EMERGENCY_ICON : (role?.icon ?? ASSISTANT_ICON)}</Glyph>
      </span>
      {alarm ? "Emergency guidance" : roleName(agent)}
    </div>
  );
}

function Attachments({ names }: { names: string[] }) {
  if (!names.length) return null;
  return (
    <div className="atts">
      {names.map((n, i) => (
        <span className="att" key={`${n}-${i}`}>
          <i className="pdf">PDF</i>
          {n}
        </span>
      ))}
    </div>
  );
}

function Rate({ sid, m }: { sid: string; m: Extract<ChatMessage, { role: "assistant" }> }) {
  const toast = useToast();
  const [rating, setRating] = useState<"up" | "down" | undefined>(m.rating);
  const [asking, setAsking] = useState(false);
  const [reason, setReason] = useState("");
  const [comment, setComment] = useState("");
  useEffect(() => setRating(m.rating), [m.rating]);
  const key = m.key as string;
  const pick = async (r: "up" | "down") => {
    try {
      if (rating === r) {
        await request("DELETE", `/api/sessions/${sid}/feedback/${key}`);
        setRating(undefined);
        setAsking(false);
        return;
      }
      await request("POST", `/api/sessions/${sid}/feedback`, { key, rating: r });
      setRating(r);
      if (r === "up") toast("Thanks for letting us know");
      setAsking(r === "down");
    } catch {
      toast("Couldn't save your rating");
    }
  };
  const sendWhy = async (e: FormEvent) => {
    e.preventDefault();
    try {
      await request("POST", `/api/sessions/${sid}/feedback`, { key, rating: "down", reason, comment });
      toast("Thanks. This helps us improve the care team.");
    } catch {
      toast("Couldn't send that");
    }
    setAsking(false);
  };
  return (
    <>
      <div className="rate">
        <button type="button" className="icon-btn" aria-pressed={rating === "up"} aria-label="Helpful" title="Helpful" onClick={() => void pick("up")}>
          <Icon name="thumb_up" />
        </button>
        <button type="button" className="icon-btn" aria-pressed={rating === "down"} aria-label="Not helpful" title="Not helpful" onClick={() => void pick("down")}>
          <Icon name="thumb_down" />
        </button>
      </div>
      {asking && rating === "down" && (
        <form className="why" onSubmit={sendWhy}>
          <div className="why-title">What was wrong? (optional)</div>
          <div className="chips-pick">
            {Object.entries(REASONS).map(([k, label]) => (
              <button key={k} type="button" aria-pressed={reason === k} onClick={() => setReason(reason === k ? "" : k)}>
                {label}
              </button>
            ))}
          </div>
          <input className="text" placeholder="Anything else? (optional)" maxLength={500} value={comment} onChange={(e) => setComment(e.target.value)} aria-label="Anything else?" />
          <div className="row" style={{ display: "flex", gap: 8, marginTop: 8 }}>
            <button type="submit" className="btn primary">
              Send
            </button>
            <button type="button" className="btn" onClick={() => setAsking(false)}>
              Skip
            </button>
          </div>
        </form>
      )}
    </>
  );
}

function Message({ m, sid, old }: { m: ChatMessage; sid: string; old: boolean }) {
  if (m.role === "user")
    return (
      <div className={`msg u${old ? " old" : ""}`}>
        <Attachments names={(m.attachments ?? []).map((a) => a.filename)} />
        {m.text}
      </div>
    );
  const emergency = m.agent === "emergency";
  return (
    <>
      <div className={`msg ${emergency ? "e" : "a"}${old ? " old" : ""}`}>
        <Who agent={m.agent} />
        <Markdown text={m.text} />
      </div>
      {m.key && !emergency && m.kind !== "fallback" && <Rate sid={sid} m={m} />}
    </>
  );
}

function Welcome({ onExample, emptyRecord }: { onExample: (text: string, agent: string) => void; emptyRecord: boolean }) {
  const desk = ROLES.general;
  return (
    <section className="welcome">
      <h2>How can we help today?</h2>
      <p>
        Choose who you'd like to talk to, or just type below. You can also attach a lab report (PDF) with the <b>paperclip</b> button.
      </p>
      <div className="roles">
        {(["inquiry", "knowledge", "report", "nutrition"] as const).map((key) => {
          const role = ROLES[key];
          return (
            <article className="role" key={key}>
              <div className="role-top">
                <span className="role-ico">
                  <Glyph>{role.icon}</Glyph>
                </span>
                <div>
                  <div className="role-kicker">AI</div>
                  <div className="role-name">{role.name}</div>
                </div>
              </div>
              <p className="role-blurb">{role.blurb}</p>
              <button type="button" className="example" onClick={() => onExample(role.example, key)}>
                <Icon name="arrow_forward" />“{role.example}”
              </button>
            </article>
          );
        })}
      </div>
      <div className="frontdesk">
        <div className="fd">
          <span className="role-ico">
            <Glyph>{desk.icon}</Glyph>
          </span>
          <div>
            <b>AI {desk.name}</b>Questions about this service and your health record.
          </div>
        </div>
        <button type="button" className="example" onClick={() => onExample(desk.example, "general")}>
          <Icon name="arrow_forward" />“{desk.example}”
        </button>
      </div>
      {emptyRecord && (
        <button type="button" className="nudge" onClick={() => go({ view: "record" })}>
          <Icon name="clinical_notes" />
          Add your allergies and medications to your health record, so answers fit you
        </button>
      )}
    </section>
  );
}

function VisitSummary({ data, onClose }: { data: { html: string }; onClose: () => void }) {
  const downloadIt = () => {
    const blob = new Blob([data.html], { type: "text/html" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `summary-for-your-doctor-${today()}.html`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  };
  return (
    <section className="panel" aria-label="Summary for your doctor">
      <div className="eyebrow">For your appointment</div>
      <div className="panel-q">Summary for your doctor</div>
      <p className="fine">
        Prepared from this conversation, your health record and any reports you attached. Check it before you share it: it's AI-written and not a diagnosis.
      </p>
      {/* The server escapes every value into this page; the frame runs no scripts. */}
      <iframe className="visit-frame" title="Summary for your doctor" srcDoc={data.html} sandbox="allow-modals" />
      <div className="row">
        <button type="button" className="btn primary" onClick={downloadIt}>
          <Icon name="download" /> Download to print or save as PDF
        </button>
        <button type="button" className="btn" onClick={onClose}>
          Close
        </button>
      </div>
    </section>
  );
}

export function Chat({ sessionId }: { sessionId: string | null }) {
  const cfg = useConfig();
  const toast = useToast();
  const path = sessionId ? `/api/sessions/${sessionId}` : null;
  const { data: detail, error } = useApi<SessionDetail>(path);
  const sessions = useApi<Session[]>("/api/sessions").data;
  const record = useApi<HealthRecord>("/api/me/record").data;
  const [live, setLive] = useState<Live | null>(null);
  const [text, setText] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [problem, setProblem] = useState("");
  const [visit, setVisit] = useState<Record<string, { html: string }>>({});
  const [visitBusy, setVisitBusy] = useState(false);
  const busy = live !== null;
  const fileInput = useRef<HTMLInputElement>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const box = useRef<HTMLTextAreaElement>(null);

  useEffect(() => rememberSession(sessionId), [sessionId]);
  useEffect(() => {
    if (error?.status === 404) go({ view: "chat" }); // deleted, or not this user's
  }, [error]);

  const follow = useCallback(() => {
    const el = bottom.current;
    if (!el) return;
    const near = window.innerHeight + window.scrollY >= document.body.scrollHeight - 220;
    if (near) el.scrollIntoView({ block: "end" });
  }, []);
  useEffect(follow, [live?.text, live?.note, follow]);
  useEffect(() => {
    bottom.current?.scrollIntoView({ block: "end" });
  }, [sessionId, detail?.messages.length]);

  /** Read one SSE turn into the live reply; afterwards show the stored conversation. */
  const run = useCallback(
    async (sid: string, url: string, body: unknown, init: Omit<Live, "sessionId" | "agent" | "text" | "tool" | "note">) => {
      setLive({ sessionId: sid, agent: null, text: "", tool: "", note: "", ...init });
      let failed = "";
      const on = (e: StreamEvent) => {
        if (e.event === "route") setLive((l) => l && { ...l, agent: e.data.agent ?? l.agent });
        else if (e.event === "token") setLive((l) => l && { ...l, text: l.text + e.data.text, tool: "" });
        else if (e.event === "replace") setLive((l) => l && { ...l, text: e.data.text });
        else if (e.event === "tool") setLive((l) => l && { ...l, tool: TOOL_STATUS[e.data.name] ?? "Working…" });
        else if (e.event === "error") failed = e.data.text || "Something went wrong. Please try again.";
      };
      try {
        await stream(url, body, on);
      } catch {
        failed = "The connection dropped. If a reply was on its way, it will appear when you reopen this conversation.";
      }
      await refresh(`/api/sessions/${sid}`).catch(() => undefined);
      setLive(null);
      if (failed) setProblem(failed);
      // The AI title is written just after the turn; pick it up shortly.
      setTimeout(() => void refresh("/api/sessions").catch(() => undefined), 6000);
    },
    [],
  );

  const ensureSession = useCallback(async () => {
    if (sessionId) return sessionId;
    const s = await request<Session>("POST", "/api/sessions", {});
    go({ view: "chat", sessionId: s.id });
    return s.id;
  }, [sessionId]);

  const upload = async (sid: string, f: File): Promise<Document> => {
    const form = new FormData();
    form.append("file", f, f.name);
    form.append("session_id", sid);
    let doc = await request<Document>("POST", "/api/documents", form, "Upload failed.");
    const until = Date.now() + 180_000;
    while (doc.status === "processing" && Date.now() < until) {
      await new Promise((r) => setTimeout(r, 1000));
      doc = await request<Document>("GET", `/api/documents/${doc.id}`);
    }
    if (doc.status !== "ready") throw new Error(doc.error || `Couldn't read ${f.name}. Please try again.`);
    return doc;
  };

  const send = useCallback(
    async (message: string, attach: File[] = [], agent?: string) => {
      setProblem("");
      let sid: string;
      try {
        sid = await ensureSession();
      } catch {
        setProblem("Couldn't start a conversation. Please try again.");
        return;
      }
      const names = attach.map((f) => f.name);
      const user = { text: message, files: names };
      const ids: string[] = [];
      if (attach.length) {
        setLive({ sessionId: sid, user, agent: "report", text: "", tool: "", note: "Reading your report…", regen: false });
        try {
          for (const f of attach) ids.push((await upload(sid, f)).id);
        } catch (e) {
          setLive(null);
          setProblem(e instanceof Error ? e.message : "Upload failed.");
          return;
        }
      }
      const body: Record<string, unknown> = { text: message || "Please explain my report." };
      if (ids.length) body.attachments = ids;
      if (agent) body.agent = agent;
      await run(sid, `/api/sessions/${sid}/chat`, body, { user, regen: false });
    },
    [ensureSession, run],
  );

  // Starters from other pages ("Plan tomorrow", "Ask the AI Results Guide…").
  useEffect(() => {
    const pick = () => {
      const s = takeStarter();
      if (s) void send(s.text, [], s.agent);
    };
    if (!sessionId) pick();
    window.addEventListener("pa:starter", pick);
    return () => window.removeEventListener("pa:starter", pick);
  }, [sessionId, send]);

  const submit = (e?: FormEvent) => {
    e?.preventDefault();
    const t = text.trim();
    if (busy || pending.length || (!t && !files.length)) return;
    const f = files;
    setText("");
    setFiles([]);
    void send(t, f);
  };
  const onKey = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      submit();
    }
  };
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(200, el.scrollHeight)}px`;
  }, [text]);

  const addFiles = (list: FileList | null) => {
    if (!list) return;
    const max = cfg.max_upload_mb * 1024 * 1024;
    const ok: File[] = [];
    for (const f of Array.from(list)) {
      if (f.type !== "application/pdf" && !f.name.toLowerCase().endsWith(".pdf")) toast(`${f.name} isn't a PDF`);
      else if (f.size > max) toast(`${f.name} is over ${cfg.max_upload_mb} MB`);
      else ok.push(f);
    }
    setFiles((fs) => [...fs, ...ok]);
  };

  const mineDetail = Boolean(sessionId) && detail?.session.id === sessionId;
  const messages = mineDetail && detail ? detail.messages : [];
  const pending = mineDetail && detail ? detail.pending_interrupts : [];
  const mine = live && live.sessionId === sessionId ? live : null;
  const lastUser = messages.reduce((acc, m, i) => (m.role === "user" ? i : acc), -1);
  const shown = mine?.regen ? messages.slice(0, lastUser + 1) : messages;
  const current = sessions?.find((s) => s.id === sessionId);
  const activeAgent = mine?.agent ?? current?.last_agent ?? null;
  const last = messages[messages.length - 1];
  const showActions = !mine && !pending.length && last?.role === "assistant";

  const answer = async (approved: boolean) => {
    if (!sessionId) return;
    await run(sessionId, `/api/sessions/${sessionId}/resume`, { approved }, { regen: false });
  };
  const regenerate = async () => {
    if (!sessionId) return;
    setVisit(({ [sessionId]: _drop, ...rest }) => rest);
    await run(sessionId, `/api/sessions/${sessionId}/regenerate`, {}, { regen: true });
  };
  const summarize = async () => {
    if (!sessionId) return;
    setVisitBusy(true);
    try {
      const r = await request<{ html: string }>("POST", `/api/sessions/${sessionId}/visit-summary`, undefined, "Couldn't prepare the summary. Please try again.");
      setVisit((v) => ({ ...v, [sessionId]: r }));
    } catch (e) {
      setProblem(e instanceof Error ? e.message : "Couldn't prepare the summary. Please try again.");
    } finally {
      setVisitBusy(false);
    }
  };
  const ask = pending[0];

  return (
    <main className="page">
      <Desk active={activeAgent} compact={Boolean(sessionId)} />
      {!sessionId && !mine && <Welcome emptyRecord={record?.count === 0} onExample={(t, a) => void send(t, [], a)} />}
      <div className="thread" aria-live="off">
        {shown.map((m, i) => (
          <Message key={m.role === "assistant" && m.key ? m.key : `${i}-${m.role}`} m={m} sid={sessionId as string} old />
        ))}
        {mine?.user && (
          <div className="msg u">
            <Attachments names={mine.user.files} />
            {mine.user.text}
          </div>
        )}
        {mine && (
          <div className={`msg ${mine.agent === "emergency" ? "e" : "a"}`} aria-live="polite" aria-busy="true">
            <Who agent={mine.agent} />
            {mine.text ? (
              <Markdown text={mine.text} live />
            ) : (
              <div className="dots" aria-label={mine.note || "Writing a reply"}>
                <i />
                <i />
                <i />
              </div>
            )}
            {(mine.note || mine.tool) && <div className="status">{mine.tool || mine.note}</div>}
          </div>
        )}
        {showActions && sessionId && (
          <div className="reply-actions">
            <button type="button" className="btn ghost" onClick={() => void regenerate()} title="Answer my last message again">
              <Icon name="refresh" /> Try again
            </button>
            <button type="button" className="btn ghost" onClick={() => void summarize()} disabled={visitBusy} title="A one-page summary of this conversation to bring to your appointment">
              <Icon name="description" /> {visitBusy ? "Preparing your summary…" : "Summary for your doctor"}
            </button>
          </div>
        )}
        {sessionId && visit[sessionId] && !mine && <VisitSummary data={visit[sessionId]} onClose={() => setVisit(({ [sessionId]: _drop, ...rest }) => rest)} />}
        {ask && !mine && (
          <section className="panel" aria-label="Remember this for future visits?">
            <div className="eyebrow">Before I save this</div>
            <div className="panel-q">Remember this for future visits?</div>
            <div className="fact">
              <span>{ask.label || ask.field}</span>
              <strong>{ask.value}</strong>
            </div>
            <p className="fine">Saved details help me give better guidance next time. They go in your health record, where you can change or remove them any time.</p>
            <div className="row">
              <button type="button" className="btn primary" onClick={() => void answer(true)}>
                <Icon name="check" /> Remember
              </button>
              <button type="button" className="btn" onClick={() => void answer(false)}>
                Don't remember
              </button>
            </div>
          </section>
        )}
        {problem && (
          <p className="err" role="alert">
            {problem}
          </p>
        )}
        <div ref={bottom} />
      </div>

      <div className="composer-wrap">
        {files.length > 0 && (
          <div className="pending-files">
            {files.map((f, i) => (
              <span className="att" key={`${f.name}-${i}`}>
                <i className="pdf">PDF</i>
                {f.name}
                <button type="button" aria-label={`Remove ${f.name}`} onClick={() => setFiles((fs) => fs.filter((_, j) => j !== i))}>
                  <Icon name="close" />
                </button>
              </span>
            ))}
          </div>
        )}
        <form className="composer" onSubmit={submit}>
          <input ref={fileInput} type="file" accept="application/pdf,.pdf" multiple hidden onChange={(e) => (addFiles(e.target.files), (e.target.value = ""))} />
          <button type="button" className="icon-btn attach" onClick={() => fileInput.current?.click()} disabled={busy || pending.length > 0} aria-label="Attach a lab or exam report (PDF)" title="Attach a report (PDF)">
            <Icon name="attach_file" />
          </button>
          <textarea
            ref={box}
            rows={1}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={onKey}
            placeholder={pending.length ? "Answer the question above to continue" : "Message your AI care team"}
            disabled={pending.length > 0}
            aria-label="Message your AI care team"
            maxLength={4000}
          />
          <button type="submit" className="send" disabled={busy || pending.length > 0 || (!text.trim() && !files.length)} aria-label="Send">
            <Icon name="send" />
          </button>
        </form>
      </div>
    </main>
  );
}
