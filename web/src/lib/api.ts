// Talking to the API: JSON requests, the SSE chat stream, and a small read cache.
//
// Reads go through `useApi(path)`: one in-flight request per path, results kept until a
// write. Every write (and every chat turn) calls `invalidate()`, which refetches what's on
// screen, so a change shows at once without each page wiring its own reloads.
import { useCallback, useEffect, useState, useSyncExternalStore } from "react";
import { authHeaders } from "./auth";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

/** The API's `detail` when it is a sentence; otherwise the fallback. */
function detailOf(body: unknown, fallback: string): string {
  if (body && typeof body === "object" && "detail" in body) {
    const d = (body as { detail: unknown }).detail;
    if (typeof d === "string") return d;
  }
  return fallback;
}

let onUnauthorized: () => void = () => {};
export function setUnauthorizedHandler(fn: () => void): void {
  onUnauthorized = fn;
}

async function send(method: string, path: string, init: RequestInit = {}): Promise<Response> {
  let r = await fetch(path, { ...init, method, headers: { ...(init.headers || {}), ...(await authHeaders()) } });
  if (r.status === 401) {
    try {
      r = await fetch(path, { ...init, method, headers: { ...(init.headers || {}), ...(await authHeaders(true)) } });
    } catch {
      /* fall through to the 401 */
    }
    if (r.status === 401) onUnauthorized();
  }
  return r;
}

export async function request<T = unknown>(
  method: string,
  path: string,
  body?: unknown,
  fallback = "Something went wrong. Please try again.",
): Promise<T> {
  const init: RequestInit = {};
  if (body instanceof FormData) init.body = body;
  else if (body !== undefined) {
    init.body = JSON.stringify(body);
    init.headers = { "Content-Type": "application/json" };
  }
  const r = await send(method, path, init);
  if (method !== "GET") invalidate();
  const text = await r.text();
  const data = text ? safeJson(text) : null;
  if (!r.ok) throw new ApiError(r.status, detailOf(data, r.status === 422 ? "Please check the values and try again." : fallback));
  return data as T;
}

function safeJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

/** Fetch a file (PDF, JSON export) as a Blob, with the caller's credentials. */
export async function download(path: string): Promise<Blob> {
  const r = await send("GET", path);
  if (!r.ok) throw new ApiError(r.status, "Couldn't get that file.");
  return r.blob();
}

export function saveBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

// --- the chat stream ---------------------------------------------------------------------

export type StreamEvent =
  | { event: "start"; data: { session_id: string } }
  | { event: "route"; data: { agent?: string; risk_level?: string } }
  | { event: "token"; data: { text: string } }
  | { event: "replace"; data: { text: string } }
  | { event: "tool"; data: { name: string; agent?: string; status?: string } }
  | { event: "interrupt"; data: Interrupt[] }
  | { event: "error"; data: { message?: string; text?: string } }
  | { event: "done"; data: { agent?: string | null } };

export type Interrupt = {
  type: string;
  field: string;
  label?: string;
  value: string;
  agent?: string;
};

/** POST and read Server-Sent Events as they arrive (EventSource can't POST or send headers). */
export async function stream(path: string, body: unknown, onEvent: (e: StreamEvent) => void): Promise<void> {
  invalidate(); // a turn writes the conversation (and maybe the record)
  const r = await send("POST", path, {
    body: JSON.stringify(body),
    headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
  });
  if (!r.ok || !r.body) {
    const data = safeJson(await r.text());
    const why = detailOf(data, r.statusText || "the service didn't answer");
    onEvent({ event: "error", data: { text: `Couldn't send that (${r.status}): ${why}` } });
    return;
  }
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let event = "message";
  let lines: string[] = [];
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let nl: number;
    while ((nl = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, nl).replace(/\r$/, "");
      buffer = buffer.slice(nl + 1);
      if (line.startsWith(":")) continue; // heartbeat
      if (line.startsWith("event: ")) event = line.slice(7);
      else if (line.startsWith("data: ")) lines.push(line.slice(6));
      else if (line === "" && lines.length) {
        onEvent({ event, data: safeJson(lines.join("\n")) } as StreamEvent);
        event = "message";
        lines = [];
      }
    }
  }
  invalidate();
}

// --- cached reads ------------------------------------------------------------------------

type Entry = { data?: unknown; error?: ApiError; loading: boolean; version: number };
const cache = new Map<string, Entry>();
const inflight = new Map<string, Promise<void>>();
const listeners = new Set<() => void>();
let version = 0;

function emit(): void {
  for (const fn of listeners) fn();
}

/** Something was written: everything cached is stale (on-screen reads refetch). */
export function invalidate(): void {
  version += 1;
  emit();
}

function load(path: string): Promise<void> {
  const running = inflight.get(path);
  if (running) return running;
  const at = version;
  const prev = cache.get(path);
  cache.set(path, { ...prev, loading: true, version: prev?.version ?? -1 });
  const p = request("GET", path)
    .then((data) => {
      cache.set(path, { data, loading: false, version: at });
    })
    .catch((error: ApiError) => {
      cache.set(path, { data: prev?.data, error, loading: false, version: at });
    })
    .finally(() => {
      inflight.delete(path);
      emit();
    });
  inflight.set(path, p);
  emit();
  return p;
}

function subscribe(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

const currentVersion = () => version;

/** Fetch `path` now (bypassing staleness checks) and wait for it: e.g. after a chat turn,
 * so the finished reply replaces the streamed one without a flash of the old state. */
export function refresh(path: string): Promise<void> {
  const running = inflight.get(path);
  return running ? running.then(() => load(path)) : load(path);
}

/** Read `path` (null = nothing to read). Keeps showing the previous data while refetching. */
export function useApi<T>(path: string | null): { data: T | undefined; error?: ApiError; loading: boolean; reload: () => void } {
  const snap = useSyncExternalStore(subscribe, () => (path ? cache.get(path) : undefined));
  const now = useSyncExternalStore(subscribe, currentVersion); // re-render on invalidate()
  const stale = path !== null && (!snap || (snap.version < now && !snap.loading));
  useEffect(() => {
    if (path && stale) void load(path);
  }, [path, stale]);
  const reload = useCallback(() => {
    if (path) void load(path);
  }, [path]);
  return { data: snap?.data as T | undefined, error: snap?.error, loading: !snap || snap.loading, reload };
}

/** Run an async action with a busy flag and an error message for the form that started it. */
export function useAction(): {
  busy: boolean;
  error: string;
  run: <T>(fn: () => Promise<T>) => Promise<T | undefined>;
  clear: () => void;
} {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const run = useCallback(async <T,>(fn: () => Promise<T>) => {
    setBusy(true);
    setError("");
    try {
      return await fn();
    } catch (e) {
      setError(e instanceof Error ? e.message : "Something went wrong. Please try again.");
      return undefined;
    } finally {
      setBusy(false);
    }
  }, []);
  return { busy, error, run, clear: () => setError("") };
}
