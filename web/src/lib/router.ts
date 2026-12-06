// Hash routes, so any path the server serves (index.html at "/") can deep-link:
//   #/              new conversation      #/c/<session id>   a conversation
//   #/record #/trackers #/labs #/preventive #/weight #/data #/quality
import { useSyncExternalStore } from "react";

export const VIEWS = ["record", "trackers", "labs", "preventive", "weight", "data", "quality"] as const;
export type View = "chat" | (typeof VIEWS)[number];
export type Route = { view: View; sessionId: string | null };

function parse(hash: string): Route {
  const parts = hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  if (parts[0] === "c" && parts[1]) return { view: "chat", sessionId: parts[1] };
  const v = parts[0] as View;
  if ((VIEWS as readonly string[]).includes(v)) return { view: v, sessionId: null };
  return { view: "chat", sessionId: null };
}

let current = parse(window.location.hash);
const listeners = new Set<() => void>();
window.addEventListener("hashchange", () => {
  current = parse(window.location.hash);
  for (const fn of listeners) fn();
});

export function useRoute(): Route {
  return useSyncExternalStore(
    (fn) => {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    () => current,
  );
}

export function go(to: { view: View; sessionId?: string | null }): void {
  const hash = to.view === "chat" ? (to.sessionId ? `#/c/${to.sessionId}` : "#/") : `#/${to.view}`;
  if (window.location.hash !== hash) window.location.hash = hash;
}

/** Start a new conversation that opens with `text`, sent to `agent` (e.g. "Plan tomorrow"). */
export type Starter = { text: string; agent?: string };
let starter: Starter | null = null;
export function startConversation(s: Starter): void {
  starter = s;
  // Already on a new conversation: the chat page listens for this; otherwise it picks the
  // starter up when the route changes to it.
  if (window.location.hash === "#/" || window.location.hash === "") window.dispatchEvent(new Event("pa:starter"));
  else go({ view: "chat" });
}
export function takeStarter(): Starter | null {
  const s = starter;
  starter = null;
  return s;
}
