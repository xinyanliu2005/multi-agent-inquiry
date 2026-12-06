// Boot (config, sign-in), then the shell: sidebar + the page for the current route.
import type { User } from "@auth0/auth0-spa-js";
import { lazy, Suspense, useCallback, useEffect, useState, type ReactNode } from "react";
import { invalidate, setUnauthorizedHandler } from "./lib/api";
import { signIn, startAuth, type AppConfig, type SignIn } from "./lib/auth";
import { ConfigCtx } from "./lib/config";
import { useRoute } from "./lib/router";
import { Desk } from "./components/Desk";
import { Sidebar } from "./components/Sidebar";
import { Icon, ToastHost, useEscape } from "./components/ui";
import { Chat } from "./pages/Chat";

// Pages other than the conversation load on first visit, so the first screen stays small.
const Record = lazy(() => import("./pages/Record"));
const Weight = lazy(() => import("./pages/Weight"));
const Trackers = lazy(() => import("./pages/Trackers"));
const Labs = lazy(() => import("./pages/Labs"));
const Preventive = lazy(() => import("./pages/Preventive"));
const DataPage = lazy(() => import("./pages/Data"));
const Quality = lazy(() => import("./pages/Quality"));


type Boot = { kind: "loading" } | { kind: "offline" } | { kind: "ready"; cfg: AppConfig; auth: SignIn };

export function App() {
  const [boot, setBoot] = useState<Boot>({ kind: "loading" });
  const [expired, setExpired] = useState(false);

  useEffect(() => {
    (async () => {
      try {
        const r = await fetch("/api/config");
        if (!r.ok) throw new Error(String(r.status));
        const cfg = (await r.json()) as AppConfig;
        setBoot({ kind: "ready", cfg, auth: await startAuth(cfg) });
      } catch {
        setBoot({ kind: "offline" });
      }
    })();
    setUnauthorizedHandler(() => setExpired(true));
  }, []);

  if (boot.kind === "loading") return <div className="boot">Loading…</div>;
  if (boot.kind === "offline")
    return (
      <Gate title="Can't reach the assistant service">
        <p>Start the API, then reload this page.</p>
        <code className="cmd">uv run uvicorn inquiry.api.main:app --reload</code>
      </Gate>
    );
  const { cfg, auth } = boot;
  return (
    <ConfigCtx.Provider value={cfg}>
      <ToastHost>
        {auth.state === "not-configured" ? (
          <Gate title="Sign-in isn't set up for this web app">
            <p>
              The API requires sign-in (<code>AUTH_MODE=oidc</code>), but no Auth0 Single Page Application is configured. Create one in Auth0, add this site's address to its
              Allowed Callback, Logout and Web Origins URLs, and set <code>OIDC_SPA_CLIENT_ID</code> for the API.
            </p>
          </Gate>
        ) : auth.state === "signed-out" || expired ? (
          <Gate title={expired ? "Your sign-in has expired" : "Sign in to your AI care team"}>
            <p>
              Your conversations, health record, reports and weight plan are private to your account. Sign-in is handled by Auth0, so this app never sees your password.
            </p>
            <button type="button" className="btn primary" onClick={() => void signIn()}>
              <Icon name="login" /> {expired ? "Sign in again" : "Sign in"}
            </button>
          </Gate>
        ) : (
          <Shell signedIn={auth.state === "signed-in"} user={auth.state === "signed-in" ? auth.user : undefined} />
        )}
      </ToastHost>
    </ConfigCtx.Provider>
  );
}

function Gate({ title, children }: { title: string; children: ReactNode }) {
  return (
    <main className="page">
      <Desk compact={false} />
      <div className="welcome center-card" style={{ maxWidth: "none" }}>
        <h2>{title}</h2>
        {children}
      </div>
    </main>
  );
}

function Shell({ signedIn, user }: { signedIn: boolean; user?: User }) {
  const route = useRoute();
  const [drawer, setDrawer] = useState(false);
  const [userKey, setUserKey] = useState(0);
  const close = useCallback(() => setDrawer(false), []);
  useEscape(drawer, close);
  useEffect(() => {
    window.scrollTo({ top: 0 });
  }, [route.view]);

  const page = (() => {
    switch (route.view) {
      case "record":
        return <Record />;
      case "weight":
        return <Weight />;
      case "trackers":
        return <Trackers />;
      case "labs":
        return <Labs />;
      case "preventive":
        return <Preventive />;
      case "data":
        return <DataPage signedIn={signedIn} />;
      case "quality":
        return <Quality />;
      default:
        return <Chat key={`${userKey}`} sessionId={route.sessionId} />;
    }
  })();

  return (
    <div className="app" key={userKey}>
      <Sidebar
        route={route}
        open={drawer}
        onClose={close}
        signedIn={signedIn}
        user={user}
        onUserChange={() => {
          invalidate();
          setUserKey((k) => k + 1);
        }}
      />
      <div className="main">
        <div className="topbar">
          <button type="button" className="icon-btn" onClick={() => setDrawer(true)} aria-label="Open the menu">
            <Icon name="menu" />
          </button>
          <span className="brand-text">Patient Assistant</span>
        </div>
        {route.view === "chat" ? (
          page
        ) : (
          <main className="page">
            <Desk compact />
            <Suspense fallback={<div className="boot">Loading…</div>}>{page}</Suspense>
          </main>
        )}
      </div>
    </div>
  );
}
