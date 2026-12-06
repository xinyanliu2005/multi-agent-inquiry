// Who is calling the API. Two modes, chosen by the API (GET /api/config):
//   dev:  the X-User-Id header, from a user id kept in this browser (local development only)
//   oidc: an Auth0 ID token as a Bearer token, from Auth0's hosted login (Authorization Code +
//         PKCE; this app never sees a password). Needs an Auth0 Single Page Application whose
//         client id the API accepts (OIDC_SPA_CLIENT_ID).
// The Auth0 SDK loads only in oidc mode, so dev mode (and the first paint) skip it.
import type { Auth0Client, User } from "@auth0/auth0-spa-js";

export type AppConfig = {
  auth_mode: "dev" | "oidc";
  oidc_issuer: string;
  oidc_spa_client_id: string;
  emergency_number: string;
  crisis_hotline: string;
  max_upload_mb: number;
  dev_default_user: string;
};

const DEV_USER_KEY = "pa.devUser";
let auth0: Auth0Client | null = null;
let mode: AppConfig["auth_mode"] = "dev";
let devDefault = "dev-user";

function safeGet(key: string): string | null {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}

export function devUser(): string {
  return safeGet(DEV_USER_KEY) || devDefault;
}

export function setDevUser(id: string): void {
  try {
    localStorage.setItem(DEV_USER_KEY, id);
  } catch {
    /* private window: the change lasts until reload */
  }
}

export type SignIn =
  | { state: "dev" }
  | { state: "signed-in"; user: User | undefined }
  | { state: "signed-out" }
  | { state: "not-configured" };

/** Set up sign-in for the configured mode; finishes a redirect back from Auth0 if any. */
export async function startAuth(cfg: AppConfig): Promise<SignIn> {
  mode = cfg.auth_mode;
  devDefault = cfg.dev_default_user || "dev-user";
  if (mode === "dev") return { state: "dev" };
  if (!cfg.oidc_spa_client_id || !cfg.oidc_issuer) return { state: "not-configured" };
  const { createAuth0Client } = await import("@auth0/auth0-spa-js");
  auth0 = await createAuth0Client({
    domain: new URL(cfg.oidc_issuer).host,
    clientId: cfg.oidc_spa_client_id,
    authorizationParams: { redirect_uri: window.location.origin + "/" },
    // Cached in this browser so a reload keeps you signed in; refresh tokens rotate.
    useRefreshTokens: true,
    cacheLocation: "localstorage",
  });
  const params = new URLSearchParams(window.location.search);
  if (params.has("code") && params.has("state")) {
    await auth0.handleRedirectCallback();
    window.history.replaceState({}, "", window.location.pathname + window.location.hash);
  }
  if (!(await auth0.isAuthenticated())) return { state: "signed-out" };
  return { state: "signed-in", user: await auth0.getUser() };
}

export async function signIn(): Promise<void> {
  await auth0?.loginWithRedirect();
}

export async function signOut(): Promise<void> {
  await auth0?.logout({ logoutParams: { returnTo: window.location.origin + "/" } });
}

/** Headers that identify the caller. `fresh` asks Auth0 for new tokens (after a 401). */
export async function authHeaders(fresh = false): Promise<Record<string, string>> {
  if (mode === "dev" || !auth0) return { "X-User-Id": devUser() };
  if (fresh) await auth0.getTokenSilently({ cacheMode: "off" });
  else await auth0.getTokenSilently(); // refreshes the ID token too when it's near expiry
  const claims = await auth0.getIdTokenClaims();
  return claims?.__raw ? { Authorization: `Bearer ${claims.__raw}` } : {};
}
