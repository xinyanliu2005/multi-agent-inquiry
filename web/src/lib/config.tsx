// The API's public settings (GET /api/config), available to every component.
import { createContext, useContext } from "react";
import type { AppConfig } from "./auth";

export const DEFAULT_CONFIG: AppConfig = {
  auth_mode: "dev",
  oidc_issuer: "",
  oidc_spa_client_id: "",
  emergency_number: "911",
  crisis_hotline: "988",
  max_upload_mb: 10,
  dev_default_user: "dev-user",
};
export const ConfigCtx = createContext<AppConfig>(DEFAULT_CONFIG);
export const useConfig = () => useContext(ConfigCtx);
