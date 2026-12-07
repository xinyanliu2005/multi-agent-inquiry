import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

declare const process: { env: Record<string, string | undefined> }; // Node, at build time

// `npm run dev` serves the app on :5173 and forwards API calls to the API on :8000, so the
// browser sees one origin (no CORS), as in production where FastAPI serves web/dist at "/".
const api = process.env.API_URL ?? "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": api, "/healthz": api },
  },
  build: { outDir: "dist", sourcemap: false, chunkSizeWarningLimit: 400 },
});
