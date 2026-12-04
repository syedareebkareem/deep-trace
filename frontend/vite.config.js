import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// DeepTrace frontend (Phase P1.6).
//
// WHY A PROXY: the browser enforces the same-origin policy, so a page
// served from :5173 cannot read a response from :8000 - it would be
// blocked as cross-origin. Two fixes exist: CORS headers on the API
// (which backend/api/app.py already sets for dev origins) or a dev
// proxy. We configure BOTH: the proxy is what `npm run dev` actually
// uses, so the frontend code can call relative paths like
// `/api/scans` and never has to know which port the API is on. That
// also means production - where Vite serves the built UI from the same
// FastAPI process - needs no code change at all.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: true,
      },
    },
  },
});
