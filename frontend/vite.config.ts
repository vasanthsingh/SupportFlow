/// <reference types="vitest/config" />
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const backend = process.env.BACKEND_URL ?? "http://localhost:8000";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    // Same-origin in the browser, so the HttpOnly session cookie and CSRF cookie just work.
    proxy: { "/api": backend, "/health": backend },
  },
  build: { chunkSizeWarningLimit: 1000 },
  test: { environment: "jsdom", setupFiles: ["./src/test-setup.ts"] },
});
