/// <reference types="vitest/config" />
import { fileURLToPath, URL } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  // Live mode (#26): the browser calls /api on this server, which forwards to the FastAPI backend,
  // so there is one origin and no CORS. Override the target with QCLUSTER_API_PROXY.
  server: { proxy: { "/api": process.env.QCLUSTER_API_PROXY ?? "http://127.0.0.1:8000" } },
  preview: { proxy: { "/api": process.env.QCLUSTER_API_PROXY ?? "http://127.0.0.1:8000" } },
  test: {
    environment: "jsdom",
    globals: true,
    setupFiles: ["./src/test/setup.ts"],
    // Whole UI flows (configure → run → save in IndexedDB → reopen) take 1–3 s alone; under a loaded
    // machine the 5 s default produced false timeouts.
    testTimeout: 15000,
  },
});
