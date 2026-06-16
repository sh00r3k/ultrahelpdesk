import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import { resolve } from "node:path";

// Two role-based surfaces in ONE app, built as a multi-page bundle:
//   widget/index.html -> served by FastAPI at GET /widget/ (user support panel)
//   staff/index.html  -> served by FastAPI at GET /staff/  (operator console)
// base:'./' keeps every asset reference RELATIVE so the same build works behind
// any mount prefix (nginx /helpdesk, bare origin, ...). Output lands in the
// package's static/ dir so `pip install .` ships the bundle inside the wheel and
// api.py mounts it from importlib resources — no extra copy step at deploy time.
export default defineConfig({
  base: "./",
  plugins: [react()],
  build: {
    outDir: resolve(__dirname, "../src/ultrahelpdesk/static"),
    emptyOutDir: true,
    rollupOptions: {
      input: {
        widget: resolve(__dirname, "widget/index.html"),
        staff: resolve(__dirname, "staff/index.html"),
      },
    },
  },
  server: {
    host: "127.0.0.1",
    port: 5174,
    strictPort: true,
  },
});
