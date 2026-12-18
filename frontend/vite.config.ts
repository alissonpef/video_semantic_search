import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig(({ command }) => {
  const api = process.env.CTRLF_API_URL || "http://127.0.0.1:8000";

  return {
    plugins: [react()],
    base: command === "build" ? "/ui/static/" : "/",
    build: {
      outDir: "dist",
      emptyOutDir: true,
    },
    server: {
      proxy: {
        "^/(health|videos|jobs|search|similar|identify|frames|crops)(/|\\?|$)":
          api,
        "/ui/config.json": api,
      },
    },
  };
});
