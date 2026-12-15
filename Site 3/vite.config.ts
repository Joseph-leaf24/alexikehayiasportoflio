import { defineConfig } from "vite";
import react from "@vitejs/plugin-react-swc";
// @ts-expect-error a plain Node script, without types
import { localData } from "./scripts/local-data-server.mjs";

// Site 3 runs locally only. Port 8082 keeps it clear of Site 1 (8080) and Site 2 (8081).
export default defineConfig({
  server: {
    host: "::",
    port: 8082,
    strictPort: true,
  },
  preview: {
    port: 4175,
  },
  plugins: [react(), localData()],
  build: {
    sourcemap: false,
  },
});
