import { defineConfig } from "vite";
import react from "@vitejs/plugin-react-swc";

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
  plugins: [react()],
  build: {
    sourcemap: false,
  },
});
