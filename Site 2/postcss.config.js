import { fileURLToPath } from "node:url";

export default {
  plugins: {
    // The config by path: Tailwind looks for it in the working directory, and the dev server is often started from
    // the repo root
    tailwindcss: { config: fileURLToPath(new URL("./tailwind.config.ts", import.meta.url)) },
    autoprefixer: {},
  },
};
