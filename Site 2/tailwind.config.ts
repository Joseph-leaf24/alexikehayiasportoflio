import type { Config } from "tailwindcss";

// The site is styled with hand-written CSS in src/index.css. Tailwind supplies the base reset
// and a handful of utility classes used in components, such as sizes and sr-only.
export default {
  // Relative to this file, not the working directory: the dev server is often started from the repo root
  content: { relative: true, files: ["./index.html", "./src/**/*.{ts,tsx}"] },
  theme: {
    extend: {},
  },
  plugins: [],
} satisfies Config;
