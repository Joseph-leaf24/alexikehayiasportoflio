import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

/** The page <head> as shipped in index.html, parsed like a browser would. */
const html = readFileSync(resolve(process.cwd(), "index.html"), "utf8");
const head = new DOMParser().parseFromString(html, "text/html");
const meta = (key: string) => head.querySelector(`meta[name="${key}"]`)?.getAttribute("content") ?? "";

describe("page head (index.html)", () => {
  it("describes the site by its three disciplines", () => {
    expect(meta("description")).toMatch(/data science, data engineering and data analytics/i);
    expect(head.title).toBe("Alexi Kehayias — Data Science & AI Portfolio");
  });

  it("is a local-only copy: no links to the deployed site, no canonical or search-profile tags", () => {
    expect(html).not.toMatch(/github\.io|alexikehayiasportoflio/);
    expect(head.querySelector('link[rel="canonical"], script[type="application/ld+json"]')).toBeNull();
  });

  it("has link-preview tags that match the title and description", () => {
    const og = (key: string) => head.querySelector(`meta[property="og:${key}"]`)?.getAttribute("content");
    expect(og("title")).toBe(head.title);
    expect(og("description")).toBe(meta("description"));
    expect(meta("twitter:card")).toBe("summary");
  });

  it("self-hosts the three pixel fonts and uses an inline pixel-art icon", () => {
    // No third-party font requests: the fonts are bundled from @fontsource in main.tsx
    expect(html).not.toMatch(/fonts\.googleapis|fonts\.gstatic/);
    const main = readFileSync(resolve(process.cwd(), "src/main.tsx"), "utf8");
    for (const pkg of ["@fontsource/press-start-2p", "@fontsource/silkscreen", "@fontsource-variable/pixelify-sans"])
      expect(main).toContain(pkg);
    const icon = head.querySelector('link[rel="icon"]')?.getAttribute("href") ?? "";
    expect(icon).toMatch(/^data:image\/svg\+xml,/);
    expect(decodeURIComponent(icon)).toMatch(/shape-rendering='crispEdges'/);
  });

  it("keeps the <meta charset> the build's CSP injection looks for", () => {
    expect(html).toContain('<meta charset="UTF-8" />');
  });
});
