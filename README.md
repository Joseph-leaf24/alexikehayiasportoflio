# Alexi Kehayias — Data Science & AI Portfolio

An interactive portfolio set in a voxel Cycladic village: WebGL cubes that break apart and re-form into
clusters, a neural network and data bars as you scroll, lit by the real time of day in Amsterdam. It presents
my projects across data science, data engineering and data analytics.

**Live site:** https://joseph-leaf24.github.io/alexikehayiasportoflio/

<!-- Workflow badges use repo-relative links, so they keep working if the repo is renamed.
     The number badges read JSON that each deploy publishes under /badges/ on the live site. -->

[![Code quality](../../actions/workflows/quality.yml/badge.svg)](../../actions/workflows/quality.yml)
[![Deploy](../../actions/workflows/deploy.yml/badge.svg)](../../actions/workflows/deploy.yml)
[![Site health](../../actions/workflows/site-health.yml/badge.svg)](../../actions/workflows/site-health.yml)
[![Tests](https://img.shields.io/endpoint?url=https%3A%2F%2Fjoseph-leaf24.github.io%2Falexikehayiasportoflio%2Fbadges%2Ftests.json)](../../actions/workflows/deploy.yml)
[![Coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fjoseph-leaf24.github.io%2Falexikehayiasportoflio%2Fbadges%2Fcoverage.json)](../../actions/workflows/deploy.yml)
[![Vulnerabilities](https://img.shields.io/endpoint?url=https%3A%2F%2Fjoseph-leaf24.github.io%2Falexikehayiasportoflio%2Fbadges%2Fvulnerabilities.json)](../../actions/workflows/deploy.yml)

[![Lighthouse performance](https://img.shields.io/endpoint?url=https%3A%2F%2Fjoseph-leaf24.github.io%2Falexikehayiasportoflio%2Fbadges%2Flighthouse-performance.json&logo=lighthouse&logoColor=white)](Site%201/lighthouserc.json)
[![Lighthouse accessibility](https://img.shields.io/endpoint?url=https%3A%2F%2Fjoseph-leaf24.github.io%2Falexikehayiasportoflio%2Fbadges%2Flighthouse-accessibility.json&logo=lighthouse&logoColor=white)](Site%201/lighthouserc.json)
[![Lighthouse best practices](https://img.shields.io/endpoint?url=https%3A%2F%2Fjoseph-leaf24.github.io%2Falexikehayiasportoflio%2Fbadges%2Flighthouse-best-practices.json&logo=lighthouse&logoColor=white)](Site%201/lighthouserc.json)
[![Lighthouse SEO](https://img.shields.io/endpoint?url=https%3A%2F%2Fjoseph-leaf24.github.io%2Falexikehayiasportoflio%2Fbadges%2Flighthouse-seo.json&logo=lighthouse&logoColor=white)](Site%201/lighthouserc.json)

Built with React, TypeScript, Vite, three.js and GSAP.

## Repository

| Folder | What it is |
| --- | --- |
| [`Site 1/`](Site%201/) | The live portfolio |
| [`Site 2/`](Site%202/) | A pixel-art edition, run locally only (see its README) |
| [`Projects/`](Projects/) | The original university project code and notebooks |
| `.github/` | The workflows that check, deploy and monitor the site |

## Checks and deployment

- **Every push to `main` that changes `Site 1/` or `.github/`** runs the checks: lint, types, unit tests
  (≥ 80% coverage), dependency audit, browser and accessibility tests on desktop and phone, Lighthouse, the
  Docker image, workflow lint, Python lint and a secrets scan. Only if all pass is the site built, deployed
  to GitHub Pages and checked live.
- **Pull requests and other branches** run the same checks without deploying.
- **Every Monday** a health check confirms the live site responds and its external links still work.

## License

Copyright © 2025–2026 Alexi Kehayias. All rights reserved. See [LICENSE](LICENSE).

## Run it locally

Needs Node.js 22 or newer. Run everything from `Site 1/`:

```bash
cd "Site 1"
npm ci
npm run dev          # http://localhost:8080/alexikehayiasportoflio/
```

| Command | What it does |
| --- | --- |
| `npm run build` / `npm run preview` | Build the static site to `dist/` / serve that build |
| `npm run docker` | Build and run the site in a container (`docker compose down` stops it) |
| `npm test` / `npm run test:coverage` | Unit tests / with coverage |
| `npm run test:e2e` | Build, then run the Playwright browser and accessibility tests |
| `npm run lint` / `npm run typecheck` | ESLint / TypeScript |
| `npm run scan:secrets` | Scan the repository for committed keys and passwords |

Add `?quality=low` or `?quality=mid` to the URL for a lighter 3D scene, or `?time=16:30` to see it at another
time of day (Amsterdam time).
