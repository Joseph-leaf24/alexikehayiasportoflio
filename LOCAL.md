# Running locally

Needs Node.js 22 or newer.

## Site 1 (the live site)

```bash
cd "Site 1"
npm ci
npm run dev          # http://localhost:8080/alexikehayiasportoflio/
```

| Command | What it does |
| --- | --- |
| `npm run build` / `npm run preview` | Build the static site / serve that build |
| `npm test` / `npm run test:coverage` | Unit tests / with coverage |
| `npm run test:e2e` | Browser tests |
| `npm run lint` / `npm run typecheck` | ESLint / TypeScript |

Pushing to `main` deploys it.

## Site 2 (local only)

```bash
cd "Site 2"
npm install
npm run dev          # http://localhost:8081
```

`npm run build` then `npm run preview` serves a production build on port 4174. Checks: `npm run lint`,
`npm run typecheck`, `npx vitest run --maxWorkers=2`.

## Site 3 (local only)

A pan-and-zoom pixel-art map of the EU. See `Site 3/README.md`.

```bash
cd "Site 3"
npm install
npm run dev          # http://localhost:8082
```

Checks: `npm run lint`, `npm run typecheck`, `npm run format:check`, `npm test`. `npm run build:data`
rebuilds the map data from Natural Earth and GeoNames.
