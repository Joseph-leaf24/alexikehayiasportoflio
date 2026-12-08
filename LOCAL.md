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
