# GNN-VIEW frontend

Next.js (App Router) + React + TypeScript. The map is Leaflet with a deck.gl overlay for
nodes and edges; charts are D3.

## Run

Inside Docker Compose the frontend starts with the rest of the stack (see the root README).
Standalone:

```bash
yarn install
BACKEND_URL=http://localhost:8080 yarn dev     # http://localhost:3000
yarn lint && yarn build                        # what the production image runs
```

`BACKEND_URL` and `CARTO_API_KEY` are read on the server at request time. The optional
feature switches in `src/lib/config.ts` are read at build or dev-server start.

## Structure

```text
app/                    page and layout; the layout injects the colour palette as CSS variables
src/components/gnn/     React components
  GNNExplorer.tsx         shell: graph and model catalogue, engine boot, layout
  useExplainMode.tsx      Explain-mode state, attribution requests, model upload, handlers
  InspectPanel.tsx        static markup of the statistics and threshold panel
  TourOverlay.tsx, useTours.ts   guided tours
  Explain*.tsx            Explain mode: map heatmap, timeline, panels, attribution drawer
src/explorer/           map engine, driven outside React's render cycle
  runtime.ts              the single object holding the engine's mutable state
  bridges.ts              `ui`: the setters through which the engine notifies React
  graphData.ts            viewport-bounded fetching and the bbox cache
  layers.ts               deck.gl layers and view sync with Leaflet
  inspect.ts              thresholds, sliders and distribution charts
  handlers.ts             event wiring, boot, reset
src/api/endpoints.ts    every backend URL the frontend calls
src/lib/                pure helpers (geometry, statistics, binary decoding), palette, constants
src/types/              shared types
```

## How the pieces talk

The engine in `src/explorer` owns the map and updates it on every pan and zoom frame, so it
does not go through React state. It keeps its state on `rt` (`runtime.ts`), writes
statistics and charts into the panel elements by id, and calls the setters on `ui`
(`bridges.ts`) when React needs to know something changed. React components never write to `rt` during
render; they call engine functions from event handlers and effects.

## Colours

The palette lives in `src/lib/colors.json`. Use the exports of `src/lib/colors.ts` in
TypeScript and the CSS variables it generates in stylesheets.
