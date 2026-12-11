// Playwright fixtures: ephemeral fake server, offline network guard, a
// controllable gate for basemap tile responses (the real MapLibre style
// loading dependency used by the deferred-render scenario) and flat terrain.
import { test as base, expect } from "@playwright/test";
import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { BASEMAP_TILE_PNG, solidPng, startFakeServer } from "./fake-api.mjs";

const require = createRequire(import.meta.url);
const MAPLIBRE_DIST = path.dirname(require.resolve("maplibre-gl/dist/maplibre-gl.js"));
// index.html loads these from unpkg; the lane serves the identical pinned
// release (tests/browser/package.json) from node_modules instead.
const LOCAL_ASSETS = new Map([
  ["https://unpkg.com/maplibre-gl@3.6.2/dist/maplibre-gl.js", ["maplibre-gl.js", "text/javascript"]],
  ["https://unpkg.com/maplibre-gl@3.6.2/dist/maplibre-gl.css", ["maplibre-gl.css", "text/css"]],
]);
const BASEMAP_STYLE_URL = "https://tiles.openfreemap.org/styles/liberty";
const BASEMAP_TILE = /^https:\/\/tiles\.openfreemap\.org\/test-raster\/\d+\/\d+\/\d+\.png$/;
// viewer.js adds AWS Terrain Tiles hillshade to every basemap style. Terrarium
// RGB (128, 0, 0) decodes to 0 m, so the stub is flat and the hillshade draws
// nothing over the grey basemap.
const TERRAIN_TILE = /^https:\/\/s3\.amazonaws\.com\/elevation-tiles-prod\/terrarium\/\d+\/\d+\/\d+\.png$/;
const TERRAIN_TILE_PNG = solidPng(256, 256, [128, 0, 0, 255]);
// Minimal offline style: no glyphs, sprites or vector tiles.
const BASEMAP_STYLE = {
  version: 8,
  sources: {
    "test-raster": {
      type: "raster",
      tiles: ["https://tiles.openfreemap.org/test-raster/{z}/{x}/{y}.png"],
      tileSize: 256,
      attribution: '<a href="https://openfreemap.org">OpenFreeMap</a> © OpenStreetMap contributors',
    },
  },
  layers: [
    { id: "background", type: "background", paint: { "background-color": "#e8e8e8" } },
    { id: "test-raster", type: "raster", source: "test-raster" },
  ],
};

class TileGate {
  constructor() {
    this.served = 0;
    this.held = [];
    this.holding = false;
  }
  hold() {
    this.holding = true;
  }
  async handle(route) {
    if (!this.holding) return this.#fulfill(route);
    this.held.push(route);
  }
  async release() {
    this.holding = false;
    const routes = this.held.splice(0);
    await Promise.all(routes.map((route) => this.#fulfill(route)));
    return routes.length;
  }
  async #fulfill(route) {
    this.served += 1;
    // MapLibre aborts tiles it no longer needs; a late fulfil is harmless.
    await route.fulfill({ status: 200, contentType: "image/png", body: BASEMAP_TILE_PNG }).catch(() => {});
  }
}

export const test = base.extend({
  fakeServer: [
    // eslint-disable-next-line no-empty-pattern
    async ({}, use) => {
      const server = await startFakeServer();
      await use(server);
      await server.close();
    },
    { scope: "worker" },
  ],
  baseURL: async ({ fakeServer }, use) => use(fakeServer.origin),
  tiles: async ({}, use) => use(new TileGate()),
  blockedRequests: [
    async ({ context, fakeServer, tiles }, use) => {
      const blocked = [];
      await context.route("**/*", async (route) => {
        const url = route.request().url();
        if (url.startsWith(`${fakeServer.origin}/`)) return route.continue();
        const asset = LOCAL_ASSETS.get(url);
        if (asset) {
          const body = await fs.readFile(path.join(MAPLIBRE_DIST, asset[0]));
          return route.fulfill({ status: 200, contentType: asset[1], body });
        }
        if (url === BASEMAP_STYLE_URL) {
          return route.fulfill({
            status: 200,
            contentType: "application/json",
            headers: { "access-control-allow-origin": "*" },
            body: JSON.stringify(BASEMAP_STYLE),
          });
        }
        if (BASEMAP_TILE.test(url)) return tiles.handle(route);
        if (TERRAIN_TILE.test(url)) {
          // MapLibre aborts tiles it no longer needs; a late fulfil is harmless.
          return route.fulfill({
            status: 200,
            contentType: "image/png",
            headers: { "access-control-allow-origin": "*" },
            body: TERRAIN_TILE_PNG,
          }).catch(() => {});
        }
        // The web font stylesheet is stubbed empty: text falls back to system-ui.
        if (url.startsWith("https://fonts.googleapis.com/css2?")) {
          return route.fulfill({ status: 200, contentType: "text/css", body: "" });
        }
        blocked.push(url);
        return route.abort("blockedbyclient");
      });
      await use(blocked);
      // Every scenario must stay fully offline.
      expect(blocked, "unexpected external requests").toEqual([]);
    },
    { auto: true },
  ],
  pageErrors: [
    async ({ page }, use) => {
      const errors = [];
      page.on("pageerror", (error) => errors.push(error.message));
      await use(errors);
      expect(errors, "uncaught page errors").toEqual([]);
    },
    { auto: true },
  ],
});

export { expect };
