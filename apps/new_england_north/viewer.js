const DEFAULTS = Object.freeze({
  displayRange: "new_england_north",
  sourceRegion: "new_england_north",
  workingRun: "prompt_two_candidate_exp02_fresh_test20_20260810",
  apiBase: `${window.location.origin}/api`,
  zoom: 1,
});

// Navigation stays unconstrained to the learned rectangle. This soft fit is
// only a visual reference: a small lower buffer lets users pull back farther
// before the map gently settles to the region overview.
const MAP_NAVIGATION = Object.freeze({
  softFitPaddingPx: 48, // Keep the soft overview just inside the viewport.
  zoomOverscroll: 0.85, // Less than one zoom level of deliberate elastic pull.
  bounceDurationMs: 360, // Short settle animation, close to a page-edge bounce.
});

const ZOOM_BOUNCE_EVENT = Object.freeze({ scenicZoomBounce: true });
const PROGRAMMATIC_CAMERA_EVENT = Object.freeze({
  scenicProgrammaticCamera: true,
});


let softMinimumZoom = null;
let zoomBounceActive = false;


const params = new URLSearchParams(window.location.search);
let CONFIG = {
  displayRange: params.get("source") || params.get("region") || params.get("display") || DEFAULTS.displayRange,
  sourceRegion: params.get("source") || params.get("region") || DEFAULTS.sourceRegion,
  workingRun: params.get("run") || DEFAULTS.workingRun,
};

let apiBase =
  params.get("api") ||
  (["localhost", "127.0.0.1"].includes(window.location.hostname) &&
  window.location.port === "3000"
    ? "http://localhost:8080"
    : DEFAULTS.apiBase);

const HEATMAP_SOURCE = "scenic-heatmap-source";
const HEATMAP_FILL = "scenic-heatmap-fill";
const ROUTE_SOURCE = "route-source";
const ROUTE_BASELINE = "route-baseline";
const ROUTE_SCENIC = "route-scenic";
const ROUTE_SCENIC_CORE = "route-scenic-core";
const ROUTE_ENDPOINT_SOURCE = "route-endpoint-source";
const ROUTE_ENDPOINT_CONNECTORS = "route-endpoint-connectors";
const ROUTE_SCENIC_GLOW = "route-scenic-glow";
const ROUTE_MARKER_SOURCE = "route-marker-source";
const ROUTE_MARKERS = "route-markers";
// One OpenMapTiles style for both themes: the light/dark look is entirely the
// palette below, so every theme gets the same landcover detail.
const BASEMAP_STYLE_URL = "https://tiles.openfreemap.org/styles/liberty";
const TERRAIN_SOURCE = "terrain-dem";
const TERRAIN_HILLSHADE = "terrain-hillshade";
// AWS Open Data Terrain Tiles (Tilezen Joerd), keyless; attribution per
// https://github.com/tilezen/joerd/blob/master/docs/attribution.md for the
// sources covering this region.
const TERRAIN_DEM_SOURCE = {
  type: "raster-dem",
  tiles: ["https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"],
  encoding: "terrarium",
  tileSize: 256,
  maxzoom: 15,
  attribution:
    '<a href="https://github.com/tilezen/joerd/blob/master/docs/attribution.md">Terrain Tiles</a>: ' +
    "USGS 3DEP, SRTM, GMTED2010; NOAA ETOPO1; " +
    "contains information licensed under the Open Government Licence – Canada",
};
const APP_SOURCE_IDS = new Set([
  HEATMAP_SOURCE, ROUTE_SOURCE, ROUTE_ENDPOINT_SOURCE, ROUTE_MARKER_SOURCE,
]);
const APP_LAYER_IDS = new Set([
  HEATMAP_FILL, ROUTE_BASELINE, ROUTE_SCENIC_GLOW, ROUTE_SCENIC, ROUTE_SCENIC_CORE,
  ROUTE_ENDPOINT_CONNECTORS, ROUTE_MARKERS,
]);
// Identity palette for map layers (mirrors the --forest/--fern/--lime/--ivory tokens).
const MAP_COLORS = {
  forest: "#142c22",
  fern: "#367652",
  lime: "#bceb69",
  ivory: "#f7f8f2",
  white: "#ffffff",
  fastest: "#9aa89c",
};
// Scenic overlay ramp: [normalized score, hex, alpha 0-255]. Mirrors
// SCENIC_HEATMAP_RAMP in src/scenicdriver/app_api/main.py, which paints the PNG.
const SCENIC_RAMP = [
  [0, "#142c22", 0],
  [0.3, "#367652", 72],
  [0.6, "#86c45c", 150],
  [0.8, "#bceb69", 200],
  [1, "#f5eb5f", 235],
];
// Legend swatch key: the ramp's hues, opaque, low at the bottom.
const SCENIC_RAMP_CSS = `linear-gradient(to top, ${SCENIC_RAMP.map(
  ([score, color]) => `${color} ${score * 100}%`
).join(", ")})`;
// Basemap theming: each fetched layer gets a palette role from the first rule
// it matches (type, source-layer and id); layers without a rule keep their paint.
// The "relief" role marks the style's own shaded-relief raster, which the
// terrain hillshade replaces.
const BASEMAP_ROLE_RULES = [
  ["ground", { type: "background" }],
  ["relief", { type: "raster", match: /natural_earth/ }],
  ["shield", { type: "symbol", match: /shield/ }],
  ["waterLabel", { type: "symbol", match: /water/ }],
  ["label", { type: "symbol" }],
  ["waterway", { sourceLayer: "waterway" }],
  ["water", { sourceLayer: "water" }],
  ["wood", { match: /wood|forest/ }],
  // National/state forests and parks: mostly woodland here, so not meadow-pale.
  ["protected", { sourceLayer: "park" }],
  ["park", { match: /park|grass|pitch|track|cemetery|wetland/ }],
  ["building", { sourceLayer: "building" }],
  ["ground", { sourceLayer: "transportation", match: /pier|dashline/ }],
  ["casing", { sourceLayer: "transportation", match: /casing/ }],
  ["rail", { sourceLayer: "transportation", match: /rail/ }],
  ["road", { sourceLayer: "transportation" }],
  ["landuse", { sourceLayer: /^(landuse|landcover|aeroway)$/ }],
  ["boundary", { sourceLayer: "boundary" }],
];
// Lime and yellow stay off the basemap: they belong to the route and overlay.
const BASEMAP_PALETTES = {
  light: {
    ground: "#c8dca6", landuse: "#d2e0b6", park: "#d8e9ba", wood: "#93bc78", protected: "#a3c78a",
    water: "#7fb5c2", waterway: "#5f9cab", building: "#d6dcc6",
    road: "#fdfcf6", casing: "#9fae92", rail: "#8f9c88", boundary: "#5d7564",
    label: "#171b19", waterLabel: "#245d69", shield: "#171b19",
    halo: "rgba(247, 248, 242, 0.9)", waterHalo: "rgba(247, 248, 242, 0.75)",
  },
  dark: {
    ground: "#768659", landuse: "#7f8f64", park: "#8da06f", wood: "#5e6c47", protected: "#65744d",
    water: "#a6c5c8", waterway: "#8fb3b7", building: "#85916c",
    road: "#efe9cf", casing: "#4c573a", rail: "#c9c4a8", boundary: "#e0dcc0",
    label: "#f7f4e2", waterLabel: "#24464c", shield: "#171b19",
    halo: "rgba(42, 50, 32, 0.85)", waterHalo: "rgba(198, 219, 220, 0.8)",
  },
};
// Landcover fills are opaque enough to read as forest/meadow at regional zoom.
const BASEMAP_FILL_OPACITY = { wood: 0.9, protected: 0.6, park: 0.75, landuse: 0.8 };
// Casings fade in from z9 unless the style already fades them itself.
const BASEMAP_CASING_OPACITY = ["interpolate", ["linear"], ["zoom"], 8, 0, 10, 1];
const BASEMAP_ROAD_WIDTH_SCALE = 0.7;
// Hillshade sits above land fills and below water, roads, overlay and labels.
const TERRAIN_BELOW_ROLES = new Set(["ground", "landuse", "protected", "park", "wood"]);
const TERRAIN_HILLSHADE_PAINT = {
  light: {
    "hillshade-exaggeration": ["interpolate", ["linear"], ["zoom"], 5, 1, 9, 0.75, 13, 0.5],
    "hillshade-shadow-color": "#1a4a2c",
    "hillshade-highlight-color": "rgba(252, 249, 230, 0.7)",
    "hillshade-accent-color": "#24573a",
    "hillshade-illumination-direction": 315,
  },
  dark: {
    "hillshade-exaggeration": ["interpolate", ["linear"], ["zoom"], 5, 1, 9, 0.8, 13, 0.55],
    "hillshade-shadow-color": "#192b1b",
    "hillshade-highlight-color": "rgba(238, 233, 196, 0.6)",
    "hillshade-accent-color": "#26391f",
    "hillshade-illumination-direction": 315,
  },
};
const DARK_SCHEME_QUERY = "(prefers-color-scheme: dark)";
let basemapSwitchSequence = 0;

function basemapRole(layer) {
  const sourceLayer = layer["source-layer"] || "";
  const key = `${sourceLayer} ${layer.id}`;
  const rule = BASEMAP_ROLE_RULES.find(([, test]) =>
    (!test.type || test.type === layer.type) &&
    (!test.sourceLayer || (test.sourceLayer instanceof RegExp
      ? test.sourceLayer.test(sourceLayer)
      : test.sourceLayer === sourceLayer)) &&
    (!test.match || test.match.test(key))
  );
  return rule ? rule[0] : null;
}

// Scales numeric widths, legacy {stops} functions and interpolate/step outputs.
function scaleLineWidth(width, factor) {
  if (typeof width === "number") return width * factor;
  if (width && Array.isArray(width.stops)) {
    return { ...width, stops: width.stops.map(([zoom, value]) => [zoom, scaleLineWidth(value, factor)]) };
  }
  if (Array.isArray(width) && (width[0] === "interpolate" || width[0] === "step")) {
    const firstOutput = width[0] === "interpolate" ? 4 : 2;
    return width.map((item, index) =>
      index >= firstOutput && (index - firstOutput) % 2 === 0 ? scaleLineWidth(item, factor) : item
    );
  }
  return width;
}

function themeBasemapLayer(layer, role, palette) {
  const paint = { ...(layer.paint || {}) };
  if (layer.type === "symbol") {
    paint["text-color"] = palette[role];
    paint["text-halo-color"] = role === "waterLabel" ? palette.waterHalo : palette.halo;
  } else if (layer.type === "background") {
    paint["background-color"] = palette[role];
  } else if (layer.type === "fill") {
    paint["fill-color"] = palette[role];
    if ("fill-outline-color" in paint) paint["fill-outline-color"] = palette[role];
    if (role in BASEMAP_FILL_OPACITY) paint["fill-opacity"] = BASEMAP_FILL_OPACITY[role];
  } else if (layer.type === "fill-extrusion") {
    paint["fill-extrusion-color"] = palette[role];
  } else if (layer.type === "line") {
    paint["line-color"] = palette[role];
    if ((role === "road" || role === "casing") && "line-width" in paint) {
      paint["line-width"] = scaleLineWidth(paint["line-width"], BASEMAP_ROAD_WIDTH_SCALE);
    }
    if (role === "casing" && !("line-opacity" in paint)) paint["line-opacity"] = BASEMAP_CASING_OPACITY;
  }
  return { ...layer, paint };
}

// Recolours the fetched style for the scheme and adds terrain hillshade in
// place of the style's own shaded-relief raster.
function muteBasemapStyle(style, scheme) {
  const palette = BASEMAP_PALETTES[scheme];
  const sources = { ...(style.sources || {}), [TERRAIN_SOURCE]: TERRAIN_DEM_SOURCE };
  const layers = [];
  const reliefSources = new Set();
  let hillshadeIndex = -1;
  for (const layer of style.layers || []) {
    const role = basemapRole(layer);
    if (role === "relief") {
      reliefSources.add(layer.source);
      continue;
    }
    if (hillshadeIndex < 0 && role && !TERRAIN_BELOW_ROLES.has(role)) hillshadeIndex = layers.length;
    layers.push(role ? themeBasemapLayer(layer, role, palette) : layer);
  }
  for (const source of reliefSources) {
    if (!layers.some((layer) => layer.source === source)) delete sources[source];
  }
  layers.splice(hillshadeIndex < 0 ? layers.length : hillshadeIndex, 0, {
    id: TERRAIN_HILLSHADE,
    type: "hillshade",
    source: TERRAIN_SOURCE,
    paint: { ...TERRAIN_HILLSHADE_PAINT[scheme] },
  });
  return { ...style, sources, layers };
}

function preferredBasemapScheme() {
  const query = typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia(DARK_SCHEME_QUERY)
    : null;
  return query && query.matches ? "dark" : "light";
}

async function switchBasemap(scheme) {
  const sequence = ++basemapSwitchSequence;
  const response = await fetch(BASEMAP_STYLE_URL);
  if (!response.ok) throw new Error(`Basemap style unavailable (${response.status})`);
  const nextStyle = muteBasemapStyle(await response.json(), scheme);
  // A newer scheme change superseded this fetch; its own switch wins.
  if (sequence !== basemapSwitchSequence) return false;
  const current = map.getStyle() || {};
  const appLayers = (current.layers || []).filter((layer) => APP_LAYER_IDS.has(layer.id));
  const sources = { ...(nextStyle.sources || {}) };
  for (const [id, source] of Object.entries(current.sources || {})) {
    if (APP_SOURCE_IDS.has(id)) sources[id] = source;
  }
  const baseLayers = (nextStyle.layers || []).filter((layer) => !APP_LAYER_IDS.has(layer.id));
  const heatmapLayer = appLayers.find((layer) => layer.id === HEATMAP_FILL);
  const routeLayers = appLayers.filter((layer) => layer.id !== HEATMAP_FILL);
  const layers = [...baseLayers];
  if (heatmapLayer) {
    const symbolIndex = layers.findIndex((layer) => layer.type === "symbol");
    layers.splice(symbolIndex < 0 ? layers.length : symbolIndex, 0, heatmapLayer);
  }
  layers.push(...routeLayers);
  map.setStyle({ ...nextStyle, sources, layers }, { diff: false });
  return true;
}

function installBasemapSchemeListener() {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
  const query = window.matchMedia(DARK_SCHEME_QUERY);
  const onChange = () => {
    switchBasemap(preferredBasemapScheme()).catch((error) => {
      console.warn("Basemap switch failed", error);
    });
  };
  if (typeof query.addEventListener === "function") query.addEventListener("change", onChange);
  else if (typeof query.addListener === "function") query.addListener(onChange);
}

const el = {
  apiStatus: document.getElementById("apiStatus"),
  regionSelect: document.getElementById("regionSelect"),
  runSelect: document.getElementById("runSelect"),
  regionStatus: document.getElementById("regionStatus"),
  routeForm: document.getElementById("routeForm"),
  startInput: document.getElementById("startInput"),
  endInput: document.getElementById("endInput"),
  startSuggestions: document.getElementById("startSuggestions"),
  endSuggestions: document.getElementById("endSuggestions"),
  detourFactor: document.getElementById("detourFactor"),
  detourOut: document.getElementById("detourOut"),
  avoidHighways: document.getElementById("avoidHighways"),
  submitRoute: document.getElementById("submitRoute"),
  routeTitle: document.getElementById("routeTitle"),
  routeOutput: document.getElementById("routeOutput"),
  routeStatus: document.getElementById("routeStatus"),
  trainingResults: document.getElementById("trainingResults"),
  clearRoute: document.getElementById("clearRoute"),
  clearStartBtn: document.getElementById("clearStartBtn"),
  clearEndBtn: document.getElementById("clearEndBtn"),
  inspector: document.getElementById("inspector"),
  inspectorScore: document.getElementById("inspectorScore"),
  inspectorCoords: document.getElementById("inspectorCoords"),
  routeResultsDialog: document.getElementById("routeResultsDialog"),
  verboseRouteResults: document.getElementById("verboseRouteResults"),
  routeDiagnostics: document.getElementById("routeDiagnostics"),
  scenicDistance: document.getElementById("scenicDistance"),
  scenicDuration: document.getElementById("scenicDuration"),
  scenicScore: document.getElementById("scenicScore"),
  scenicRawScore: document.getElementById("scenicRawScore"),
  scenicNormalizedScore: document.getElementById("scenicNormalizedScore"),
  scenicDistanceDelta: document.getElementById("scenicDistanceDelta"),
  scenicDurationDelta: document.getElementById("scenicDurationDelta"),
  scenicScoreDelta: document.getElementById("scenicScoreDelta"),
  baselineDistance: document.getElementById("baselineDistance"),
  baselineDuration: document.getElementById("baselineDuration"),
  baselineScore: document.getElementById("baselineScore"),
  baselineRawScore: document.getElementById("baselineRawScore"),
  baselineNormalizedScore: document.getElementById("baselineNormalizedScore"),
  scenicScoreUpliftAbsolute: document.getElementById("scenicScoreUpliftAbsolute"),
  scenicScoreUpliftRelative: document.getElementById("scenicScoreUpliftRelative"),
  requestedDetourCap: document.getElementById("requestedDetourCap"),
  appliedDetourCap: document.getElementById("appliedDetourCap"),
  actualDurationRatio: document.getElementById("actualDurationRatio"),
  optimizationMode: document.getElementById("optimizationMode"),
  searchMode: document.getElementById("searchMode"),
  searchTimeLimit: document.getElementById("searchTimeLimit"),
  searchLabelsGenerated: document.getElementById("searchLabelsGenerated"),
  searchLabelsExpanded: document.getElementById("searchLabelsExpanded"),
  searchLabelsPruned: document.getElementById("searchLabelsPruned"),
  searchMaxFrontierSize: document.getElementById("searchMaxFrontierSize"),
  searchRemainingFrontierSize: document.getElementById("searchRemainingFrontierSize"),
  searchElapsed: document.getElementById("searchElapsed"),
  searchDeadlineReached: document.getElementById("searchDeadlineReached"),

  optimizationStatus: document.getElementById("optimizationStatus"),
  optimalityGap: document.getElementById("optimalityGap"),
  certifiedUpperBound: document.getElementById("certifiedUpperBound"),
  sameRoute: document.getElementById("sameRoute"),
  noBetterRouteReason: document.getElementById("noBetterRouteReason"),
  shareRouteBtn: document.getElementById("shareRouteBtn"),
  closeRouteDialogBtn: document.getElementById("closeRouteDialogBtn"),
  dockSummary: document.getElementById("dockSummary"),
  dockScenicDistance: document.getElementById("dockScenicDistance"),
  dockScenicMeta: document.getElementById("dockScenicMeta"),
  dockBaselineDistance: document.getElementById("dockBaselineDistance"),
  dockBaselineMeta: document.getElementById("dockBaselineMeta"),
  openRouteDetails: document.getElementById("openRouteDetails"),
  controlPanel: document.getElementById("controlPanel"),
};
let routeRequestSequence = 0;
let activeRouteRequest = null;
let pendingRouteRender = null;
let verboseRouteResults = false;
let latestRoutePayload = null;
let displayedRouteRequest = null;
let mapReady = false;
let sharedRequestPending = false;

let map;
let latestHeatmap = null;
const selectedRoutePoints = { start: null, end: null };
let selectedRegionMetadata = null;
let activeRegionBounds = null;

function api(path) {
  return `${apiBase.replace(/\/+$/, "")}${path}`;
}

const FETCH_DEADLINE_MS = 15000;

async function fetchWithDeadline(url, options = {}, consume = (response) => response.json()) {
  const controller = new AbortController();
  const abort = () => controller.abort();
  options.signal?.addEventListener("abort", abort, { once: true });
  if (options.signal?.aborted) abort();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, FETCH_DEADLINE_MS);
  try {
    const response = await fetch(url, { ...options, signal: controller.signal });
    const body = await consume(response);
    return { response, body };
  } catch (error) {
    if (timedOut) throw new Error("Request timed out after 15 seconds. Please try again.");
    throw error;
  } finally {
    clearTimeout(timer);
    options.signal?.removeEventListener("abort", abort);
  }
}

function resolveRegionSelection(payload, requestedRegion, requestedRun) {
  const regions = Array.isArray(payload?.regions)
    ? payload.regions.filter(
        (region) => region && typeof region.region === "string" && region.region.trim()
      )
    : [];
  if (!regions.length) throw new Error("API returned no supported regions");
  const requested = String(requestedRegion || "").toLowerCase();
  const region =
    regions.find((item) => item.region.toLowerCase() === requested) ||
    regions.find((item) => item.is_default) ||
    regions.find((item) => item.region.toLowerCase() === DEFAULTS.sourceRegion) ||
    regions[0];
  const latestRun =
    typeof region.latest_run_name === "string" && region.latest_run_name.trim()
      ? region.latest_run_name
      : null;
  return {
    regions,
    region,
    run: requestedRun === latestRun ? requestedRun : latestRun,
  };
}

function boundsFromRegion(region) {
  const bbox = region?.bbox;
  if (
    !bbox ||
    !["min_lon", "min_lat", "max_lon", "max_lat"].every((key) =>
      typeof bbox[key] === "number" && Number.isFinite(bbox[key])
    ) ||
    bbox.min_lon < -180 || bbox.max_lon > 180 ||
    bbox.min_lat < -90 || bbox.max_lat > 90 ||
    bbox.min_lon >= bbox.max_lon || bbox.min_lat >= bbox.max_lat
  ) {
    throw new Error("API returned invalid region bounds");
  }
  return [
    [bbox.min_lon, bbox.min_lat],
    [bbox.max_lon, bbox.max_lat],
  ];
}

function regionCamera(region) {
  if (!activeRegionBounds) return null;
  const center = region?.map?.center;
  const lon = Number(center?.lon);
  const lat = Number(center?.lat);
  const zoom = Number(region?.map?.zoom);
  return {
    center:
      Number.isFinite(lon) && Number.isFinite(lat)
        ? [lon, lat]
        : [
            (activeRegionBounds[0][0] + activeRegionBounds[1][0]) / 2,
            (activeRegionBounds[0][1] + activeRegionBounds[1][1]) / 2,
          ],
    zoom: Number.isFinite(zoom) ? zoom : DEFAULTS.zoom,
  };
}

function selectionUrl(region, run) {
  const url = new URL(window.location.href);
  url.searchParams.set("source", region);
  if (run) url.searchParams.set("run", run);
  else url.searchParams.delete("run");
  url.searchParams.delete("region");
  url.searchParams.delete("display");
  return url;
}

function populateRegionControls(selection) {
  if (!el.regionSelect || !el.runSelect) return;
  el.regionSelect.replaceChildren(
    ...selection.regions.map((region) => {
      const option = document.createElement("option");
      option.value = region.region;
      option.textContent = region.display_name || region.region;
      option.dataset.run = region.latest_run_name || "";
      option.selected = region === selection.region;
      return option;
    })
  );
  const runOption = document.createElement("option");
  runOption.value = selection.run || "";
  runOption.textContent = selection.run || "No run available";
  el.runSelect.replaceChildren(runOption);
  el.regionSelect.disabled = false;
  el.runSelect.disabled = !selection.run;
}

function validHeatmapMetadata(payload) {
  const bounds = payload?.bounds;
  return (
    Number.isInteger(payload?.tile_zoom) &&
    payload.tile_zoom > 0 &&
    bounds &&
    ["min_lon", "min_lat", "max_lon", "max_lat"].every(
      (key) => Number.isFinite(Number(bounds[key]))
    )
  );
}

async function loadSupportedRegions() {
  const { response, body } = await fetchWithDeadline(api("/v1/regions"));
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  const selection = resolveRegionSelection(
    body,
    CONFIG.sourceRegion,
    params.get("run")
  );
  const bounds = boundsFromRegion(selection.region);
  selectedRegionMetadata = selection.region;
  activeRegionBounds = bounds;
  CONFIG = {
    ...CONFIG,
    displayRange: selection.region.display_name || selection.region.region,
    sourceRegion: selection.region.region,
    workingRun: selection.run,
  };
  populateRegionControls(selection);
  setText(
    el.regionStatus,
    selection.run
      ? `${CONFIG.displayRange} · ${selection.run}`
      : `${CONFIG.displayRange} has no configured scenic run`
  );
  if (params.has("region") || params.has("source") || params.has("run")) {
    const alignedUrl = selectionUrl(CONFIG.sourceRegion, CONFIG.workingRun);
    if (alignedUrl.href !== window.location.href) {
      window.history.replaceState(null, "", alignedUrl);
    }
  }
  return selection;
}


function routePlanningIntentionallyDisabled(region = selectedRegionMetadata) {
  return region?.route_planning_enabled === false;
}


function routePlanningAvailable(region = selectedRegionMetadata) {
  return Boolean(region) && !routePlanningIntentionallyDisabled(region) && region.graph_exists === true;
}

function updateRouteControls() {
  const available = mapReady && Boolean(CONFIG.workingRun) && routePlanningAvailable();
  for (const control of [el.startInput, el.endInput, el.detourFactor, el.avoidHighways]) {
    if (control) control.disabled = !available;
  }
  if (el.submitRoute) el.submitRoute.disabled = !available || Boolean(activeRouteRequest);
}

function setText(node, text) {
  if (node) node.textContent = text;
}

function setApiStatus(text, kind = "") {
  if (!el.apiStatus) return;
  el.apiStatus.textContent = text;
  el.apiStatus.classList.toggle("ok", kind === "ok");
  el.apiStatus.classList.toggle("warn", kind === "warn");
}

function setRouteOutput(title, html) {
  setText(el.routeTitle, title);
  if (el.routeOutput) el.routeOutput.innerHTML = html;
}

function setPublicRouteStatus(message, invalidEndpoints = []) {
  setText(el.routeStatus, message);
  for (const endpoint of ["start", "end"]) {
    el[`${endpoint}Input`]?.setAttribute("aria-invalid", String(invalidEndpoints.includes(endpoint)));
  }
}

function setShareState(available, label = "Share unavailable") {
  if (!el.shareRouteBtn) return;
  el.shareRouteBtn.disabled = !available;
  el.shareRouteBtn.textContent = available ? "Share" : label;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatNumber(value, digits = 1) {
  if (value === null || value === undefined || value === "") return "--";
  const n = Number(value);
  return Number.isFinite(n) ? n.toFixed(digits) : "--";
}

function renderTrainingResults(payload) {
  const metrics = payload?.metrics;
  const valid =
    typeof payload?.run_name === "string" &&
    payload.run_name.length > 0 &&
    typeof payload?.checkpoint === "string" &&
    payload.checkpoint.length > 0 &&
    typeof payload?.updated_at === "string" &&
    payload.updated_at.length > 0 &&
    metrics &&
    ["corr", "mae", "rmse"].every(
      (key) => typeof metrics[key] === "number" && Number.isFinite(metrics[key])
    ) &&
    Number.isInteger(metrics.samples);
  if (!valid) throw new Error("invalid training result");

  const title = document.createElement("strong");
  title.textContent = payload.run_name;
  const timestamp = document.createElement("span");
  timestamp.textContent = payload.updated_at;
  const metricGrid = document.createElement("div");
  metricGrid.className = "training-metrics";
  const metricValues = [
    ["Correlation", metrics.corr.toFixed(3)],
    ["MAE", metrics.mae.toFixed(3)],
    ["RMSE", metrics.rmse.toFixed(3)],
    ["Samples", String(metrics.samples)],
  ];
  for (const [labelText, valueText] of metricValues) {
    const metric = document.createElement("div");
    const label = document.createElement("span");
    label.textContent = labelText;
    const value = document.createElement("strong");
    value.textContent = valueText;
    metric.append(label, value);
    metricGrid.appendChild(metric);
  }
  const checkpoint = document.createElement("span");
  checkpoint.textContent = `Checkpoint: ${payload.checkpoint.split(/[\\/]/).pop()}`;
  el.trainingResults.className = "route-output training-results";
  el.trainingResults.replaceChildren(title, timestamp, metricGrid, checkpoint);
}

async function loadTrainingResults() {
  try {
    const { response, body } = await fetchWithDeadline(api("/v1/training-results"));
    if (!response.ok) throw new Error(String(response.status));
    renderTrainingResults(body);
  } catch {
    el.trainingResults.className = "route-output route-error";
    el.trainingResults.textContent = "Remote training results are unavailable.";
  }
}

function parsePoint(value) {
  const match = String(value || "").trim().match(/^\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*$/);
  if (!match) return null;
  const lat = Number(match[1]);
  const lon = Number(match[2]);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
  if (Math.abs(lat) > 90 || Math.abs(lon) > 180) return null;
  return { lat, lon };
}

function lngLatToTile(lng, lat, zoom) {
  const scale = 2 ** zoom;
  const latitude = Math.max(-85.05112878, Math.min(85.05112878, lat));
  return {
    x: Math.floor(((lng + 180) / 360) * scale),
    y: Math.floor(
      ((1 - Math.asinh(Math.tan((latitude * Math.PI) / 180)) / Math.PI) / 2) *
        scale
    ),
  };
}




function removeLayer(id) {
  if (!map) return;
  if (map.getLayer(id)) map.removeLayer(id);
}

function removeSource(id) {
  if (!map) return;
  if (map.getSource(id)) map.removeSource(id);
}


function collectCoordinates(geometry, out) {
  if (!geometry) return;
  const visit = (coords) => {
    if (!Array.isArray(coords)) return;
    if (typeof coords[0] === "number" && typeof coords[1] === "number") {
      out.push(coords);
      return;
    }
    coords.forEach(visit);
  };
  visit(geometry.coordinates);
}

function boundsForGeojson(geojson) {
  const coords = [];
  geojson.features.forEach((feature) => collectCoordinates(feature.geometry, coords));
  if (!coords.length) return null;
  const bounds = new maplibregl.LngLatBounds(coords[0], coords[0]);
  coords.forEach((coord) => bounds.extend(coord));
  return bounds;
}

// Keep fitted routes clear of the bottom dock that spans the full width.
function routeFitPadding() {
  const panel = el.controlPanel?.getBoundingClientRect?.();
  const bottom = panel ? Math.round(window.innerHeight - panel.top) + 40 : 300;
  if (window.innerWidth < 760) return { top: 72, right: 32, bottom, left: 32 };
  return { top: 80, right: 72, bottom, left: 72 };
}

function fitToGeojson(geojson, options = {}) {
  const bounds = boundsForGeojson(geojson);
  if (!bounds) return;
  cancelZoomBounce();
  map.fitBounds(
    bounds,
    {
      padding: routeFitPadding(),
      duration: 600,
      maxZoom: options.maxZoom ?? 12,
    },
    PROGRAMMATIC_CAMERA_EVENT
  );
}


function syncZoomElasticity() {
  if (!map) return;
  if (!activeRegionBounds) {
    softMinimumZoom = null;
    map.setMinZoom(0);
    return;
  }
  const camera = map.cameraForBounds(activeRegionBounds, {
    padding: MAP_NAVIGATION.softFitPaddingPx,
  });
  if (Number.isFinite(camera?.zoom)) {
    softMinimumZoom = camera.zoom;
    map.setMinZoom(Math.max(0, softMinimumZoom - MAP_NAVIGATION.zoomOverscroll));
  }
}

function cancelZoomBounce() {
  if (!zoomBounceActive) return;
  zoomBounceActive = false;
  map.stop();
}

function handleZoomStart(event) {
  // Programmatic camera transitions explicitly cancel a pending bounce before
  // starting, then carry source metadata so this handler leaves them alone.
  if (
    zoomBounceActive &&
    !event?.scenicZoomBounce &&
    !event?.scenicProgrammaticCamera
  ) {
    cancelZoomBounce();
  }
}


function prefersReducedMotion() {
  return window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches === true;
}

function handleZoomEnd(event) {
  if (event?.scenicZoomBounce || event?.scenicProgrammaticCamera) {
    zoomBounceActive = false;
    return;
  }
  // A gesture that interrupted a bounce owns this zoomend; re-check it
  // rather than leaving the map below the soft region overview.
  zoomBounceActive = false;
  if (!activeRegionBounds || !Number.isFinite(softMinimumZoom) || map.getZoom() >= softMinimumZoom) return;
  zoomBounceActive = true;
  if (prefersReducedMotion()) {
    // jumpTo is immediate and keeps the correction from overriding the user's
    // reduced-motion preference.
    map.jumpTo({ zoom: softMinimumZoom }, ZOOM_BOUNCE_EVENT);
    return;
  }
  map.easeTo(
    {
      zoom: softMinimumZoom,
      duration: MAP_NAVIGATION.bounceDurationMs,
      easing: (progress) => 1 - (1 - progress) ** 3,
    },
    ZOOM_BOUNCE_EVENT
  );
}


async function loadHeatmap() {
  if (!CONFIG.workingRun) {
    throw new Error(`No scenic run is configured for ${CONFIG.displayRange}`);
  }
  const urlFor = (path) => {
    const url = new URL(api(path));
    url.searchParams.set("region", CONFIG.sourceRegion);
    url.searchParams.set("run_name", CONFIG.workingRun);
    return url;
  };
  const metadataUrl = urlFor("/v1/heatmap");
  metadataUrl.searchParams.set("max_points", "1");
  metadataUrl.searchParams.set("max_tiles", "1");
  const requireOk = (response) => {
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  };
  const metadataTask = fetchWithDeadline(metadataUrl, {}, async (response) => {
    requireOk(response);
    const payload = await response.json();
    if (!validHeatmapMetadata(payload)) throw new Error("API returned invalid learned heatmap metadata");
    return payload;
  });
  const imageTask = fetchWithDeadline(urlFor("/v1/heatmap-image"), {}, async (response) => {
    requireOk(response);
    return URL.createObjectURL(await response.blob());
  });
  // A grid is optional for the image: catch here, before either image task settles.
  const gridTask = fetchWithDeadline(urlFor("/v1/heatmap-scores.bin"), {}, async (response) => {
    requireOk(response);
    return {
      zoom: Number(response.headers.get("X-Scenic-Tile-Zoom")),
      minX: Number(response.headers.get("X-Scenic-Min-X")),
      minY: Number(response.headers.get("X-Scenic-Min-Y")),
      width: Number(response.headers.get("X-Scenic-Grid-Width")),
      height: Number(response.headers.get("X-Scenic-Grid-Height")),
      values: new DataView(await response.arrayBuffer()),
    };
  }).then(({ body }) => ({ grid: body }), (error) => ({ error }));
  try {
    const [{ body: payload }, { body: imageUrl }] = await Promise.all([metadataTask, imageTask]);
    const heatmap = {
      source: "api",
      imageUrl,
      bounds: payload.bounds,
      runName: payload.run_name,
      tileZoom: payload.tile_zoom,
      totalTiles: payload.total_tiles,
      normalization: payload.normalization,
      scoreGrid: null,
      inspectorError: "Score inspector loading…",
    };
    heatmap.gridReady = gridTask.then(({ grid, error }) => {
      if (!error && (
        grid.zoom !== payload.tile_zoom ||
        !Number.isInteger(grid.minX) ||
        !Number.isInteger(grid.minY) ||
        !Number.isInteger(grid.width) ||
        !Number.isInteger(grid.height) ||
        grid.values.byteLength !== grid.width * grid.height * 4
      )) error = new Error("API returned invalid learned score grid");
      heatmap.scoreGrid = error ? null : grid;
      heatmap.inspectorError = error ? `Score inspector unavailable: ${error.message || error}` : null;
      return heatmap;
    });
    latestHeatmap = heatmap;
    return heatmap;
  } catch (error) {
    latestHeatmap = null;
    setApiStatus("API: heatmap unavailable", "warn");
    throw new Error(`Learned heatmap unavailable: ${error.message || error}`);
  }
}

async function checkApiHealth() {
  try {
    const { response } = await fetchWithDeadline(api("/v1/healthz"));
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    setApiStatus("API: online", "ok");
  } catch {
    setApiStatus("API: offline", "warn");
  }
}



// Route lines bottom to top: fastest baseline, then the scenic route as a soft
// forest halo, a lime body and a white core, legible on light and dark basemaps.
const ROUTE_LINE_LAYERS = [
  [ROUTE_BASELINE, "baseline", {
    "line-color": MAP_COLORS.fastest,
    "line-width": 3,
    "line-opacity": 0.9,
    "line-dasharray": [1.2, 1.8],
  }],
  [ROUTE_SCENIC_GLOW, "scenic", {
    "line-color": MAP_COLORS.forest,
    "line-width": 14,
    "line-opacity": 0.4,
    "line-blur": 6,
  }],
  [ROUTE_SCENIC, "scenic", {
    "line-color": MAP_COLORS.lime,
    "line-width": 6,
    "line-opacity": 1,
  }],
  [ROUTE_SCENIC_CORE, "scenic", {
    "line-color": MAP_COLORS.white,
    "line-width": 2,
    "line-opacity": 0.9,
  }],
];

function routeLineLayer(id, routeKind, paint) {
  return {
    id,
    type: "line",
    source: ROUTE_SOURCE,
    filter: ["==", ["get", "route_kind"], routeKind],
    layout: { "line-join": "round", "line-cap": "round" },
    paint: { ...paint },
  };
}
function routeEndpointConnectorLayer() {
  return {
    id: ROUTE_ENDPOINT_CONNECTORS,
    type: "line",
    source: ROUTE_ENDPOINT_SOURCE,
    layout: { "line-join": "round", "line-cap": "round" },
    paint: {
      "line-color": MAP_COLORS.fern,
      "line-width": 2,
      "line-opacity": 0.95,
      "line-dasharray": [1, 1.5],
    },
  };
}

function routeMarkers(geojson) {
  const lines = (kind) => geojson.features.find((feature) =>
    feature?.properties?.route_kind === kind &&
    feature.geometry?.type === "LineString" &&
    feature.geometry.coordinates.length >= 2
  );
  const feature = lines("scenic") || lines("baseline");
  if (!feature) return { type: "FeatureCollection", features: [] };
  const coordinates = feature.geometry.coordinates;
  const point = (coordinate, kind) => ({
    type: "Feature",
    properties: { marker_kind: kind },
    geometry: { type: "Point", coordinates: coordinate },
  });
  return {
    type: "FeatureCollection",
    features: [point(coordinates[0], "start"), point(coordinates[coordinates.length - 1], "end")],
  };
}

function routeMarkerLayer() {
  const isStart = ["==", ["get", "marker_kind"], "start"];
  return {
    id: ROUTE_MARKERS,
    type: "circle",
    source: ROUTE_MARKER_SOURCE,
    paint: {
      "circle-radius": 6,
      "circle-color": ["case", isStart, MAP_COLORS.lime, MAP_COLORS.forest],
      "circle-stroke-color": ["case", isStart, MAP_COLORS.forest, MAP_COLORS.ivory],
      "circle-stroke-width": 3,
    },
  };
}

function routeCoordinatesMatch(first, second) {
  return first.every((value, index) => {
    const difference = Math.abs(value - second[index]);
    return difference <= Math.max(1e-9, 1e-12 * Math.max(Math.abs(value), Math.abs(second[index])));
  });
}

function validateRouteCoordinate(value, label) {
  if (
    !Array.isArray(value) ||
    value.length !== 2 ||
    value.some((item) => typeof item !== "number" || !Number.isFinite(item))
  ) {
    throw new Error(`${label} must be a finite coordinate pair`);
  }
  const [lon, lat] = value;
  if (lon < -180 || lon > 180 || lat < -90 || lat > 90) {
    throw new Error(`${label} is outside coordinate bounds`);
  }
  return [lon, lat];
}
function routeRequestCoordinate(request, endpoint) {
  const value = request?.[endpoint];
  if (Array.isArray(value)) {
    if (value.length !== 2) {
      throw new Error(`requested ${endpoint} must be a finite coordinate pair`);
    }
    return validateRouteCoordinate([value[1], value[0]], `requested ${endpoint}`);
  }
  return validateRouteCoordinate(
    [value?.lon, value?.lat],
    `requested ${endpoint}`
  );
}

function buildRouteEndpointConnectors(geojson, request) {
  const connectors = { type: "FeatureCollection", features: [] };
  if (request === null || request === undefined) return connectors;
  const requestedStart = routeRequestCoordinate(request, "start");
  const requestedEnd = routeRequestCoordinate(request, "end");
  const scenicFeature = geojson.features.find(
    (feature) => feature.properties?.route_kind === "scenic"
  );
  const snappedStart = scenicFeature.geometry.coordinates[0];
  const snappedEnd = scenicFeature.geometry.coordinates.at(-1);
  const addConnector = (connectorKind, coordinates) => {
    if (routeCoordinatesMatch(coordinates[0], coordinates[1])) return;
    connectors.features.push({
      type: "Feature",
      properties: { connector_kind: connectorKind },
      geometry: { type: "LineString", coordinates },
    });
  };
  addConnector("start", [requestedStart, snappedStart]);
  addConnector("end", [snappedEnd, requestedEnd]);
  return connectors;
}


function validateRouteGeojson(geojson) {
  if (
    !geojson ||
    geojson.type !== "FeatureCollection" ||
    !Array.isArray(geojson.features)
  ) {
    throw new Error("Route response is not a FeatureCollection");
  }
  const expectedKinds = new Set(["scenic", "baseline"]);
  const seenKinds = new Set();
  for (const [index, feature] of geojson.features.entries()) {
    const properties = feature?.properties;
    const routeKind = properties?.route_kind;
    if (
      !feature ||
      typeof feature !== "object" ||
      !properties ||
      typeof properties !== "object" ||
      !expectedKinds.has(routeKind)
    ) {
      throw new Error(`Route feature ${index} has an unexpected route kind`);
    }
    if (seenKinds.has(routeKind)) {
      throw new Error(`Route response contains duplicate ${routeKind} features`);
    }
    seenKinds.add(routeKind);
    const geometry = feature.geometry;
    if (
      !geometry ||
      geometry.type !== "LineString" ||
      !Array.isArray(geometry.coordinates) ||
      geometry.coordinates.length < 2
    ) {
      throw new Error(`${routeKind} route geometry is missing or invalid`);
    }
    const coordinates = geometry.coordinates.map((coordinate, coordinateIndex) =>
      validateRouteCoordinate(
        coordinate,
        `${routeKind} geometry coordinate ${coordinateIndex}`
      )
    );
    // Road geometry starts and ends at the feature's snapped road positions.
  }
  for (const routeKind of expectedKinds) {
    if (!seenKinds.has(routeKind)) {
      throw new Error(`Route response is missing ${routeKind} geometry`);
    }
  }
  return geojson;
}

function renderRoute(geojson, request = null) {
  validateRouteGeojson(geojson);
  const connectors = buildRouteEndpointConnectors(geojson, request);
  if (
    !map ||
    (typeof mapReady !== "undefined" && !mapReady) ||
    typeof map.isStyleLoaded === "function" && !map.isStyleLoaded()
  ) {
    return;
  }
  const source = map.getSource(ROUTE_SOURCE);
  if (source && typeof source.setData === "function") {
    source.setData(geojson);
  } else {
    if (source) removeSource(ROUTE_SOURCE);
    map.addSource(ROUTE_SOURCE, { type: "geojson", data: geojson });
    for (const [id, routeKind, paint] of ROUTE_LINE_LAYERS) {
      if (!map.getLayer(id)) map.addLayer(routeLineLayer(id, routeKind, paint));
    }
  }
  const connectorSource = map.getSource(ROUTE_ENDPOINT_SOURCE);
  if (connectors.features.length) {
    if (connectorSource && typeof connectorSource.setData === "function") {
      connectorSource.setData(connectors);
    } else {
      if (connectorSource) removeSource(ROUTE_ENDPOINT_SOURCE);
      map.addSource(ROUTE_ENDPOINT_SOURCE, { type: "geojson", data: connectors });
    }
    if (!map.getLayer(ROUTE_ENDPOINT_CONNECTORS)) {
      map.addLayer(routeEndpointConnectorLayer());
    }
  } else {
    removeLayer(ROUTE_ENDPOINT_CONNECTORS);
    removeSource(ROUTE_ENDPOINT_SOURCE);
  }
  const markers = routeMarkers(geojson);
  const markerSource = map.getSource(ROUTE_MARKER_SOURCE);
  if (markerSource && typeof markerSource.setData === "function") {
    markerSource.setData(markers);
  } else {
    if (markerSource) removeSource(ROUTE_MARKER_SOURCE);
    map.addSource(ROUTE_MARKER_SOURCE, { type: "geojson", data: markers });
  }
  if (map.getLayer(ROUTE_MARKERS)) {
    // Keep markers above connectors that may have been added after them.
    map.moveLayer(ROUTE_MARKERS);
  } else {
    map.addLayer(routeMarkerLayer());
  }
  fitToGeojson(
    { type: "FeatureCollection", features: [...geojson.features, ...connectors.features] },
    { maxZoom: 12 }
  );
  return true;
}

function drainPendingRouteRender() {
  if (!pendingRouteRender) return;
  if (pendingRouteRender.requestId !== routeRequestSequence) {
    pendingRouteRender = null;
    return;
  }
  if (!mapReady || !map.isStyleLoaded()) return;
  const pending = pendingRouteRender;
  pendingRouteRender = null;
  try {
    if (!renderRoute(pending.geojson, pending.request)) return;
    if (pending.payload) renderRouteComparison(pending.payload);
    displayedRouteRequest = pending.request;
    latestRoutePayload = pending.payload || null;
    setRouteOutput(pending.title || "Route computed", pending.payload
      ? routeOutputMarkup(pending.payload)
      : "Validated scenic and baseline routes are shown on the map.");
    setPublicRouteStatus(pending.title || "Route ready. Scenic and baseline routes are shown on the map.");
    setShareState(Boolean(pending.request));
    setApiStatus("API: online", "ok");
  } catch (error) {
    displayedRouteRequest = null;
    setShareState(false);
    setPublicRouteStatus(`Route failed: ${error.message || error}`);
    setRouteOutput("Route failed", escapeHtml(error.message || error));
  }
}

function installRouteRenderLifecycle() {
  map.on("load", () => {
    mapReady = true;
    drainPendingRouteRender();
    syncZoomElasticity();
    updateRouteControls();
  });
  // load fires once; tile activity can defer later route responses as well.
  map.on("idle", drainPendingRouteRender);
}

function clearRoute() {
  routeRequestSequence += 1;
  activeRouteRequest?.controller.abort();
  pendingRouteRender = null;
  activeRouteRequest = null;
  latestRoutePayload = null;
  displayedRouteRequest = null;
  setShareState(false);
  el.routeResultsDialog?.close();
  if (el.dockSummary) el.dockSummary.hidden = true;
  setPublicRouteStatus("Enter start/end coordinates or choose address suggestions, then plan a route.");
  removeLayer(ROUTE_MARKERS);
  removeLayer(ROUTE_ENDPOINT_CONNECTORS);
  for (const [id] of [...ROUTE_LINE_LAYERS].reverse()) removeLayer(id);
  removeSource(ROUTE_MARKER_SOURCE);
  removeSource(ROUTE_ENDPOINT_SOURCE);
  removeSource(ROUTE_SOURCE);
  if (el.submitRoute) {
    el.submitRoute.disabled = !mapReady || !CONFIG.workingRun || !routePlanningAvailable();
    el.submitRoute.textContent = "Plan route";
  }
  setRouteOutput("Waiting for submit", "Enter start/end coordinates as <code>lat, lon</code>, then submit.");
}

function signedNumber(value, digits, suffix = "") {
  if (value === null || value === undefined || value === "") return "--";
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return "--";
  const sign = numeric > 0 ? "+" : "";
  return `${sign}${numeric.toFixed(digits)}${suffix}`;
}

function displayRatio(value, digits = 2) {
  if (value === null || value === undefined || value === "") return "--";
  const numeric = Number(value);
  return Number.isFinite(numeric) ? `${numeric.toFixed(digits)}×` : "--";
}

function displayText(value) {
  return value === null || value === undefined || value === "" ? "--" : String(value);
}

function formatWithUnit(value, digits, unit) {
  const formatted = formatNumber(value, digits);
  return formatted === "--" ? "--" : `${formatted} ${unit}`;
}

function displayBoolean(value) {
  return typeof value === "boolean" ? (value ? "Yes" : "No") : "--";
}

function getSearchDiagnostics(diagnostics) {
  const searchDiagnostics = diagnostics?.search_diagnostics;
  return searchDiagnostics &&
    typeof searchDiagnostics === "object" &&
    !Array.isArray(searchDiagnostics)
    ? searchDiagnostics
    : {};
}
function routeFailurePresentation(code) {
  if (code === "no_route_found") {
    return { status: "API: no route found", title: "No route found" };
  }
  if (code === "route_endpoint_outside_coverage") {
    return {
      status: "API: outside route coverage",
      title: "Outside route coverage",
    };
  }
  return { status: "API: route failed", title: "Route failed" };
}

const REASON_PROSE = Object.freeze({
  approximation_did_not_find_scenic_improvement:
    "Search found no more-scenic route",
  same_route: "Scenic and fastest routes use the same edge sequence",
  no_route: "No route satisfies the requested controls",
  no_feasible_route: "No route satisfies the requested controls",
  avoid_highways_no_route: "No route satisfies the avoid-highways constraint",
});

function humanizeReason(reason, optimalityGap, deadlineReached = false) {
  if (reason === null || reason === undefined || reason === "") return "--";
  const code = String(reason).trim();
  const deadlineWasReached = deadlineReached === true;
  const phrase =
    deadlineWasReached &&
    code === "approximation_did_not_find_scenic_improvement"
      ? "Search did not find a better weighted route within the search budget"
      : REASON_PROSE[code] ||
        code
          .replace(/[_-]+/g, " ")
          .replace(/\b\w/g, (letter) => letter.toUpperCase());
  if (
    optimalityGap === null ||
    optimalityGap === undefined ||
    optimalityGap === ""
  ) {
    return phrase;
  }
  const gap = Number(optimalityGap);
  if (
    code === "approximation_did_not_find_scenic_improvement" &&
    Number.isFinite(gap)
  ) {
    return `${phrase}; optimality gap remains ${gap.toFixed(4)}.`;
  }
  return phrase;
}

function humanizeRouteState(value) {
  if (typeof value === "boolean") {
    return value ? "Yes (same route)" : "No (different route)";
  }
  return humanizeReason(value);
}

function routeDiagnosticsMarkup(payload) {
  const diagnostics = payload?.diagnostics;
  if (
    !diagnostics ||
    typeof diagnostics !== "object" ||
    Array.isArray(diagnostics) ||
    Object.keys(diagnostics).length === 0
  ) {
    return "";
  }
  const scenic = payload?.routes?.scenic || {};
  const scoreMapping = payload?.score_mapping || {};
  const parts = [];
  const append = (label, value) => {
    if (value !== null && value !== undefined && value !== "" && value !== "--") {
      parts.push(`${label} ${value}`);
    }
  };
  const elapsedRaw = diagnostics.planning_elapsed_ms;
  const elapsedMs = Number(elapsedRaw);
  if (
    elapsedRaw !== null &&
    elapsedRaw !== undefined &&
    elapsedRaw !== "" &&
    Number.isFinite(elapsedMs)
  ) {
    append("Planning", `${formatNumber(elapsedMs, 0)} ms`);
  }
  append("Requested cap", displayRatio(diagnostics.requested_max_detour_factor));
  append("Applied cap", displayRatio(diagnostics.applied_max_detour_factor));
  append("Actual ratio", displayRatio(diagnostics.scenic_fastest_duration_ratio));
  const optimization = [
    displayText(diagnostics.optimization_mode),
    displayText(diagnostics.optimization_status),
  ]
    .filter((value) => value !== "--")
    .join(" / ");
  append("Optimization", optimization);
  append("Gap", displayText(formatNumber(diagnostics.optimality_gap, 4)));
  append(
    "Certified UB",
    displayText(formatNumber(diagnostics.certified_upper_bound, 4))
  );
  const mappingCoverageRaw = diagnostics.score_mapping_coverage;
  const mappingCoverage = Number(mappingCoverageRaw);
  if (
    mappingCoverageRaw !== null &&
    mappingCoverageRaw !== undefined &&
    mappingCoverageRaw !== "" &&
    Number.isFinite(mappingCoverage)
  ) {
    append("Tile/report score coverage", `${formatNumber(mappingCoverage * 100, 0)}%`);
  }
  append("Highways", displayText(scenic.highway_count));
  if (Array.isArray(scenic.score_run)) {
    append("Score run", `${scenic.score_run.length} edges`);
  }
  if (diagnostics.highway_avoidance_fallback === true) {
    append("Scenic highway avoidance", "best effort; major road required");
  } else if (diagnostics.highway_avoidance_mode === "strict") {
    append("Scenic highway avoidance", "strict");
  } else if (typeof diagnostics.avoid_highways_applied === "boolean") {
    append("Scenic highway avoidance", diagnostics.avoid_highways_applied ? "on" : "off");
  }
  if (typeof diagnostics.baseline_avoid_highways_applied === "boolean") {
    append(
      "Baseline avoids highways",
      diagnostics.baseline_avoid_highways_applied ? "on" : "off",
    );
  }
  if (scoreMapping.normalization) {
    append("Normalization", String(scoreMapping.normalization));
  }
  return parts.length
    ? `<small class="route-diagnostics">${escapeHtml(parts.join(" · "))}</small>`
    : "";
}

function routeOutputMarkup(payload) {
  const scenicFeature = payload.geojson?.features?.find(
    (feature) => feature?.properties?.route_kind === "scenic"
  );
  const snappedStart = scenicFeature?.properties?.snapped_start;
  const snappedEnd = scenicFeature?.properties?.snapped_end;
  const snapped =
    Array.isArray(snappedStart) &&
    snappedStart.length === 2 &&
    Array.isArray(snappedEnd) &&
    snappedEnd.length === 2
      ? ` Road-snapped endpoints: ${formatNumber(snappedStart[0], 5)}, ${formatNumber(snappedStart[1], 5)} → ${formatNumber(snappedEnd[0], 5)}, ${formatNumber(snappedEnd[1], 5)}.`
      : "";
  const connectors = buildRouteEndpointConnectors(payload.geojson, payload.request);
  const connectorCopy = connectors.features.length
    ? " Dashed lines connect selected points to the road network."
    : "";
  const status = `Scenic and baseline routes are shown on the map.${connectorCopy}${snapped}`;
  return verboseRouteResults ? `${status}${routeDiagnosticsMarkup(payload)}` : status;
}

function setRouteResultsVerbose(verbose) {
  verboseRouteResults = Boolean(verbose);
  if (el.verboseRouteResults) {
    el.verboseRouteResults.checked = verboseRouteResults;
  }
  el.routeResultsDialog?.classList?.toggle?.("verbose", verboseRouteResults);
  if (el.routeDiagnostics) {
    el.routeDiagnostics.hidden = !verboseRouteResults;
    el.routeDiagnostics.setAttribute("aria-hidden", String(!verboseRouteResults));
  }
  if (latestRoutePayload) {
    setRouteOutput("Route computed", routeOutputMarkup(latestRoutePayload));
  }
}

function renderRouteComparison(payload) {
  const scenic = payload.routes?.scenic;
  const baseline = payload.routes?.baseline;
  const diagnostics = payload.diagnostics;
  const deltas = payload.deltas;
  if (!scenic || !diagnostics) {
    throw new Error("API returned an incomplete route comparison");
  }
  const searchDiagnostics = getSearchDiagnostics(diagnostics);
  setText(el.scenicDistance, `${formatNumber(scenic.total_distance_km, 1)} km`);
  setText(el.scenicDuration, `${formatNumber(scenic.estimated_duration_minutes, 0)} min`);
  setText(el.scenicScore, `${formatNumber(scenic.raw_scenic_score, 2)} / 10`);
  setText(el.scenicRawScore, formatNumber(scenic.raw_scenic_score, 2));
  setText(el.scenicNormalizedScore, formatNumber(scenic.normalized_scenic_score, 4));
  setText(
    el.baselineDistance,
    baseline ? `${formatNumber(baseline.total_distance_km, 1)} km` : "--"
  );
  setText(
    el.baselineDuration,
    baseline ? `${formatNumber(baseline.estimated_duration_minutes, 0)} min` : "--"
  );
  setText(
    el.baselineScore,
    baseline ? `${formatNumber(baseline.raw_scenic_score, 2)} / 10` : "--"
  );
  setText(
    el.baselineRawScore,
    baseline ? formatNumber(baseline.raw_scenic_score, 2) : "--"
  );
  setText(
    el.baselineNormalizedScore,
    baseline ? formatNumber(baseline.normalized_scenic_score, 4) : "--"
  );
  setText(el.dockScenicDistance, `${formatNumber(scenic.total_distance_km, 1)} km`);
  setText(
    el.dockScenicMeta,
    `${formatNumber(scenic.estimated_duration_minutes, 0)} min · ${formatNumber(scenic.raw_scenic_score, 2)} scenic`
  );
  setText(
    el.dockBaselineDistance,
    baseline ? `${formatNumber(baseline.total_distance_km, 1)} km` : "--"
  );
  setText(
    el.dockBaselineMeta,
    baseline
      ? `${formatNumber(baseline.estimated_duration_minutes, 0)} min · ${formatNumber(baseline.raw_scenic_score, 2)} scenic`
      : "--"
  );
  if (el.dockSummary) el.dockSummary.hidden = false;
  setText(
    el.scenicDistanceDelta,
    deltas ? signedNumber(deltas.distance_km, 1, " km") : "--"
  );
  setText(
    el.scenicDurationDelta,
    deltas ? signedNumber(deltas.duration_min, 0, " min") : "--"
  );
  setText(
    el.scenicScoreDelta,
    deltas ? signedNumber(deltas.scenic_score_absolute, 2) : "--"
  );
  setText(
    el.scenicScoreUpliftAbsolute,
    signedNumber(diagnostics.scenic_score_delta_absolute, 2)
  );
  setText(
    el.scenicScoreUpliftRelative,
    diagnostics.scenic_score_delta_relative !== null &&
      diagnostics.scenic_score_delta_relative !== undefined &&
      Number.isFinite(Number(diagnostics.scenic_score_delta_relative))
      ? signedNumber(
          Number(diagnostics.scenic_score_delta_relative) * 100,
          1,
          "%"
        )
      : "--"
  );
  setText(
    el.requestedDetourCap,
    displayRatio(diagnostics.requested_max_detour_factor)
  );
  setText(
    el.appliedDetourCap,
    displayRatio(diagnostics.applied_max_detour_factor)
  );
  setText(
    el.actualDurationRatio,
    displayRatio(diagnostics.scenic_fastest_duration_ratio)
  );
  setText(el.optimizationMode, diagnostics.optimization_mode);
  setText(el.optimizationStatus, diagnostics.optimization_status);
  setText(el.searchMode, displayText(searchDiagnostics.mode));
  setText(
    el.searchTimeLimit,
    formatWithUnit(searchDiagnostics.time_limit_seconds, 2, "s")
  );
  setText(
    el.searchLabelsGenerated,
    formatNumber(searchDiagnostics.labels_generated, 0)
  );
  setText(
    el.searchLabelsExpanded,
    formatNumber(searchDiagnostics.labels_expanded, 0)
  );
  setText(
    el.searchLabelsPruned,
    formatNumber(searchDiagnostics.labels_pruned, 0)
  );
  setText(
    el.searchMaxFrontierSize,
    formatNumber(searchDiagnostics.max_frontier_size, 0)
  );
  setText(
    el.searchRemainingFrontierSize,
    formatNumber(searchDiagnostics.remaining_frontier_size, 0)
  );
  setText(
    el.searchElapsed,
    formatWithUnit(searchDiagnostics.elapsed_ms, 0, "ms")
  );
  setText(
    el.searchDeadlineReached,
    displayBoolean(searchDiagnostics.deadline_reached)
  );
  setText(el.optimalityGap, formatNumber(diagnostics.optimality_gap, 4));
  setText(
    el.certifiedUpperBound,
    formatNumber(diagnostics.certified_upper_bound, 4)
  );
  setText(el.sameRoute, humanizeRouteState(diagnostics.same_route));
  setText(
    el.noBetterRouteReason,
    humanizeReason(
      diagnostics.no_better_route_reason,
      diagnostics.optimality_gap,
      searchDiagnostics.deadline_reached === true
    )
  );
  if (!el.routeResultsDialog.open) {
    el.routeResultsDialog.showModal();
    el.closeRouteDialogBtn.focus();
  }
}


async function fetchValidatedRoute() {
  if (!CONFIG.workingRun) {
    throw new Error(`No validated route run is configured for ${CONFIG.displayRange}`);
  }
  const url = new URL(api("/v1/validated-route"));
  url.searchParams.set("region", CONFIG.sourceRegion);
  url.searchParams.set("run_name", CONFIG.workingRun);
  if (routePlanningIntentionallyDisabled()) {
    throw new Error(`Route planning is disabled for ${CONFIG.displayRange}`);
  }
  if (selectedRegionMetadata?.graph_exists === false) {
    throw new Error(`Route graph is unavailable for ${CONFIG.displayRange}`);
  }
  const { response, body: result } = await fetchWithDeadline(url);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  validateRouteGeojson(result.geojson);
  const kinds = new Set(
    result.geojson?.features?.map((feature) => feature.properties?.route_kind)
  );
  if (
    !kinds.has("scenic") ||
    !kinds.has("baseline") ||
    !result.routes?.scenic ||
    !result.routes?.baseline ||
    !result.score_mapping
  ) {
    throw new Error("API returned invalid validated route artifacts");
  }
  return result;
}

function newSearchSessionToken() {
  return crypto.randomUUID
    ? crypto.randomUUID()
    : `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function installAddressSearch(which) {
  const input = which === "start" ? el.startInput : el.endInput;
  const suggestions = which === "start" ? el.startSuggestions : el.endSuggestions;
  const clearButton = which === "start" ? el.clearStartBtn : el.clearEndBtn;
  let sessionToken = newSearchSessionToken();
  let currentSuggestions = [];
  let activeSuggestion = -1;
  let timer = null;
  let blurTimer = null;
  let addressRequestSequence = 0;
  let activeAddressRequest = null;

  const beginAddressRequest = (fingerprint) => {
    activeAddressRequest?.controller.abort();
    const token = {
      id: ++addressRequestSequence,
      fingerprint,
      controller: new AbortController(),
    };
    activeAddressRequest = token;
    return token;
  };
  const isCurrentAddressRequest = (token, fingerprint) =>
    activeAddressRequest === token &&
    token.id === addressRequestSequence &&
    token.fingerprint === fingerprint;

  const closeSuggestions = ({ invalidate = true } = {}) => {
    clearTimeout(blurTimer);
    if (invalidate) {
      beginAddressRequest(JSON.stringify({ kind: "close" }));
    }
    currentSuggestions = [];
    activeSuggestion = -1;
    input.removeAttribute("aria-activedescendant");
    input.setAttribute("aria-expanded", "false");
    suggestions.replaceChildren();
    suggestions.classList.remove("open");
  };
  const renderStatus = (text, kind) => {
    currentSuggestions = [];
    activeSuggestion = -1;
    input.removeAttribute("aria-activedescendant");
    input.setAttribute("aria-expanded", "true");
    const row = document.createElement("div");
    row.className = `address-suggestion-status ${kind}`;
    row.setAttribute("role", "option");
    row.setAttribute("aria-disabled", "true");
    row.textContent = text;
    suggestions.replaceChildren(row);
    suggestions.classList.add("open");
  };
  const selectSuggestion = async (suggestion) => {
    const fingerprint = JSON.stringify({
      kind: "retrieve",
      mapbox_id: suggestion.mapbox_id,
      session_token: sessionToken,
      region: CONFIG.sourceRegion,
    });
    const token = beginAddressRequest(fingerprint);
    const url = new URL(api("/v1/search/retrieve"));
    url.searchParams.set("mapbox_id", suggestion.mapbox_id);
    url.searchParams.set("session_token", sessionToken);
    renderStatus("Searching…", "loading");
    try {
      const { response, body } = await fetchWithDeadline(url, { signal: token.controller.signal });
      if (!isCurrentAddressRequest(token, fingerprint)) return;
      if (!response.ok) throw new Error(String(response.status));
      const result = body.result;
      if (!isCurrentAddressRequest(token, fingerprint)) return;
      if (!Number.isFinite(result?.lat) || !Number.isFinite(result?.lon)) {
        throw new Error("invalid address result");
      }
      selectedRoutePoints[which] = { lat: result.lat, lon: result.lon };
      input.value = result.full_address || result.name || suggestion.full_address;
      sessionToken = newSearchSessionToken();
      closeSuggestions({ invalidate: false });
    } catch (error) {
      if (
        error?.name !== "AbortError" &&
        isCurrentAddressRequest(token, fingerprint)
      ) {
        renderStatus("Address search unavailable", "error");
      }
    }
  };
  const renderSuggestions = (rows) => {
    if (!rows.length) {
      renderStatus("No matching locations", "empty");
      return;
    }
    currentSuggestions = rows;
    activeSuggestion = -1;
    input.removeAttribute("aria-activedescendant");
    input.setAttribute("aria-expanded", "true");
    suggestions.replaceChildren();
    rows.forEach((row, index) => {
      const option = document.createElement("div");
      option.id = `${which}-suggestion-${index}`;
      option.className = "address-suggestion";
      option.setAttribute("role", "option");
      option.setAttribute("aria-selected", "false");
      const name = document.createElement("strong");
      name.textContent = row.name;
      const address = document.createElement("small");
      address.textContent = row.full_address || row.name;
      option.append(name, address);
      option.addEventListener("mousedown", (event) => {
        event.preventDefault();
        void selectSuggestion(row);
      });
      suggestions.appendChild(option);
    });
    suggestions.classList.add("open");
  };

  input.addEventListener("focus", () => clearTimeout(blurTimer));
  input.addEventListener("input", () => {
    clearTimeout(blurTimer);
    selectedRoutePoints[which] = null;
    clearTimeout(timer);
    const query = input.value.trim();
    const fingerprint = JSON.stringify({
      kind: "suggest",
      query,
      session_token: sessionToken,
      region: CONFIG.sourceRegion,
    });
    const token = beginAddressRequest(fingerprint);
    if (parsePoint(query) || query.length < 3) {
      closeSuggestions();
      return;
    }
    timer = setTimeout(async () => {
      if (!isCurrentAddressRequest(token, fingerprint)) return;
      const url = new URL(api("/v1/search/suggest"));
      url.searchParams.set("q", query);
      url.searchParams.set("session_token", sessionToken);
      url.searchParams.set("region", CONFIG.sourceRegion);
      renderStatus("Searching…", "loading");
      try {
        const { response, body: result } = await fetchWithDeadline(url, { signal: token.controller.signal });
        if (!isCurrentAddressRequest(token, fingerprint)) return;
        if (!response.ok) throw new Error(String(response.status));
        if (!isCurrentAddressRequest(token, fingerprint)) return;
        renderSuggestions(result.suggestions || []);
      } catch (error) {
        if (
          error?.name !== "AbortError" &&
          isCurrentAddressRequest(token, fingerprint)
        ) {
          renderStatus("Address search unavailable", "error");
        }
      }
    }, 200);
  });
  input.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      closeSuggestions();
      return;
    }
    if (!currentSuggestions.length) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const delta = event.key === "ArrowDown" ? 1 : -1;
      activeSuggestion =
        (activeSuggestion + delta + currentSuggestions.length) %
        currentSuggestions.length;
      suggestions.querySelectorAll(".address-suggestion").forEach((option, index) => {
        option.setAttribute("aria-selected", String(index === activeSuggestion));
      });
      input.setAttribute("aria-activedescendant", `${which}-suggestion-${activeSuggestion}`);
    } else if (event.key === "Enter" && activeSuggestion >= 0) {
      event.preventDefault();
      void selectSuggestion(currentSuggestions[activeSuggestion]);
    }
  });
  input.addEventListener("blur", (event) => {
    if (!suggestions.contains(event.relatedTarget)) {
      clearTimeout(blurTimer);
      blurTimer = setTimeout(closeSuggestions, 120);
    }
  });
  clearButton?.addEventListener("click", () => {
    clearTimeout(timer);
    beginAddressRequest(JSON.stringify({ kind: "clear" }));
    input.value = "";
    selectedRoutePoints[which] = null;
    sessionToken = newSearchSessionToken();
    closeSuggestions();
    input.focus();
  });
}


async function planRoute(event) {
  event.preventDefault();
  const requestId = ++routeRequestSequence;
  pendingRouteRender = null;
  latestRoutePayload = null;
  activeRouteRequest?.controller.abort();
  activeRouteRequest = null;
  displayedRouteRequest = null;
  setShareState(false, "Share pending…");
  if (!CONFIG.workingRun || !routePlanningAvailable()) {
    setShareState(false);
    setPublicRouteStatus("Route planning unavailable: authoritative region capabilities are not available or routing is disabled.");
    return;
  }
  const start = parsePoint(el.startInput.value) || selectedRoutePoints.start;
  const end = parsePoint(el.endInput.value) || selectedRoutePoints.end;
  if (!start || !end) {
    setRouteOutput("Invalid input", "Enter coordinates or choose an address suggestion.");
    setShareState(false);
    setPublicRouteStatus("Enter valid coordinates as lat, lon or choose an address suggestion.",
      [!start && "start", !end && "end"].filter(Boolean));
    (!start ? el.startInput : el.endInput).focus();
    return;
  }

  const requestBody = Object.freeze({
    region: CONFIG.sourceRegion,
    run_name: CONFIG.workingRun,
    start: Object.freeze({ lat: start.lat, lon: start.lon }),
    end: Object.freeze({ lat: end.lat, lon: end.lon }),
    max_detour_factor: Number(el.detourFactor.value),
    avoid_highways: Boolean(el.avoidHighways?.checked),
    include_baseline: true,
  });
  const fingerprint = JSON.stringify(requestBody);
  const controller = new AbortController();
  const requestToken = Object.freeze({
    requestId,
    fingerprint,
    controller,
    endpoints: Object.freeze({
      start: requestBody.start,
      end: requestBody.end,
    }),
  });
  activeRouteRequest = requestToken;

  if (el.submitRoute) {
    el.submitRoute.disabled = true;
    el.submitRoute.textContent = "Planning...";
  }
  setRouteOutput(
    "Computing route",
    "Calling <code>/v1/route/compare</code> with the same run used by the heatmap."
  );
  setPublicRouteStatus("Planning route…");

  const isCurrent = () =>
    activeRouteRequest === requestToken &&
    requestToken.requestId === routeRequestSequence &&
    requestToken.fingerprint === fingerprint;
  try {
    const { response, body: payload } = await fetchWithDeadline(api("/v1/route/compare"), {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Route-Request-ID": String(requestId),
        "X-Route-Request-Fingerprint": fingerprint,
      },
      body: JSON.stringify(requestBody),
      signal: controller.signal,
    });
    if (!isCurrent()) return;
    if (!response.ok) {
      const detail = payload?.detail;
      const failureCode =
        detail && typeof detail === "object" ? detail.error : null;
      const message =
        detail && typeof detail === "object" ? detail.message : detail;
      const reason = detail && typeof detail === "object" ? detail.reason : null;
      const hint = detail && typeof detail === "object" ? detail.hint : null;
      // `detail.reason` is the server's machine-readable cause string.  When
      // the server omits it (or reports a cause that only restates `message`)
      // the generic message carries the text instead.
      const shownReason = reason && reason !== message ? reason : null;
      const error = new Error(
        [message || `${response.status} ${response.statusText}`, shownReason, hint]
          .filter(Boolean)
          .join(" — ")
      );
      error.routeFailureCode = failureCode;
      error.routeEndpoint = detail?.endpoint;
      error.publicMessage = [message || `${response.status} ${response.statusText}`, hint]
        .filter(Boolean).join(" — ");
      throw error;
    }
    const routeGeojson = validateRouteGeojson(payload.geojson);
    if (!payload.routes?.scenic || !payload.diagnostics) {
      throw new Error("API returned an incomplete route comparison");
    }
    buildRouteEndpointConnectors(routeGeojson, requestBody);
    pendingRouteRender = { requestId, geojson: routeGeojson, request: requestBody, payload };
    setPublicRouteStatus("Route computed. Waiting for the map to finish loading…");
    drainPendingRouteRender();
  } catch (error) {
    if (error?.name === "AbortError" || !isCurrent()) return;
    const presentation = routeFailurePresentation(error?.routeFailureCode);
    setApiStatus(presentation.status, "warn");
    setRouteOutput(presentation.title, escapeHtml(error.message || error));
    setShareState(false);
    setPublicRouteStatus(`${presentation.title}: ${error.publicMessage || error.message || error}`,
      error.routeEndpoint ? [error.routeEndpoint] : []);
  } finally {
    if (isCurrent()) {
      activeRouteRequest = null;
      if (el.submitRoute) {
        el.submitRoute.disabled = !mapReady || !CONFIG.workingRun || !routePlanningAvailable();
        el.submitRoute.textContent = "Plan route";
      }
    }
  }
}

function buildShareUrl({ start, end, maxDetour, avoidHighways }) {
  const url = new URL(window.location.pathname, window.location.origin);
  url.searchParams.set("start", `${start.lat},${start.lon}`);
  url.searchParams.set("end", `${end.lat},${end.lon}`);
  url.searchParams.set("max_detour", String(maxDetour));
  url.searchParams.set("avoid_highways", avoidHighways ? "true" : "false");
  url.searchParams.set("source", CONFIG.sourceRegion);
  if (CONFIG.workingRun) url.searchParams.set("run", CONFIG.workingRun);
  return url.toString();
}

function applyUrlParams() {
  const start = parsePoint(params.get("start") || "");
  const end = parsePoint(params.get("end") || "");
  if (start) el.startInput.value = `${start.lat},${start.lon}`;
  if (end) el.endInput.value = `${end.lat},${end.lon}`;
  const applyRange = (key, input) => {
    const raw = params.get(key);
    if (raw === null) return;
    const value = Number(raw);
    const min = Number(input.min);
    const max = Number(input.max);
    if (Number.isFinite(value) && value >= min && value <= max) {
      input.value = String(value);
    }
  };
  applyRange("max_detour", el.detourFactor);
  const avoidHighways = params.get("avoid_highways");
  if (avoidHighways !== null && el.avoidHighways) {
    el.avoidHighways.checked = ["1", "true", "yes", "on"].includes(
      avoidHighways.toLowerCase()
    );
  }
  sharedRequestPending = Boolean(start && end);
}

async function copyShareUrl() {
  const request = displayedRouteRequest;
  if (!request || pendingRouteRender || activeRouteRequest) {
    setPublicRouteStatus("Share unavailable until the current route is displayed.");
    return;
  }
  const [startLon, startLat] = routeRequestCoordinate(request, "start");
  const [endLon, endLat] = routeRequestCoordinate(request, "end");
  const shareUrl = buildShareUrl({
    start: { lat: startLat, lon: startLon },
    end: { lat: endLat, lon: endLon },
    maxDetour: request.max_detour_factor,
    avoidHighways: request.avoid_highways,
  });
  const originalLabel = el.shareRouteBtn.textContent;
  let copied = false;
  try {
    const writeText = globalThis.navigator?.clipboard?.writeText;
    if (typeof writeText === "function") {
      await writeText.call(globalThis.navigator.clipboard, shareUrl);
      copied = true;
    }
  } catch {
    copied = false;
  }
  if (displayedRouteRequest !== request || el.shareRouteBtn.disabled) return;
  if (!copied) {
    const textarea = document.createElement("textarea");
    try {
      textarea.value = shareUrl;
      textarea.setAttribute("readonly", "");
      textarea.style.position = "fixed";
      textarea.style.opacity = "0";
      document.body.appendChild(textarea);
      textarea.select();
      copied = document.execCommand("copy") === true;
    } catch {
      copied = false;
    } finally {
      textarea.remove();
    }
  }
  el.shareRouteBtn.textContent = copied ? "Copied" : "Copy failed";
  window.setTimeout(() => {
    if (displayedRouteRequest === request && !el.shareRouteBtn.disabled) {
      el.shareRouteBtn.textContent = originalLabel;
    }
  }, 1600);
}

function initBindings() {
  applyUrlParams();
  setRouteResultsVerbose(false);
  el.submitRoute.disabled = true;
  setShareState(false);
  const syncRangeOutputs = () => {
    setText(el.detourOut, `${Number(el.detourFactor.value).toFixed(2)}×`);
  };
  el.detourFactor?.addEventListener("input", syncRangeOutputs);
  syncRangeOutputs();
  el.routeForm?.addEventListener("submit", planRoute);
  el.verboseRouteResults?.addEventListener("change", () => {
    setRouteResultsVerbose(el.verboseRouteResults.checked);
  });
  el.regionSelect?.addEventListener("change", () => {
    const region = el.regionSelect.value;
    const run =
      el.regionSelect.selectedOptions[0]?.dataset.run ||
      el.runSelect?.value ||
      "";
    window.location.assign(selectionUrl(region, run));
  });
  el.runSelect?.addEventListener("change", () => {
    window.location.assign(selectionUrl(el.regionSelect.value, el.runSelect.value));
  });
  el.clearRoute?.addEventListener("click", clearRoute);
  el.closeRouteDialogBtn?.addEventListener("click", () => el.routeResultsDialog.close());
  el.shareRouteBtn?.addEventListener("click", copyShareUrl);
  el.routeResultsDialog?.addEventListener("click", (event) => {
    if (event.target === el.routeResultsDialog) el.routeResultsDialog.close();
  });
  el.routeResultsDialog?.addEventListener("close", () => el.submitRoute.focus());
  el.openRouteDetails?.addEventListener("click", () => {
    if (!el.routeResultsDialog.open) el.routeResultsDialog.showModal();
  });
  if (typeof ResizeObserver === "function" && el.controlPanel) {
    new ResizeObserver(() => {
      const { height } = el.controlPanel.getBoundingClientRect();
      document.documentElement.style.setProperty("--dock-h", `${Math.ceil(height)}px`);
    }).observe(el.controlPanel);
  }
}

function initAddressSearch() {
  installAddressSearch("start");
  installAddressSearch("end");
}

function installHeatmapInspector(heatmap) {
  if (!heatmap.scoreGrid) {
    el.inspector?.setAttribute("aria-disabled", "true");
    setText(el.inspectorScore, "--");
    setText(el.inspectorCoords, heatmap.inspectorError || "Score inspector unavailable.");
    return;
  }
  el.inspector?.setAttribute("aria-disabled", "false");
  const mapCanvas = map.getCanvas();
  const inspect = (lngLat) => {
    const tile = lngLatToTile(lngLat.lng, lngLat.lat, heatmap.tileZoom);
    const gridX = tile.x - heatmap.scoreGrid.minX;
    const gridY = tile.y - heatmap.scoreGrid.minY;
    const inGrid =
      gridX >= 0 &&
      gridY >= 0 &&
      gridX < heatmap.scoreGrid.width &&
      gridY < heatmap.scoreGrid.height;
    const score = inGrid
      ? heatmap.scoreGrid.values.getFloat32(
          (gridY * heatmap.scoreGrid.width + gridX) * 4,
          true
        )
      : Number.NaN;
    if (Number.isFinite(score)) {
      setText(el.inspectorScore, score.toFixed(2));
      setText(
        el.inspectorCoords,
        `${lngLat.lat.toFixed(4)}, ${lngLat.lng.toFixed(4)} · z${heatmap.tileZoom}/${tile.x}/${tile.y}`
      );
    } else {
      setText(el.inspectorScore, "--");
      setText(el.inspectorCoords, "No learned score for this tile");
    }
  };
  // MapLibre's keyboard controls pan/zoom the focused canvas. Read the center
  // after those movements, using the same score lookup as pointer inspection.
  mapCanvas.setAttribute("aria-label", "Scenic map. Use arrow keys to pan and plus or minus to zoom. The scenic score readout describes the center tile.");
  mapCanvas.setAttribute("aria-describedby", "inspector");
  mapCanvas.addEventListener("focus", () => {
    el.inspector.setAttribute("aria-live", "polite");
    inspect(map.getCenter());
  });
  mapCanvas.addEventListener("blur", () => el.inspector.setAttribute("aria-live", "off"));
  map.on("moveend", () => {
    if (document.activeElement === mapCanvas) inspect(map.getCenter());
  });
  mapCanvas.addEventListener("pointermove", (event) => {
    inspect(map.unproject([event.offsetX, event.offsetY]));
  });
  mapCanvas.addEventListener("pointerleave", () => {
    if (document.activeElement === mapCanvas) return;
    setText(el.inspectorScore, "--");
    setText(el.inspectorCoords, "Move over a heatmap cell or focus the map to inspect its center");
  });
  setText(el.inspectorScore, `${heatmap.totalTiles.toLocaleString()} tiles`);
  setText(el.inspectorCoords, `Learned scores · z${heatmap.tileZoom}`);
}

async function main() {
  initBindings();
  initAddressSearch();
  updateRouteControls();
  setPublicRouteStatus("Loading supported region capabilities…");
  const replaySharedRequest = sharedRequestPending;
  const startupRequestId = routeRequestSequence;
  document.documentElement?.style.setProperty("--scenic-ramp", SCENIC_RAMP_CSS);
  const scheme = preferredBasemapScheme();
  map = new maplibregl.Map({
    container: "map",
    center: [0, 0],
    zoom: DEFAULTS.zoom,
    attributionControl: true,
    dragRotate: false,
    pitchWithRotate: false,
  });
  map.setStyle(BASEMAP_STYLE_URL, {
    transformStyle: (_previous, next) => muteBasemapStyle(next, scheme),
  });
  map.addControl(
    new maplibregl.NavigationControl({ visualizePitch: false, showCompass: false }),
    "bottom-right"
  );
  map.on("zoomstart", handleZoomStart);
  map.on("zoomend", handleZoomEnd);
  const alignCamera = () => {
    if (!selectedRegionMetadata || !activeRegionBounds) return;
    syncZoomElasticity();
    if (routeRequestSequence === startupRequestId) {
      map.jumpTo(regionCamera(selectedRegionMetadata), PROGRAMMATIC_CAMERA_EVENT);
    }
  };
  // Align the authoritative camera before the lifecycle can publish a route.
  map.on("load", () => {
    if (selectedRegionMetadata) alignCamera();
  });
  installRouteRenderLifecycle();
  installBasemapSchemeListener();
  map.on("resize", syncZoomElasticity);
  const mapLoaded = new Promise((resolve) => map.on("load", resolve));

  // Start independent requests together; only region-specific publication waits
  // for canonical metadata. A requested stale run is discarded, not displayed.
  const initialSelection = `${CONFIG.sourceRegion}/${CONFIG.workingRun}`;
  const heatmapTask = loadHeatmap().then(
    (heatmap) => ({ heatmap }), (error) => ({ error })
  );
  const regionsTask = loadSupportedRegions().then(() => {
    updateRouteControls();
    if (mapReady) alignCamera();
    if (!routePlanningAvailable() || !CONFIG.workingRun) {
      setPublicRouteStatus(selectedRegionMetadata.description ||
        "Route planning is unavailable for this region.");
    } else {
      setPublicRouteStatus(replaySharedRequest ? "Loading shared route…" : "Ready to plan a route.");
    }
    return true;
  }, (error) => {
    selectedRegionMetadata = null;
    activeRegionBounds = null;
    cancelZoomBounce();
    syncZoomElasticity();
    updateRouteControls();
    const message = `Region metadata unavailable: ${error.message || error}. Route planning is disabled.`;
    setText(el.regionStatus, message);
    setPublicRouteStatus(message);
    setApiStatus("API: regions unavailable", "warn");
    return false;
  });
  const healthTask = checkApiHealth();
  const trainingTask = loadTrainingResults();

  const routeTask = regionsTask.then(async (regionsAvailable) => {
    if (!regionsAvailable || !routePlanningAvailable() || !CONFIG.workingRun) return;
    if (replaySharedRequest) {
      await mapLoaded;
      if (routeRequestSequence !== startupRequestId) return;
      sharedRequestPending = false;
      await planRoute({ preventDefault() {} });
      return;
    }
    try {
      const validatedRoute = await fetchValidatedRoute();
      if (routeRequestSequence !== startupRequestId) return;
      buildRouteEndpointConnectors(validatedRoute.geojson, validatedRoute.request);
      pendingRouteRender = {
        requestId: startupRequestId,
        geojson: validatedRoute.geojson,
        request: validatedRoute.request,
        title: `${CONFIG.displayRange} validated route`,
      };
      setShareState(false, "Share pending…");
      setPublicRouteStatus("Validated route ready. Waiting for the map to finish loading…");
      drainPendingRouteRender();
    } catch (error) {
      if (routeRequestSequence !== startupRequestId) return;
      setRouteOutput("Validated route unavailable", escapeHtml(error.message || error));
    }
  });
  const imageTask = regionsTask.then(async (regionsAvailable) => {
    if (!regionsAvailable) return;
    const result = initialSelection === `${CONFIG.sourceRegion}/${CONFIG.workingRun}`
      ? await heatmapTask
      : await loadHeatmap().then((heatmap) => ({ heatmap }), (error) => ({ error }));
    if (result.error) {
      setText(el.inspectorCoords, result.error.message || String(result.error));
      el.inspector?.setAttribute("aria-disabled", "true");
      return;
    }
    const { heatmap } = result;
    await mapLoaded;
    map.addSource(HEATMAP_SOURCE, {
      type: "image",
      url: heatmap.imageUrl,
      coordinates: [
        [heatmap.bounds.min_lon, heatmap.bounds.max_lat],
        [heatmap.bounds.max_lon, heatmap.bounds.max_lat],
        [heatmap.bounds.max_lon, heatmap.bounds.min_lat],
        [heatmap.bounds.min_lon, heatmap.bounds.min_lat],
      ],
    });
    const styleLayers = (map.getStyle() || {}).layers || [];
    const firstSymbol = styleLayers.find((layer) => layer.type === "symbol");
    const beforeId = firstSymbol
      ? firstSymbol.id
      : (map.getLayer(ROUTE_BASELINE) ? ROUTE_BASELINE : undefined);
    map.addLayer({
      id: HEATMAP_FILL,
      type: "raster",
      source: HEATMAP_SOURCE,
      paint: { "raster-opacity": 0.85, "raster-resampling": "linear" },
    }, beforeId);
    const inspectorReady = Boolean(heatmap.scoreGrid);
    installHeatmapInspector(heatmap);
    // Do not hold the image hostage to a slow or failed binary grid.
    await heatmap.gridReady;
    if (!inspectorReady) installHeatmapInspector(heatmap);
  });
  await Promise.all([routeTask, imageTask, healthTask, trainingTask]);
}

main().catch((error) => {
  setApiStatus("Viewer failed", "warn");
  setRouteOutput("Viewer failed", escapeHtml(error.message || error));
  setPublicRouteStatus(`Viewer failed: ${error.message || error}`);
});
