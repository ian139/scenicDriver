# Changelog

All notable user-visible and developer-facing contract changes to Scenic Drive.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- Web viewer redesign, map-first after AP Transit: full-width bottom dock with
  side-by-side From/To fields, detour and avoid-highways controls and a route
  summary; round floating menu and zoom buttons; Route Details sheet (side card
  on desktop, bottom sheet on phones); glowing scenic route line and markers.
- Basemap switched to OpenFreeMap "liberty" vector tiles (no API key); CARTO
  raster tiles now return an "API KEY REQUIRED" watermark. Scenic heatmap now
  renders beneath basemap labels.
- Web viewer dark mode follows the OS colour scheme, including the OpenFreeMap
  "dark" basemap, switched live without losing heatmap or routes. Heatmap
  opacity lowered from 0.78 to 0.6 so the basemap reads through.
- Repository hygiene pass: notes merged into `docs/`, audit tracker retired into
  `docs/roadmap.md`, ruff format + import sorting enforced in CI.
- Second hygiene pass:
  - `archive/` removed; the unused `compare_active_models.py` and
    `reproduce_active_baseline.py` scripts and the `train.mo.py` hub notebook
    removed.
  - Containers run as non-root with digest-pinned base images.
  - The S3 lifecycle rule follows the source-versioned raw layout.
  - Production-unused helpers (and their tests) removed.
  - Unused `EmbeddingFeatureIdentity` and `PredictionReportIdentity` removed
    from `source_contracts.py`; only `AcquisitionTileIdentity` remains.

## [2026-10-06]

### Security

- Contributor identity is authenticated. Profiles are created via
  `POST /v1/contrib/profile`, which returns a secret `contributor_token` exactly
  once (only its SHA-256 is stored). Every mutating contributor operation —
  profile update, task issuance, label submission — requires the
  `X-Contributor-Token` header and derives the contributor server-side;
  `contributor_id` is removed from mutation request schemas (sending it is a 422,
  a missing or unknown token is 401). `GET /v1/contrib/profile` is read-only
  (unknown contributor → 404). Profiles written before this change have no token
  and cannot mutate until an admin reset.
- `/v1/search/suggest` and `/v1/search/retrieve` enforce a per-client-IP token
  bucket (default 30/min, burst 30; `SCENIC_SEARCH_RATE_PER_MIN`,
  `SCENIC_SEARCH_BURST`) returning 429 with `Retry-After`. Route comparison has
  bounded admission (`SCENIC_ROUTE_MAX_PENDING`, default 8) returning 503
  `routing_capacity_exceeded` when saturated. CORS origins come from
  `SCENIC_ALLOWED_ORIGINS` (default `http://localhost:3000`,
  `http://127.0.0.1:3000`) instead of `*`. An explicit `run_name` must match the
  region's configured released run (422 `score_run_not_released`).
- All checkpoint loading in active evaluation, scoring, and training uses
  constrained `weights_only` deserialization.

### Added

- Continuous integration gates: lint, a package smoke (wheel build, native C
  source present, install-and-import outside the checkout), a runtime image smoke
  (lean beta API image, `--network none` assertions), a tracked-artifact policy
  check, Python 3.11 + 3.12 on ubuntu, a macOS native lane, and a Playwright
  browser lane for the viewer (`tests/browser/`). Pytest markers
  `native`/`integration`/`slow` are registered.
- `compose.beta.yml` is the canonical hosted topology: FastAPI + nginx static
  frontend, read-only artifact mounts, readiness-gated startup, loopback ports
  behind a documented outer HTTPS proxy. Frontend asset caching is
  content-stamped by `scripts/deploy/stamp_frontend_version.py`; the image build
  fails on a stale stamp.

### Changed

- Package namespace is `scenicdriver.*`: all packages moved from `src/<pkg>` to
  `src/scenicdriver/<pkg>`, the uvicorn target is
  `scenicdriver.app_api.main:app`, and setuptools discovery is explicit (native C
  source shipped as package-data). No `src.*` aliases remain.
- Dependency model: one dev group (plain `uv sync` installs everything), a lean
  core API/routing set (`uv sync --no-dev`), and `ml`/`ingest` extras for
  training, notebooks, raster, and S3 tooling.
- `config/app_regions.json` is the single source for app-region bounds, release
  identities, and coverage probes. Planning requires an explicit
  `--region-spec`; execution and discovery consume their frozen plans. The viewer
  takes bounds from `/v1/regions`; `check_beta_artifacts.py` has no embedded
  release fallbacks.
- Compact score sidecars are content-addressed
  (`sha256(json{report_sha256, graph_sha256, zoom, fallback, normalization})[:16]`),
  portable across hosts. Manifests record `tile_scores_sha256`; the
  host-dependent `report_signature`/`tile_scores_source` fields are gone. A
  missing sidecar on a read-only graph directory fails admission. Loads publish
  only when file identity is unchanged across the read (one in-deadline retry,
  then `RouteAssetChangedError`). Sidecars are validated once at admission.
- Remote training runs a pinned runtime
  (`ian139/scenicdriver-remote-training:torch2.10.0-cu128-20261006`, digest-pinned
  base aligned with the lock). The unversioned `--upgrade torch` fallback is
  removed, the detached script runs under a GNU-timeout deadline derived from
  `--timeout-seconds`, and run artifacts record image/torch/CUDA/source-digest
  identity. Vast.ai has no instance-expiry knob, so the deadline stops training
  but not rental billing.
- Route responses use one canonical representation: `routes[kind]` carries
  metrics, segment identity, and geometry; GeoJSON feature properties are reduced
  to `route_kind`/`snapped_start`/`snapped_end` (~47% smaller on long routes).
  Validated responses are cached by graph/report/request identity. GeoJSON
  consumers reading the removed properties must switch to `routes[kind]`.
- `/v1/healthz` separates liveness (`ok`) from routing readiness
  (`routing.{ready, assets_ready, supervisor_alive, execution_mode,
  ready_regions}`) and returns 503 when routing is unavailable. The supervisor
  starts independently of asset preload and fails closed rather than planning in
  the API process. Artifact hashing and response validation run off the event
  loop; heatmap PNGs are cached by report identity.
- The default New England North region runs on the compact graph manifest
  (SQLite remains the audit/build source; local development requires
  bootstrapping the ignored artifacts).
- Scenic route search adds request-scaled adaptive multipliers beside the original
  four scalarizations (mean oracle gap 0.080→0.041 on the generated corpus). The
  large-graph certificate is labeled `approximate-universal-ceiling`: a universal
  objective ceiling, not a per-request near-optimality certificate.
- `scenic_weight`/`applied_scenic_weight` are removed from the HTTP schema,
  service contract, CLI, saved-artifact validation, and viewer; it was never
  applied. The production benchmark's q sweep is an explicit planner parameter
  axis.
- The viewer publishes route results atomically (Share is disabled until the
  current result is on the map), replays shared URLs by planning the restored
  request, shows route progress and errors beside the form, renders the heatmap
  independently of the score inspector, and starts the basemap and metadata
  fetches concurrently under 15-second deadlines.
- Classifier checkpoints carry their preprocessing contract (`normalization`,
  mean/std, image size, class order; schema `scenicdriver.classifier` v1); every
  consumer derives its transform from the checkpoint. Bare legacy state dicts are
  rejected: migrate with `python -m scenicdriver.classifier.model migrate` or
  retrain. New training defaults to `resisc45` normalization; an optional
  `--normalization {imagenet,resisc45}` asserts and fails on conflict.
- Terrain slope is physical: `compute_terrain_features` requires
  `pixel_spacing_m` (derived from tile z/x/y and latitude), slope is in degrees,
  and the terrain feature contract is version 2. Feature datasets and score
  caches produced under v1 are superseded and must be regenerated.
- The heuristic labeler and active scoring share one water estimator (local
  land-only texture, terrain-validity mask, sea fill classified as water). The
  labeler's whole-image texture gate and `texture` output field are removed.
- Active-learning score caches key on the real transform configuration, a
  versioned terrain-feature contract, and injected preprocessor identity.
- Geographic splits are stable across rounds via an append-only per-region
  registry whose digest-verified snapshot is bound into the batch manifest and
  Stage-One handoff; Stage-Two admission rejects disagreeing handoffs. Baseline
  training derives validation splits from geographic blocks (benchmark tiles
  plus buffer protected) and records a run manifest; the evaluator requires
  `--run-manifest`, `--labels-csv`, and `--classifier-checkpoint`, and
  `vast_train.py run` gains `--labels-key` and `--classifier-checkpoint-key`.
- Training resume restores Python/NumPy/Torch/CUDA/MPS RNG state and the loader
  generator. All checkpoint, registry, and export writes are atomic; failed
  feature exports no longer publish a partial NPZ.
- Active-learning pool scoring uses one streaming pipeline (acquisition overlapped
  with inference, persistent workers) and keeps classifier features on-device
  through the regression head.
- Raster ingest reads only the destination tile's source window plus resampling
  halo and reuses verified acquisition hashes.
- Contributor storage is transactional SQLite (WAL); legacy CSVs import once on
  first open and CSV export is an explicit snapshot. API payloads and
  authentication are unchanged.
- Skipped annotation decisions require exactly one supported unusable reason at
  the shared save boundary (web annotator and marimo notebook); finalization
  remains the backstop.
- `.gitignore` covers `.todos/`, `.worktrees/`, `*.pem`, and `*.key`; Docker build
  contexts exclude operator state and host-built native/bytecode artifacts, and
  both images compile `_compact_search_c` for the target platform.

### Fixed

- Contributor `agreement_score` is a count-weighted mean of approved-label
  agreements; it was a `(previous + agreement) / 2` recursion starting at 0.
  Profiles persist a private `agreement_count`; scores written by the old formula
  restart from the next approval.
- Persisted road-graph edges slower than 1 km/h are no longer clamped to 1 km/h
  in duration computation, native CSR construction, or compact graph
  serialization and loading.
- `notebooks/regression.mo.py` masks unknown-class targets (`-1`) emitted by the
  heuristic labeler before the classification loss.
- `notebooks/annotate_scenic.mo.py` requires an unusable reason (sourced from
  `scenicdriver.active_learning.finalize.UNUSABLE_REASONS`) when saving a skipped
  tile and persists `unusable_reason`.

## [2026-10-04]

### Added

- `SCENIC_ROUTE_DEADLINE_SECONDS` overrides the per-region
  `route_deadline_seconds` from `config/app_regions.json`; it must be a finite
  non-negative number.
- `CONTRIB_ADMIN_TOKEN` enables `POST /v1/admin/contrib/review/run`, guarded by
  the `X-Admin-Token` header (`503` when unset, `401` missing, `403` mismatch).
- `northeast_expanded` is a documented entry in `config/app_regions.json` with its
  own `route_deadline_seconds` and `tile_scores_path`.
- The compact road-graph runtime documents its per-report score sidecar, which
  stores clamped scenic costs keyed by canonical edge rank.

### Changed

- `scripts/modeling/build_mixed_labels.py`,
  `scripts/modeling/run_regression_pipeline.py`, and
  `scripts/annotation/build_human_benchmark.py` require
  `--geographic-splits-csv`, the run's fixed `image_path`/`split` assignments;
  rows outside it are dropped and the file is validated.
- `scripts/modeling/train_regression_baseline.py` requires
  `--benchmark-split-csv`, and `run_regression_pipeline.py` also requires
  `--baseline-checkpoint`. Benchmark validation/test identities are excluded from
  training before the internal split.
- Baseline training and evaluation share one validation-membership derivation
  (`scripts/modeling/regression_split.py`). Training persists a split artifact
  (`--split-artifact`, default `<output stem>.split.json`);
  `evaluate_regression_baseline.py` requires `--split-artifact` (its
  `--val-split`/`--seed` options are removed) and fails on membership drift.
- `scripts/remote/vast_train.py run` requires `--benchmark-split-key`. A launch
  whose acknowledgement is lost records `launch_outcome: "unknown"` and keeps the
  host under every policy; only confirmed-never-launched allocations are
  destroyed before re-renting.
- `notebooks/learned_scoring.mo.py` requires the per-run `cfg.benchmark_split_csv`
  and wires `cfg.split_artifact` through training and evaluation.
- `scripts/annotation/annotate_scenic_web.py` accepts repeatable
  `--trusted-authority <host[:port]>`; public DNS names, wildcard binds, and
  reverse-proxy deployments must declare every served authority or requests are
  rejected as `untrusted_host`.
- `scripts/annotation/build_source_shift_batch.py` accepts `--image-root`; the
  annotator `raw_dir` must equal that root.
- `scripts/reports/heuristic_report.py` accepts `--learned-run-json`, attested
  run metadata that supplies missing checkpoint identities; nothing is inferred.
- The Stage-Two entry point is `scripts/modeling/run_active_scenic_autoresearch.py`
  (requires `--control-dataset`, `--expanded-benchmark-csv`,
  `--control-benchmark-csv`, `--route-qa-json`, and `--thresholds-json` for
  non-dry runs). The root `autoresearch.sh` execs the Northeast Expanded routing
  benchmark and is no longer a modeling launcher.

### Fixed

- The beta deployment contract ships each graph's `run.json` readiness gate
  (`deploy/beta_artifacts.json`, `deploy/beta_artifacts.sha256`), and
  `scripts/routing/check_beta_artifacts.py` rejects a deployment whose gate is
  missing, stale, or names build-machine paths.
- `scripts/routing/build_graph_from_osm.py` records project-root-relative artifact
  paths in `run.json` when outputs live under the project root.

### Removed

- `OMP_RUN_AUTORESEARCH` and the `bash autoresearch.sh --handoff ...` modeling
  invocation.
- `data/processed/regression/model_registry.json` is no longer tracked in Git; it
  remains a runtime deployment artifact shipped by `deploy/beta_artifacts.json`
  and written by `scripts/modeling/promote_regression_model.py`.
- `scripts/ingest/download_bbox_tiles.py`; open-data acquisition is
  `scripts/ingest/plan_active_learning_region.py` with
  `scripts/ingest/naip_3dep_workflow.py`.

### Regenerated

- `docs/assets/research/routing/*.svg` are regenerated from `figure-data.json` by
  `uv run python scripts/reports/generate_routing_research_figures.py`.
