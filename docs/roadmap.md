# Roadmap

This is the canonical forward plan. Completed experiment details belong in the research logs; operational procedures belong in setup guides.

## Product

- Add optional signed-in contributor annotation mode with credits and a shadow QA queue.
- Expand the region selector and validate additional configured regions end to end.
- Keep the responsive New England North web app as the canonical client.

## Model quality

Masswhites v6 was the promoted baseline in the historical Masswhites era; its measurements and provenance remain in the [canonical ML research log](research/ml-research-log.md), not as metrics for the current deployment.

The current default deployment in [`config/app_regions.json`](../config/app_regions.json) is New England North with Prompt Two exp02 run `prompt_two_candidate_exp02_fresh_test20_20260810` and checkpoint `data/processed/regression/checkpoints/0a165e429c8ac050524c7da409dd533d2de8849600c5dd8605aa1a1024d823e9.pt`. The route-enabled Northeast Expanded entry uses run `prompt_two_candidate_exp02_expanded_20260810` and declares no region-local checkpoint override. The legacy Masswhites entry retains its v6 checkpoint with route planning disabled; it is not the current default model.

- Expand weakly supervised regional training data without making new human labels the immediate bottleneck.
- Compare the current RESISC-based feature recipe with a geospatial foundation embedding on the same labels and split.
- Evaluate every candidate against the existing human benchmark; weak-label validation alone is not a promotion gate.
- Promote only after benchmark, report-distribution, and route-level QA pass.
- Resume broader human labeling when candidates fail to improve the human benchmark or regional calibration remains weak.

## Data and reporting

- Add a repeatable region pipeline from tile acquisition through labels, reports, and deployment metadata.
- Extend visual QA and learned reports to additional representative regions.
- Keep data provenance, hashes, and generated outputs under the canonical paths in [`data/README.md`](../data/README.md).
- Evaluate the [nationwide streaming score-map proposal](research/nationwide-streaming-score-map.md) through parity, human source-shift, and metered cost pilots before any CONUS execution.

## Routing

The bounded scenic scalar traversal, compact-search heap improvements, and bounded exact warm-response cache are retained. Their production evidence and policy boundaries are recorded in the [routing performance log](research/routing-performance-autoresearch.md).

- Revalidate the fixed production workload after the corrected detour and best-effort highway policies.
- Reduce exact Northeast Expanded cache-miss latency; the sub-50 ms result applies only to repeated identical warm requests.
- Keep future routing optimization evidence-driven: profile first, preserve route identity and correctness invariants, then compare on a fixed workload.
- Consider exact precomputed indexes only with an approved graph/deployment artifact change and production preprocessing plan.

## Release

- Keep the complete beta artifact set versioned in the private artifact store.
- Bootstrap and checksum-verify artifacts before building or starting the beta.
- Keep models, generated data, credentials, and tokens outside Git and image layers.
- Treat GitHub Actions as the clean-checkout source gate and the [deployment runbook](setup/deployment.md) as the hosted-beta gate.

## Open engineering items

Carried over from the retired 2026-10 audit tracker; everything else from that audit is implemented. Verified against the tree.

### Owner decisions and release follow-ups

- **`archive/` retention.** Delete the frozen snapshots per the clean-cutover policy, or keep them with a documented exception ([`archive/archive.md`](../archive/archive.md)).
- **Publish the remote-training image** `ian139/scenicdriver-remote-training:torch2.10.0-cu128-20261006` (recipe: `Dockerfile.remote-training`) before the next rental; vast.ai has no instance-expiry knob, so the in-run timeout stops training but not billing ([Vast.ai runbook](setup/vast-training.md)).
- **Regenerate derived data before the next training round.** Feature datasets and score caches produced before terrain contract v2 are superseded; legacy classifier checkpoints need `python -m scenicdriver.classifier.model migrate` or retraining.
- **Verify shipped sidecars.** Score sidecar JSONs on the artifact host must carry `tile_scores_sha256` equal to the report digest before release (`deploy/beta_artifacts.json`).
- **Wheel resource root.** Non-editable installs resolve `config/` and artifacts from the checkout (`src/scenicdriver/app_api/main.py`); define a wheel resource-root policy if deployments stop mounting the checkout.

### Scripts and systems

- **Duplicated `sys.path` bootstrap** in 29 files under `scripts/` — consolidate into one importable helper that respects the grouped-CLI layout.
- **Stale allowlists** in `scripts/reports/autoresearch_cleanup_metric.py` (`ROOT_FILES` and related).
- **`autoresearch.sh` location/naming** at the repo root (it execs the Northeast Expanded routing benchmark).
- **Brandkit worktree ownership** decision (`.worktrees/` is ignored; ownership is undecided).

### API (`src/scenicdriver/app_api/main.py`)

- Typed response models instead of `dict[str, Any]` (52 occurrences).
- Structured no-route reasons instead of matching on message strings.
- Consistent project-root path resolution and release of caches at shutdown.

### Viewer (`apps/new_england_north/`)

- Revoke heatmap blob URLs (`viewer.js` `createObjectURL`); validate binary-grid headers; derive camera padding from actual dock bounds.
- Accessibility and mobile polish: attribution occlusion on mobile, touch-target sizes, faint-text contrast (4.06:1), `<label for>` on the address fields, heatmap legend/scale, `viewport-fit=cover`, ArrowUp initial-index and scroll-into-view in autocomplete.
- CSP/integrity for the CDN-loaded MapLibre.

### ML and data

- Classifier validation loss uses batch-mean weighting (`src/scenicdriver/classifier/train.py`).
- Geometry CRS is inferred from coordinate magnitude (`data_pipeline/raster_processing.py`); make it explicit.
- Truthful terrain feature names (`terrain/features.py`).
- Label CSV `default_lat`/`default_lon` fall back to 0/0 (`heuristics/labeler.py`).
- Active-selection disagreement component uses separately min-max normalized scores (`active_learning/selection.py`).
- Score-domain validation in `ScenicScoreDataset` (`scenic_scorer/regression.py`).
- S3 download identity pinning (`data_pipeline/s3.py`) and injected-client retry validation (`data_pipeline/metered_transport.py`).
- Vast baseline jobs lack training continuation (`scripts/remote/vast_train.py`).
- Notebooks derive the project root from `Path.cwd()` (`annotate_scenic`, `classifier`, `regression`); `notebooks/classifier.mo.py` trains on open.
