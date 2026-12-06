# Simplicity pass (2026-12)

Code LOC = `git ls-files '*.py' '*.ts' '*.tsx' | xargs wc -l` (tests included, lockfiles/CSS/docs excluded).
Decision points = sum of (CCN - 1) over all functions from `lizard . -x "*/node_modules/*" -x "*/dist/*" --csv`.

| Metric | Before | After |
|---|---|---|
| Code LOC, all | 7,665 | 4,666 (1.64x) |
| Python, non-test | 4,235 | 1,938 (2.19x) |
| TS/TSX (visualizer) | 1,996 | 1,295 (1.54x) |
| Tests (unchanged) | 1,434 | 1,434 |
| Files counted | 22 | 23 |
| Decision points | 592 | 348 |
| Functions over CC 10 | 12 | 0 |

Under 2x overall: the 1,434 test lines were kept as-is, and the visualizer is a live UI whose pages
were deduplicated rather than removed.

## Abstractions questioned

- Kernel research instruments with no caller, test or user doc (controllability gramian, reachable-budget LP,
  linearization radius, leverage operator, friction/bias setters, `simulate`/verbose demo): **deleted** (scipy dropped).
- Separate single vs batch transition paths, and `_softmax_lane`: **collapsed** into one batched lane.
- Edge-learning branches per (contextual x telemetry x batch) shape: **collapsed** to stats on one context axis (C=1 when not contextual).
- Edge-learning and memory-law config dicts: **typed** as frozen dataclasses with `Literal` tags; `exp3_weight_cap` (documented as inert) **deleted**.
- Duplicate flow/entropy/mixing math in the simulator: **collapsed** into kernel helpers (`flow_stats`, `entropy_bits`, `spectral_mixing_time`).
- `_draw_*` RNG wrappers: **collapsed**; the kernel holds a Generator or the legacy global RandomState.
- API broadcast loop + event slot: **merged** into the tick loop; WebSocket controls are a table; custom topology load reuses the session builder.
- `SessionManager` (create/set/replace_default/new_session_id/prune): **reduced** to get/put/all_active.
- `DomainAdapter`: **kept** (it is the preset data); `node_bias_idx` and `build_topology` folded in.
- Visualizer pages: **kept**; shared types/helpers moved to `src/lib.ts`, repeated widgets to `UIControls.tsx`; unused `ModeButton` deleted.

## Complexity hotspots (lizard CCN, before -> after)

| Function | Before | After |
|---|---|---|
| `_edge_learning_potential` | 26 | `_EdgeLearner.potential` 3 |
| `configure_edge_learning` | 25 | 2 (+ `_validate_edge_learning` 8) |
| `edge_learning_step` | 20 | 4 |
| `api.mall_stream` | 20 | 2 (+ `apply_controls` 4) |
| `MallPort` | 19 | split; max 7 (`MallSidebar`) |
| `memory_law_step` | 15 | 8 |
| `_edge_learning_uncertainty` | 14 | 2 |
| `post_diagnostic` | 11 | 3 |

## Verified

- `pytest tests/` (102 tests): 102 passed before and after.
- Differential check of old vs new kernel on a random 7-node graph (static, ucb, contextual arbitrated ucb with
  reliability, exp3, contextual ucb): transition matrices, batch, stationary, direct solve, leverage, stationary
  leverage, mixing time, edge-learning state and seeded `simulate_batch` paths all equal.
- `ruff check .` and `mypy` (strict) clean. `npm run lint` and `npm run build` clean (lint had 19 errors before).
- Headless Chrome render of `/`, `/base`, `/mall`, `/compare` against a live backend: all pages render and stream.

## Behavior changes (small)

- `configure_edge_learning(mode="static", ...)` no longer validates the ignored knobs; `exp3_weight_cap` removed.
- `/api/topology/load` rejects malformed `nodes`/`edges` with 422 (pydantic) instead of 400.
- `api.kernel` / `api.sim` are import-time references to the default session and are no longer re-synced.
- The visualizer's Mall and Inspector views share one sponsor-target heuristic; the inspector outbound list shows bars.

## Remaining work

- Lint ratchet: `kernel.py`, `simulator.py` (PLR0913: keyword-argument research constructors); `tests/*` (no
  annotations yet); visualizer pages (`max-lines-per-function`).
- `adapters.py` is mostly preset data (423 lines); moving presets to JSON would shrink code but is a product choice.
