# DAFAC V3 frozen protocol

**Frozen:** before any outer-test scoring at scale; see `configs/v3_protocol_frozen_at.txt`.
**Hashes:** `configs/v3_code.sha256` (code, tests, registry, data, models).
**Registry:** `configs/v3_protocol_registry.json`.
**Status:** exploratory. All eight AIT-ADS scenarios were examined in V1 and V2, so these results are
not independent confirmation.

## Unchanged from V2
* AIT-ADS normalized data (same SHA-256)
* 79 annotated / 55 detectable stages
* author-label mapping
* host-level attribution
* frozen V2 models `exact_aug_f*` with their V2-selected hyperparameters (no refit)
* V2 features with exact history windows
* positive-only cooldown 300 s, strict next arrival after negatives
* exact candidate deadline
* conservative FA definition
* V2 threshold and parameter grids, including the never-emit sentinel
* single-validation-scenario Platt calibration
* eight leave-one-scenario-out outer folds, with the validation scenario = next scenario

The outer test scenario never enters training, calibration or selection.

## New in V3
* **Policy `dafac_mw`** (V3.1): the evidence-aware rule with a forced minimum evidence window
  `min_wait_s` ∈ {0, 60, 120, 180, 300}, B = 900.
  * The window gets an exact evaluation point at s + min_wait_s (if < E), with arrivals at that
    instant included before scoring.
  * High-confidence release is allowed at any point. No candidate waits beyond E = min(s + B, obs_end).
  * `min_wait_s = 0` reproduces V2 `dafac_ev` exactly (tested).
  * Never-emit (low = high = floor = 1.01) yields zero positives. Its lifecycle waits through the
    window, then dismisses.
  * `dafac_mw_nofresh` is the same policy with the static base model.
* **Reopening** (V3.2): `any` vs `novel` for every family (V2 novelty definition). Novelty-gate skips
  are audited (arrivals, seconds, known-positive and mapped-positive arrivals skipped); this is a
  diagnostic only.
* **Fixed wait** (V3.3): B ∈ {60, 120, 180, 300, 600, 900}, selected jointly with threshold and reopen
  mode. The 15-min scoring deadline is independent of B.
* **Selection** (validation only, fresh lifecycle simulation per setting):
  * Rules: `fa{0.05, 0.1, 0.2, 0.5, 1.0}`, primary `fa1.0` (maximize validation recall@15m subject to
    validation FA ≤ 1/h), plus `rec80` and `rec80_15m`.
  * Tie-break order: higher validation recall@15m, higher eventual recall, lower FA/h, shorter wait,
    `any` before `novel`, then grid order.
  * Selection happens at two levels: family-level (joint over window/B, reopen and thresholds) and
    matched sub-setting (per window/B × reopen; rules `fa1.0` and `rec80`).
  * Infeasibility is flagged, with the predeclared fallback.
  * Only the selected settings are simulated on the outer test scenario.
* **Validation replay seed** = test seed + 100000 (distinct streams). The clean replay is
  deterministic.

## Conditions (8 folds each)
| ID | Condition | Seeds |
|---|---|---|
| V3clean | clean replay | – |
| V3E5 (primary) | delay scale 15 min (450/900/1800 s) + 10% loss | 9101, 9102, 9103 |
| V3E5rep | same as E5 (repeat/sensitivity; seeds already used in V2) | 9001, 9002, 9003 |
| V3mild | 5 min + 10% loss | 9101–9103 |
| V3severe | 30 min + 10% loss | 9101–9103 |
| V3outrand | random 30-min single-source outage (V2 generator), no delay/loss | 9101–9103 |

**V3.0 reproduction gate:** V2 `E10_E5` on seeds 42/123/456/789/2026, using the V2 runner (`run2.py`)
on the V3 code base. The counts per fold and seed are compared to the V2 job files.

## Not run
* **Nested-calibration sensitivity:** declared optional; not run in V3 for budget reasons.
* **Adaptive B = 300 sensitivity:** not declared, so not run.
* **Targeted outages:** optional; not run.
