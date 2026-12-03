# DAFAC V3: minimum evidence window, novel reopening, fair fixed-wait selection

V3 starts from V2 and keeps V2's data, labels, models, features, cooldown and FA definitions unchanged
(`PROTOCOL_v3.md`). Results are in `RESULTS_v3.md`.
* **V2 is preserved:** checksums of V2's files are in `archive_v2/v2_files.sha256`, and the V2 report
  is in `archive_v2/`.
* **Status:** exploratory. All eight AIT-ADS scenarios were examined in V1 and V2, so this is not
  independent confirmation.

## What changed in code (`src/`)
| File | Change |
|---|---|
| `engine2.py` | See the list below. |
| `evaluate3.py` | Novelty-skip audit. `select3`, which applies the specified tie-break order. |
| `run3.py` | V3 runner. For each family it simulates the validation grid with a fresh lifecycle per setting, selects on validation at family and matched-sub-setting level, then simulates only the selected settings on the outer test scenario. |
| `remote_shard3.py`, `sagemaker/entry3.sh` | SageMaker Processing sharding, with automatic retry at fewer workers. |
| `aggregate3.py` | V3.0 gate, tables, bootstrap, plots. |

`engine2.py` changes:
* New `minwait` policy, the evidence-aware rule with a forced minimum window:
  * The exact evaluation point s + min_wait_s is added, and arrivals at that instant count before
    scoring.
  * Never-emit has an explicit lifecycle and produces no alerts.
  * 0 ≤ min_wait_s ≤ B is enforced.
* Two-stage trajectory cache. Every start not decided at its first point gets a trajectory up to
  s + 300. It is extended to the deadline E whenever any wait signal is active at its last valid
  point for any window. Running past an incomplete trajectory raises an error rather than deciding
  silently.
* Row flags separate base points from window points, so V2 policies are unaffected by the extra
  points.
* `waited` now means decision time > start.

## Policy families
Within each family, selection is joint over its sub-settings, reopen mode (`any` or `novel`) and the
thresholds from the V2 grid, including never-emit.

| Family | Model | Sub-settings |
|---|---|---|
| immediate | base | – |
| freshness_immediate | fresh | – |
| fixed_wait | fresh | B ∈ {60, 120, 180, 300, 600, 900} |
| lateness_only (V2) | fresh | – |
| dafac_ev (V2) | fresh | – |
| **dafac_mw (V3)** | fresh | min_wait ∈ {0, 60, 120, 180, 300} |
| dafac_mw_nofresh | base (same lifecycle) | min_wait ∈ {0, 60, 120, 180, 300} |

## Regression tests (`tests/test_v3.py` plus V1/V2 tests; output in `results/regression_stdout.txt`)
* V2 parity: `min_wait = 0` matches `dafac_ev` exactly. V2 policies are unchanged when the cache also
  holds V3 window trajectories.
* Cached simulator vs independent slow reference, over randomized streams:
  * budgets 900/300/120 s, every window ≤ B;
  * several threshold and floor settings, including never-emit and no-release;
  * both wait signals and both reopen modes;
  * fixed wait at short budgets.
* Forced window:
  * a low score with no missing source still waits;
  * high score releases immediately;
  * the arrival exactly at the window point is included and later ones excluded;
  * no candidate waits past the end or the horizon;
  * never-emit produces zero positives;
  * invalid windows are rejected;
  * the `waited` semantics hold.
* Novelty audit counts on a constructed stream.
* Carried over from V1/V2: future evidence, cooldown boundary, simultaneous arrivals, entity
  independence, exact deadline, exact history windows, and the never-detected-at-∞ metric fix.

Integrity counters (timeout, evidence reuse, unexpected suppression after negatives, negative latency)
are logged for every test-scored setting.

## Compute
* **Where:** SageMaker Processing, us-east-1. Six instances (3 × ml.c7i.48xlarge,
  3 × ml.c6i.32xlarge) using the existing SageMaker execution role, with no IAM changes. Package
  versions were pinned to the local ones, and the environment and all tests were verified inside each
  container.
* **Storage:** a private bucket with all public access blocked, deleted after download.
* **Not included in the review zip:** models, traces, masks and raw data. These are kept in
  `~/dafac-research-v3`.

## Reproduce
```bash
python -m pytest -q tests
python -I src/run3.py "$PWD" run all 4        # or SageMaker: sagemaker/entry3.sh with sagemaker/v3_shard*.json
python -I src/aggregate3.py "$PWD" <v2_root>
```
