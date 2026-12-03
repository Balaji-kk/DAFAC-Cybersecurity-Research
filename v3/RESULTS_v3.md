# DAFAC V3 results

**Status:** exploratory. All eight AIT-ADS scenarios were examined in V1/V2, so these results are not
independent confirmation. No multiplicity correction.

**Conventions.** All numbers are for held-out outer scenarios, with counts pooled over 8 folds, then
mean ± sd over seeds.
* Recall is over the 55 detectable stages (`recall_det`) unless labelled all-stage (79; ceiling 69.6%).
* FA/h counts conservative false alerts per original monitored hour.
* Primary condition: E5, delay scale 15 min + 10% loss, fresh predeclared seeds 9101–9103.
* Primary rule: maximize validation recall@15m subject to validation FA ≤ 1/h.
* Selection uses validation only, with a fresh lifecycle simulation per setting.
* Tables are in `results/tables/`, figures in `results/figures/`, protocol in `PROTOCOL_v3.md`.

## Bottom line
1. **The V3 minimum evidence window does not improve on V2.**
   * Family-level `dafac_mw` scores 42.4% @15m and 58.2% eventual at 1.79 FA/h.
   * V2 `dafac_ev` on the same streams scores 44.2% / 60.6% / 1.21.
   * Paired difference: −1.8 pts @15m [95% CI −5.0, +1.2]; −2.4 pts eventual [−4.2, −0.6]; FA
     +0.58/h [−0.18, +2.02].
   * In the matched sweep, recall@15m falls as the window grows: 44.8% at 0 s, 41–42% at 60–300 s.
     FA/h falls slightly but stays at 1.7–2.0.
   * The same holds on the repeat seeds (9001–9003) and under the mild, severe and clean conditions.
     Differences there are within ±3.6 pts; the only interval excluding 0 is a 0.10/h FA reduction
     on clean replay.
   * **Per the stopping rule, V2 is retained and the V3 policy is reported as a negative finding.**
2. **Fixed waiting with a validation-selected budget is the strongest policy**, and is reported as
   such.
   * Family level (B and reopen mode selected per fold): **56.4% @15m, 73.3% eventual, 1.26 FA/h**
     (strict FA 0.11/h; precision 0.64).
   * vs `dafac_ev`: +12.1 pts @15m [+3.7, +19.6]; +12.7 pts eventual [+6.1, +20.8]; FA +0.04/h
     [−0.23, +0.43].
   * Matched B = 600 s: **56.4% / 73.3% at 0.92 FA/h** (`any`), or 57.0% / 74.5% at 0.95 FA/h
     (`novel`). This is the best trade-off in V3, but it comes from a sub-setting table, not a
     separately validation-selected configuration.
3. **Novel reopening mainly lowers FA.**
   * immediate: 2.38 → 0.81 FA/h, with recall@15m 42.4% → 47.3%;
   * lateness-only: 1.86 → 0.91;
   * dafac_ev: 2.15 → 1.19.
   * It deliberately skips many arrivals (`novel_skip_diagnostics.md`). For immediate, about 259k
     stage-mapped positive arrivals were skipped across fold-seeds, mostly repeats inside dirb/wpscan
     bursts. It does not remove stages from the denominator.
4. **80% deadline recall remains unmet.** The best result is fixed wait: 56.4% primary, 61.2% on
   the repeat seeds, 64.8% mild, 70.9% clean.

## V3.0 reproduction gate: passed
| | V2 reported | Reproduced | Within tolerance |
|---|---|---|---|
| Immediate | 40.7 / 45.1 / 2.21 | 40.73 / 45.09 / 2.211 | yes |
| Fixed wait 900 s | 40.7 / 76.7 / 0.89 | 40.73 / 76.73 / 0.890 | yes |
| dafac_ev | 43.3 / 56.7 / 2.05 | 43.27 / 56.73 / 2.049 | yes |

Values are recall @15m / eventual / FA/h.
* **Exact counts:** 2,240 per fold, seed, policy and operating-point rows were compared with the
  V2 job files: **0 count differences** (`V3_0_reproduction_counts.csv`).
* **Thresholds:** 5 rows differ only in the 6th decimal of one selected threshold (0.988192 vs
  0.988191). This is a cross-platform floating-point difference between Linux and macOS when
  computing a score quantile; all counts are identical.

## Primary comparison (E5, seeds 9101–9103, op validation FA ≤ 1/h, family level)
| Family | @15m | eventual | FA/h | strict FA/h | precision | mean wait (s) | median lat. (s) | p90 lat. (s) | n detected |
|---|---|---|---|---|---|---|---|---|---|
| immediate | 47.3 ± 0.0 | 54.5 | 0.82 | 0.64 | 0.37 | 0 | 107 | 1,206 | 90 |
| freshness_immediate | 41.2 ± 3.8 | 57.6 | 1.11 | 0.81 | 0.50 | 0 | 205 | 2,909 | 95 |
| **fixed_wait (B selected)** | **56.4 ± 3.1** | **73.3** | 1.26 | **0.11** | 0.64 | 331 | 470 | 2,700 | **121** |
| lateness_only | 41.2 ± 2.8 | 67.3 | 1.24 | 0.78 | 0.46 | 157 | 273 | 2,915 | 111 |
| dafac_ev (V2) | 44.2 ± 1.0 | 60.6 | 1.21 | 0.62 | 0.57 | 122 | 214 | 2,849 | 100 |
| **dafac_mw (V3)** | 42.4 ± 1.0 | 58.2 | 1.79 | 0.49 | 0.60 | 118 | 224 | 2,901 | 96 |
| dafac_mw_nofresh | 44.8 ± 2.8 | 55.8 | 1.41 | 0.80 | 0.67 | 88 | 162 | 1,882 | 92 |

* **Latency** is measured from the first known-positive event, conditional on detection, using stage
  instances pooled over folds and seeds.
* **Onset-based recall@15m** is about equal to first-positive recall: fixed wait 56.4%, dafac_ev
  44.2%, dafac_mw 42.4%. There are no negative latencies on either clock (`latency_and_onset_recall.md`).
* **All-stage recall:** at 56.4% detectable, all-stage recall@15m is 56.4 × 55/79 = 39.3%.
* **Budget transfer:** every family's realized held-out FA exceeds the 1/h validation budget except
  immediate (0.82). Budgets are a validation working point, not a test guarantee.
* **Tighter budgets:** at validation budget 0.5/h, fixed wait gives 55.2% at 0.95 FA/h. At 0.05/h
  it still gives 52.7% at 0.60 FA/h, while dafac_ev falls to 26.7% (`budget_sensitivity_V3E5.md`).

## Other conditions (op FA ≤ 1/h; @15m / eventual / FA/h)
| Condition | fixed_wait | dafac_ev | dafac_mw | immediate |
|---|---|---|---|---|
| Clean replay | **70.9 / 70.9 / 0.76** | 38.2 / 38.2 / 1.80 | 41.8 / 41.8 / 1.69 | 40.0 / 40.0 / 1.89 |
| Mild (5 min + 10%) | **64.8 / 69.1 / 1.58** | 50.9 / 60.6 / 1.49 | 50.9 / 63.6 / 1.69 | 46.7 / 50.9 / 1.10 |
| E5 repeat (9001–9003) | **61.2 / 72.7 / 1.44** | 43.0 / 58.2 / 1.39 | 43.6 / 58.2 / 1.89 | 44.8 / 53.3 / 0.73 |
| Severe (30 min + 10%) | **51.5 / 72.1 / 1.48** | 36.4 / 57.0 / 1.54 | 34.5 / 56.4 / 1.98 | 36.4 / 46.7 / 0.64 |
| Random 30-min outage (any source) | 70.3–71.5 @15m, 0.75 FA/h | 38.2 @15m, 1.79–1.80 | 41.8, 1.68–1.69 | 40.0, 1.89 |

Full outage results are in `main_V3outrand.md`.

## Matched lifecycle comparisons (E5, op FA ≤ 1/h within each sub-setting)
* **Minimum window** (`matched_V3E5.md`, `V3_minwindow_matched.png`):
  * window 0 = V2 for both models;
  * a longer window lowers recall@15m by 2–4 pts and eventual recall by ≤ 2.5 pts;
  * FA falls only slightly and stays at ≥ 1.7/h;
  * the no-freshness model is within noise of the fresh model at every window.
* **Fixed-wait budget** (`V3_fixedwait_matched.png`):
  * B = 600 s is best: 56–57% @15m, 73–75% eventual, about 0.92–0.95 FA/h;
  * B = 900 s drops @15m to 41–42%, because decisions land at the 15-min edge;
  * B ≤ 180 s raises FA to 1.3–1.8/h.

## Aspirational targets (primary E5)
| Target | Best V3 | Met |
|---|---|---|
| 55–65% @15m | fixed wait 56.4% | yes, at 1.26 FA/h; B = 600 matched: 56.4% at 0.92 |
| 75–85% eventual | fixed wait 73.3%; B = 600 novel 74.5% | no (close) |
| ≤ 1 conservative FA/h | fixed wait B = 600 matched 0.92; immediate 0.82 | only for those settings |
| Median latency ≤ 300 s | immediate 107 s, dafac_ev 214 s; fixed wait 470 s | not by the best-recall policy |
| 80% @15m (stretch) | 56.4% | no |

## Diagnostics
* **Integrity:** 0 timeout violations, 0 consumed-evidence reuse, 0 unexpected suppression after
  negatives (`reopen = any`), and 0 negative latencies, in every V3 condition (`integrity_audit.md`).
* **Wardbeck** (fold 5, validation = wheeler): selection lands on never-emit-like thresholds for
  every family, giving 0% held-out recall. Wheeler's validation FA is very high, and nothing was
  tuned to change this.
* **Wheeler** (fold 6): dominates FA when held out, at 7.6–13 FA/h for adaptive policies and 8.8 for
  fixed wait. It accounts for 88% of fixed-wait, 78% of dafac_ev and 91% of dafac_mw false alerts in
  the primary condition. It is reported, not excluded.
* **Selection frequencies** (`selected_settings_frequency.csv`):
  * fixed wait mostly chose B ∈ {120, 300, 600};
  * `dafac_mw` mostly chose window 300 or 0;
  * the novel reopen mode was chosen in 54–79% of fold-seeds for the immediate, lateness-only and
    dafac_ev families.

## Limitations
* **Statistical scope:** single-scenario validation, with fold 5/6 instability. Eight clusters only,
  and the bootstrap is exploratory. The validation FA budget does not transfer to realized test FA.
* **Not run:**
  * Nested calibration sensitivity: declared optional and not run. In V2 it made fixed wait stronger
    and the adaptive policies weaker.
  * Adaptive B = 300 sensitivity: not declared, so not run.
  * Targeted outages.
* **Observation hours:** the sensitivity using actual observation hours (`fa_per_obs_hour`) is in
  the summary CSVs. Observation extensions under delay: median 0.09 h, maximum 6.9 h, on 95–144-h scenarios.
* **Horizon truncation** counts are not separately tabulated. They affect only candidates that start
  in the last B seconds of a replay.
* **Scope of claims:** no cross-domain validation is claimed; adaptation by other researchers would
  require new labelled data.
