# Freshness-Aware Adaptive Alert Correlation for Multi-Stage Cyberattack Detection Under Delayed and Incomplete Telemetry

Companion research code for a comparative study of security alert correlation under delayed and incomplete telemetry. DAFAC is one evaluated adaptive policy, not a recommended replacement for all other strategies.

## Research objective

Investigate the trade-offs between detection timeliness, attack-stage coverage and false-alert burden across immediate scoring, freshness-aware scoring, bounded fixed waiting, lateness-only decisions and adaptive waiting, including evidence-sensitive candidate reopening.

## Primary V3 findings

AIT-ADS, eight previously examined scenarios, held-out outer folds, delay scale 15 minutes, 10% loss, seeds 9101–9103. Thresholds and applicable policy settings selected on validation data only.

| Policy | 15-minute detectable-stage recall | Eventual detectable-stage recall | Conservative false alerts/hour | Median detection latency (s) |
|---|---:|---:|---:|---:|
| Immediate | 47.3% | 54.5% | 0.82 | 107 |
| Freshness immediate | 41.2% | 57.6% | 1.11 | 205 |
| Optimized fixed wait | 56.4% | 73.3% | 1.26 | 470 |
| Lateness only | 41.2% | 67.3% | 1.24 | 273 |
| DAFAC-EV (V2) | 44.2% | 60.6% | 1.21 | 214 |
| DAFAC-MW (V3) | 42.4% | 58.2% | 1.79 | 224 |
| DAFAC-MW without freshness | 44.8% | 55.8% | 1.41 | 162 |

Recall above uses 55 detectable stages (165 stage–seed instances); 79 annotated stages exist in total. Latency is conditional on detection and measured from the first known-positive event. Realized test false-alert rates need not satisfy the validation budget of 1/hour. The experiments do not establish universal superiority for any policy. Fixed waiting had the strongest primary recall; immediate scoring had the shortest conditional median latency; adaptive release offers a different latency–coverage trade-off. Novel-evidence reopening reduced alert burden in sensitivity comparisons, but may suppress legitimate recurring evidence.

## Proposed hybrid direction (not evaluated)

The comparative findings motivate a cybersecurity-specific hybrid alert lifecycle combining:

1. Immediate release for sufficiently high-confidence evidence.
2. Freshness-aware adaptive reassessment as additional evidence arrives.
3. Bounded evidence collection for uncertain candidates, with an exact decision deadline.
4. Coordinated release, duplicate suppression and evidence-sensitive reopening.

The intended goal is timely alerting while retaining useful detection coverage and controlling repeated alerts. This is a conceptual proposal, not implemented or experimentally validated in the current release. Combining policies may increase false alerts or introduce conflicting decisions; joint calibration, shared candidate management and a fair held-out evaluation would be required before claiming benefits.

## Code and evidence

- [V3 source and instructions](v3/README.md)
- [Frozen protocol](v3/PROTOCOL_v3.md)
- [Original V3 results](v3/RESULTS_v3.md)
- [Regression tests](v3/tests/)
- [Source checksum manifest](v3/configs/v3_code_final.sha256)
- [Pinned experimental source snapshot](https://github.com/Balaji-kk/DAFAC-Cybersecurity-Research/commit/49581ea67b45539715a9885c1152765984ce9240)

Earlier workflows in .github/workflows/ are preserved as historical experiments, not the current manuscript evaluation protocol. Results are exploratory, not independent confirmation. The source release excludes raw and normalized data, trained models, full traces and private cloud deployment details. Complete raw-data reproduction and independent raw timestamp alignment verification remain outstanding. No new experiment was run for this documentation revision.
