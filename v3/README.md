# V3 research implementation

Companion code for *Freshness-Aware Adaptive Alert Correlation for Multi-Stage Cyberattack Detection Under Delayed and Incomplete Telemetry*.

This snapshot evaluates multiple alert-release policies, including DAFAC-EV and DAFAC-MW as adaptive comparators. Optimized fixed waiting achieved higher primary recall, whereas immediate scoring and adaptive release offer different timeliness–coverage trade-offs. The proposed combined alert lifecycle described in the [repository README](../README.md#proposed-hybrid-direction-not-evaluated) is conceptual and is not part of this tested implementation.

See [README_v3.md](README_v3.md), [PROTOCOL_v3.md](PROTOCOL_v3.md), and [RESULTS_v3.md](RESULTS_v3.md) for the archived experimental documentation. These retain their original terminology and stopping rule; retaining V2 for comparison is not a recommendation to deploy DAFAC over the alternatives. The eight scenarios were previously examined. Raw data, normalized parquet, trained models, full traces and private cloud deployment details are not distributed here. Reproduction requires data preparation described in the archived README and original AIT-ADS author resources.

Source checksums are preserved in `configs/v3_code_final.sha256`; the original README was sanitized to remove a cloud account identifier. The exact experimental source snapshot is [49581ea](https://github.com/Balaji-kk/DAFAC-Cybersecurity-Research/commit/49581ea67b45539715a9885c1152765984ce9240). This documentation update does not alter evaluated code or results.
