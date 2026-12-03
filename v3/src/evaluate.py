"""Offline evaluation: stage recall vs deadline, false alerts/hour, workload, AUPRC.

Definitions (labels attached only here, never in replay inputs):
  * A stage is DETECTED at time t_d by the first positive decision whose evidence contains a
    known-positive alert mapped to that stage (stage mapping: see normalize.py).
  * Detection latency = t_d - first_positive_time (original event time of the stage's first
    known-positive alert). recall@D counts stages with latency <= D. D=inf = any time in the replay.
  * recall_all: denominator = full labels.csv stage inventory of the scenario (79 total; preserved
    under loss/outage). recall_det: denominator = stages with >=1 known-positive alert (55 total).
  * false alert = positive decision whose evidence has no known-positive alert ("FA", conservative:
    unknown-only evidence counts as false). FA_strict = evidence entirely known-negative.
  * Rates use the scenario's original monitored duration (incl. quiet periods) as denominator.
"""
import numpy as np
from sklearn.metrics import average_precision_score

DEADLINES = (300, 900, 1800, np.inf)
DL_NAMES = {300: "5m", 900: "15m", 1800: "30m", np.inf: "inf"}


def stage_detection_times(cand, stages_ev, positive, n_codes):
    det = np.full(n_codes, np.inf)
    for t, st, p in zip(cand["decision_time"], stages_ev, positive):
        if p and len(st):
            det[st] = np.minimum(det[st], t)
    return det


def score_counts(cand, truth, positive, stage_tab, hours):
    """stage_tab: DataFrame rows of the scenario's stages with columns code, first_positive_time, detectable."""
    has_pos, all_neg, stages_ev = truth
    n_codes = int(stage_tab.code.max()) + 1 if len(stage_tab) else 1
    det = stage_detection_times(cand, stages_ev, positive, max(n_codes, 1))
    codes = stage_tab.code.to_numpy()
    fpt = stage_tab.first_positive_time.to_numpy()
    dc = det[codes]
    lat = np.where(np.isfinite(dc), dc - fpt, np.nan)  # nan = never detected (or undetectable)
    r = {"n_stages": len(codes), "n_detectable": int(stage_tab.detectable.sum()),
         "hours": hours, "n_candidates": int(len(positive)), "n_positive": int(positive.sum()),
         "n_fa": int((positive & ~has_pos).sum()), "n_fa_strict": int((positive & all_neg).sum()),
         "n_tp_decisions": int((positive & has_pos).sum())}
    for D in DEADLINES:
        r[f"det_{DL_NAMES[D]}"] = int(np.nansum(np.where(np.isnan(lat), False, lat <= D)))
    ok = np.isfinite(lat)
    r["latency_sum"] = float(np.nansum(np.where(ok, lat, 0)))
    r["latency_n"] = int(ok.sum())
    wait = cand["decision_time"] - cand["start"]
    r["wait_sum_pos"] = float(wait[positive].sum())
    r["n_waited_silence"] = int(np.asarray(cand["waited_on_silence"]).sum())
    return r


def finalize(r):
    """Turn summed counts into rates (works for one scenario or pooled sums)."""
    out = dict(r)
    for D in DEADLINES:
        k = DL_NAMES[D]
        out[f"recall_all_{k}"] = r[f"det_{k}"] / max(r["n_stages"], 1)
        out[f"recall_det_{k}"] = r[f"det_{k}"] / max(r["n_detectable"], 1)
    out["fa_per_hour"] = r["n_fa"] / r["hours"]
    out["fa_strict_per_hour"] = r["n_fa_strict"] / r["hours"]
    out["alerts_per_hour"] = r["n_positive"] / r["hours"]
    out["candidates_per_hour"] = r["n_candidates"] / r["hours"]
    out["precision_decisions"] = r["n_tp_decisions"] / max(r["n_positive"], 1)
    out["mean_latency_s"] = r["latency_sum"] / max(r["latency_n"], 1)
    out["mean_wait_pos_s"] = r["wait_sum_pos"] / max(r["n_positive"], 1)
    return out


def sweep(cand, truth, stage_tab, hours, thresholds):
    """For threshold-independent lifecycles (immediate / fixed_wait)."""
    s = cand["score"]
    return [(th, finalize(score_counts(cand, truth, s >= th, stage_tab, hours))) for th in thresholds]


def select(results, rule):
    """results: list of (params, metrics). rule 'fa1' or 'rec80'. Returns (params, metrics, note)."""
    if rule == "fa1":
        ok = [x for x in results if x[1]["fa_per_hour"] <= 1.0]
        if ok:
            best = max(ok, key=lambda x: (x[1]["recall_all_15m"], x[1]["recall_det_inf"], -x[1]["fa_per_hour"]))
            return best[0], best[1], "fa<=1/h"
        best = min(results, key=lambda x: (x[1]["fa_per_hour"], -x[1]["recall_all_15m"]))
        return best[0], best[1], "fa_budget_infeasible_min_fa"
    if rule == "rec80":
        ok = [x for x in results if x[1]["recall_det_inf"] >= 0.8]
        if ok:
            best = min(ok, key=lambda x: (x[1]["fa_per_hour"], -x[1]["recall_det_15m"]))
            return best[0], best[1], "recall_det>=0.8"
        best = max(results, key=lambda x: (x[1]["recall_det_inf"], -x[1]["fa_per_hour"]))
        return best[0], best[1], "recall80_infeasible_max_recall"
    raise ValueError(rule)


def auprc(y, p):
    if y is None or len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(average_precision_score(y, p))
