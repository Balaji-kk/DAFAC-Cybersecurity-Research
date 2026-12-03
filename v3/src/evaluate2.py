"""v2 offline evaluation (labels attached only here).

Stage credit: a stage is detected at t_d by the first POSITIVE decision whose consumed evidence (arrivals in
[start, t_d]) contains a known-positive alert mapped to that stage. Denominators are frozen before disruption:
79 labels.csv stages (recall_all) and 55 stages with >=1 mapped known-positive alert (recall_det).
Latency is reported from (a) the stage's first original known-positive event time and (b) the annotated
onset (labels.csv start). Negative latency w.r.t. (a) is impossible by construction and is counted as a
violation if it ever occurs (never clipped).
FA = positive decision with no known-positive evidence (conservative); strict FA = evidence entirely
known-negative; unknown-only and mixed (unknown+negative) evidence are reported separately.
Rates use the original monitored hours.
"""
import numpy as np

DEADLINES = {"5m": 300, "15m": 900, "30m": 1800, "inf": np.inf}
FA_BUDGETS = [0.05, 0.1, 0.2, 0.5, 1.0]
RULES = [f"fa{b}" for b in FA_BUDGETS] + ["rec80", "rec80_15m"]
PRIMARY = "fa1.0"


def score(stream, cand, stage_tab, hours, budget=None, check_cooldown=None, reopen="any"):
    pos = np.asarray(cand["positive"]).astype(bool)
    n = len(pos)
    has_pos = np.zeros(n, bool)
    all_neg = np.zeros(n, bool)
    unk_only = np.zeros(n, bool)
    mixed = np.zeros(n, bool)
    codes_max = int(stage_tab.code.max()) + 1 if len(stage_tab) else 1
    det = np.full(codes_max, np.inf)
    reuse = negcd = 0
    ent = np.asarray(cand["entity"])
    if n:
        names, inv = np.unique(ent.astype(str), return_inverse=True)
        for gi, name in enumerate(names):
            idx = np.nonzero(inv == gi)[0]
            idx = idx[np.argsort(cand["start"][idx], kind="stable")]
            e = stream.entities[name]
            lo = cand["ev_lo"][idx].astype(np.int64)
            hi = cand["ev_hi"][idx].astype(np.int64)
            npos = e.cum_pos[hi] - e.cum_pos[lo]
            nneg = e.cum_neg[hi] - e.cum_neg[lo]
            nunk = e.cum_unk[hi] - e.cum_unk[lo]
            has_pos[idx] = npos > 0
            all_neg[idx] = nneg == hi - lo
            unk_only[idx] = (npos == 0) & (nunk == hi - lo)
            mixed[idx] = (npos == 0) & (nunk > 0) & (nneg > 0)
            for k in idx[pos[idx] & (npos > 0)]:
                st = e.stage[int(cand["ev_lo"][k]):int(cand["ev_hi"][k])]
                st = np.unique(st[st >= 0])
                if len(st):
                    det[st] = np.minimum(det[st], cand["decision_time"][k])
            if len(idx) > 1:
                reuse += int((lo[1:] < hi[:-1]).sum())
                if check_cooldown == "positive" and reopen == "any":
                    neg = ~pos[idx[:-1]]
                    nxt = np.searchsorted(e.U, cand["decision_time"][idx[:-1]], "right")
                    ok = nxt < len(e.U)
                    bad = neg & ok & (e.U[np.minimum(nxt, len(e.U) - 1)] != cand["start"][idx[1:]])
                    negcd += int(bad.sum())
    codes = stage_tab.code.to_numpy()
    fpt = stage_tab.first_positive_time.to_numpy()
    onset = stage_tab.onset.to_numpy()
    dc = det[codes]
    found = np.isfinite(dc)
    lat_fp = np.where(found, dc - fpt, np.nan)
    lat_on = np.where(found, dc - onset, np.nan)
    r = {"n_stages": int(len(codes)), "n_detectable": int(stage_tab.detectable.sum()), "hours": float(hours),
         "n_candidates": int(n), "n_positive": int(pos.sum()), "n_fa": int((pos & ~has_pos).sum()),
         "n_fa_strict": int((pos & all_neg).sum()), "n_fa_unknown_only": int((pos & unk_only).sum()),
         "n_fa_mixed": int((pos & mixed).sum()), "n_tp_decisions": int((pos & has_pos).sum()),
         "n_latency_violation": int(np.nansum(lat_fp < 0)), "n_detected": int(found.sum())}
    for k, D in DEADLINES.items():
        r[f"det_{k}"] = int(np.sum(found & (lat_fp <= D)))
    wait = cand["decision_time"] - cand["start"]
    r["wait_sum_pos"] = float(wait[pos].sum())
    r["n_waited"] = int(np.asarray(cand.get("waited", np.zeros(n))).sum())
    r["n_timeout_violation"] = int(((wait < 0) | (wait > budget)).sum()) if budget is not None else 0
    r["n_evidence_reuse"] = reuse
    r["n_negative_cooldown_suppression"] = negcd
    stage_rows = [{"code": int(c), "detected": bool(f), "decision_time": float(d) if f else None,
                   "latency_first_pos_s": float(l1) if f else None, "latency_onset_s": float(l2) if f else None}
                  for c, f, d, l1, l2 in zip(codes, found, dc, lat_fp, lat_on)]
    return r, stage_rows


def finalize(r):
    o = dict(r)
    for k in DEADLINES:
        o[f"recall_all_{k}"] = r[f"det_{k}"] / max(r["n_stages"], 1)
        o[f"recall_det_{k}"] = r[f"det_{k}"] / max(r["n_detectable"], 1)
    h = r["hours"]
    o["fa_per_hour"] = r["n_fa"] / h
    o["fa_strict_per_hour"] = r["n_fa_strict"] / h
    o["fa_unknown_only_per_hour"] = r["n_fa_unknown_only"] / h
    o["fa_mixed_per_hour"] = r["n_fa_mixed"] / h
    o["alerts_per_hour"] = r["n_positive"] / h
    o["candidates_per_hour"] = r["n_candidates"] / h
    o["precision"] = r["n_tp_decisions"] / max(r["n_positive"], 1)
    o["mean_wait_pos_s"] = r["wait_sum_pos"] / max(r["n_positive"], 1)
    return o


def select(grid, rule):
    """grid: list of (params, val_metrics). Returns (params, val_metrics, note, feasible)."""
    if rule.startswith("fa"):
        b = float(rule[2:])
        ok = [g for g in grid if g[1]["fa_per_hour"] <= b]
        if ok:
            best = max(ok, key=lambda g: (g[1]["recall_det_15m"], g[1]["recall_det_inf"], -g[1]["fa_per_hour"]))
            return best[0], best[1], f"fa<={b}/h", True
        best = min(grid, key=lambda g: (g[1]["fa_per_hour"], -g[1]["recall_det_15m"]))
        return best[0], best[1], f"INFEASIBLE fa<={b}/h -> min-FA fallback", False
    key = "recall_det_inf" if rule == "rec80" else "recall_det_15m"
    ok = [g for g in grid if g[1][key] >= 0.8]
    if ok:
        best = min(ok, key=lambda g: (g[1]["fa_per_hour"], -g[1]["recall_det_15m"]))
        return best[0], best[1], f"{key}>=0.8", True
    best = max(grid, key=lambda g: (g[1][key], -g[1]["fa_per_hour"]))
    return best[0], best[1], f"INFEASIBLE {key}>=0.8 -> max-recall fallback", False


def pool(rows):
    """Sum count dicts and finalize."""
    keys = [k for k in rows[0] if isinstance(rows[0][k], (int, float)) and not k.startswith(("recall", "fa_per",
            "fa_strict_per", "alerts_per", "candidates_per", "precision", "mean_wait", "fa_unknown_only_per", "fa_mixed_per"))]
    s = {k: sum(r[k] for r in rows) for k in keys}
    return finalize(s)
