"""V3 evaluation additions: novelty-skip audit and V3 validation selection with the specified tie-breaks.
Metric definitions are unchanged from evaluate2 (imported)."""
import numpy as np

from evaluate2 import DEADLINES, FA_BUDGETS, finalize, score  # noqa: F401

RULES3 = [f"fa{b}" for b in FA_BUDGETS] + ["rec80", "rec80_15m"]
PRIMARY = "fa1.0"


def novel_skip_stats(stream, cand, reopen):
    """Arrivals that the novelty gate skipped (after a NEGATIVE decision, before the next novel start).
    Diagnostic only (labels used here are never policy inputs)."""
    out = {"novel_skipped_arrivals": 0, "novel_skipped_seconds": 0, "novel_skipped_known_positive": 0,
           "novel_skipped_mapped_positive": 0}
    if reopen != "novel" or len(cand["start"]) == 0:
        return out
    ent = np.asarray(cand["entity"]).astype(str)
    for name in np.unique(ent):
        idx = np.nonzero(ent == name)[0]
        idx = idx[np.argsort(cand["start"][idx], kind="stable")]
        e = stream.entities[name]
        n = len(e.at)
        for j, k in enumerate(idx):
            if cand["positive"][k]:
                continue
            a = int(np.searchsorted(e.at, cand["decision_time"][k], "right"))
            b = int(cand["ev_lo"][idx[j + 1]]) if j + 1 < len(idx) else n
            if b > a:
                out["novel_skipped_arrivals"] += b - a
                out["novel_skipped_seconds"] += int(len(np.unique(e.at[a:b])))
                if e.pos is not None:
                    out["novel_skipped_known_positive"] += int(e.pos[a:b].sum())
                    out["novel_skipped_mapped_positive"] += int((e.stage[a:b] >= 0).sum())
    return out


def select3(grid, rule):
    """grid: list of (params, val_metrics, complexity) in deterministic order. Validation metrics only.
    Tie-break: higher val recall@15m, higher eventual recall, lower FA/h, simpler/shorter wait, grid order."""
    order = {id(g): i for i, g in enumerate(grid)}

    def tb(g):
        m = g[1]
        return (-m["recall_det_15m"], -m["recall_det_inf"], m["fa_per_hour"], g[2], order[id(g)])

    if rule.startswith("fa"):
        b = float(rule[2:])
        ok = [g for g in grid if g[1]["fa_per_hour"] <= b]
        if ok:
            best = min(ok, key=tb)
            return best, f"fa<={b}/h", True
        best = min(grid, key=lambda g: (g[1]["fa_per_hour"], -g[1]["recall_det_15m"], g[2], order[id(g)]))
        return best, f"INFEASIBLE fa<={b}/h -> min-FA fallback", False
    key = "recall_det_inf" if rule == "rec80" else "recall_det_15m"
    ok = [g for g in grid if g[1][key] >= 0.8]
    if ok:
        best = min(ok, key=lambda g: (g[1]["fa_per_hour"], -g[1]["recall_det_15m"], -g[1]["recall_det_inf"], g[2], order[id(g)]))
        return best, f"{key}>=0.8", True
    best = min(grid, key=lambda g: (-g[1][key], g[1]["fa_per_hour"], g[2], order[id(g)]))
    return best, f"INFEASIBLE {key}>=0.8 -> max-recall fallback", False
