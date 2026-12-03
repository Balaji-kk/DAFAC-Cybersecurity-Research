"""Experiment runner for E0-E8.

  python -I src/run_experiments.py <root> train            # fit models for all folds (aug + clean regimes)
  python -I src/run_experiments.py <root> run E0           # one experiment family (or 'all')
Each (condition, fold) job writes results/jobs/<cond>_f<fold>.json, configs/<cond>_f<fold>.json and
results/masks/<cond>_f<fold>.npz (loss/outage masks). Jobs are skipped if their result already exists.
"""
import copy
import json
import os
import pickle
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
import xgboost  # noqa: E402

from engine import COOLDOWN, HIST, QPCT, QWIN, TIMER, Policy, Stream, candidate_truth, simulate  # noqa: E402
from evaluate import auprc, finalize, score_counts, select, sweep  # noqa: E402
from replay import SOURCE_ORDER, outage, replay, source_means  # noqa: E402
from train import folds, train_fold  # noqa: E402

SEEDS = [42, 123, 456, 789, 2026]
DEFAULT_BUDGET = 900
LOW_GRID = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5]
HIGH_GRID = [0.6, 0.9]
MAIN = ["immediate", "freshness_immediate", "fixed_wait", "lateness_only", "dafac"]
LR = ["immediate_lr", "dafac_lr"]
POLICIES = {  # name -> (kind, model_key, wait)
    "immediate": ("immediate", "xgb_base", None),
    "freshness_immediate": ("immediate", "xgb_fresh", None),
    "fixed_wait": ("fixed_wait", "xgb_fresh", None),
    "lateness_only": ("adaptive", "xgb_fresh", "pooled"),
    "dafac": ("adaptive", "xgb_fresh", "dafac"),
    "immediate_lr": ("immediate", "lr_base", None),
    "dafac_lr": ("adaptive", "lr_fresh", "dafac"),
    "dafac_no_fresh": ("adaptive", "xgb_base", "dafac"),
    "dafac_no_adaptive": ("adaptive", "xgb_fresh", "budget"),
    "dafac_pooled_q": ("adaptive", "xgb_fresh", "pooled_missing"),
}

_G = {}


def G(root):
    if not _G:
        r = Path(root)
        _G["alerts"] = pd.read_parquet(r / "data/normalized/alerts.parquet")
        lab = pd.read_parquet(r / "data/normalized/labels.parquet")
        _G["labels"] = lab.set_index("alert_id")
        st = pd.read_parquet(r / "data/normalized/stages.parquet")
        st["code"] = np.arange(len(st))
        st = st.rename(columns={"detectable_by_event_labels": "detectable"})
        _G["stages"] = st
        _G["codes"] = dict(zip(st.stage_id, st.code))
        d = pd.read_csv(r / "results/scenario_durations.csv")
        _G["hours"] = dict(zip(d.scenario, d.monitored_hours))
        main = st[~st.attack.isin(["service_stop", "dnsteal"])]
        _G["outage_windows"] = {sc: (g.onset.min() - 1800.0, g.end.max()) for sc, g in main.groupby("scenario")}
        _G["models"] = {}
    return _G


def conditions(exp):
    C = []
    def add(cid, **kw):
        base = dict(id=cid, exp=cid.split("_")[0], seed=0, delay=0.0, loss=0.0, dist="exponential",
                    outage_source=None, budget=DEFAULT_BUDGET, regime="aug", policies=MAIN, trace=False, folds=None)
        base.update(kw)
        C.append(base)
    if exp in ("E0", "all"):
        add("E0", policies=MAIN + LR, trace=True, folds=[0])
    if exp in ("E1", "all"):
        add("E1", policies=MAIN + LR, trace=True)
    for s in SEEDS:
        if exp in ("E2", "all"):
            for m in (1, 5, 15, 30, 60):
                add(f"E2_m{m}_s{s}", seed=s, delay=source_means(m))
        if exp in ("E3", "all"):
            for l in (0.05, 0.10, 0.20, 0.30):
                add(f"E3_l{int(round(l * 100))}_s{s}", seed=s, loss=l)
        if exp in ("E4", "all"):
            for src in SOURCE_ORDER:
                add(f"E4_{src}_s{s}", seed=s, outage_source=src)
        if exp in ("E5", "all"):
            add(f"E5_s{s}", seed=s, delay=source_means(15), loss=0.10, policies=MAIN + LR, trace=(s == 42))
        if exp in ("E6", "all"):
            for b in (5, 30):
                add(f"E6_b{b}_s{s}", seed=s, delay=source_means(15), loss=0.10, budget=b * 60,
                    policies=["fixed_wait", "lateness_only", "dafac"])
        if exp in ("E7", "all"):
            add(f"E7_s{s}", seed=s, delay=source_means(15), loss=0.10,
                policies=["dafac_no_fresh", "dafac_no_adaptive", "dafac_pooled_q"])
        if exp in ("E8", "all"):
            add(f"E8_equal_s{s}", seed=s, delay={k: 900.0 for k in SOURCE_ORDER}, loss=0.10)
            add(f"E8_burst_s{s}", seed=s, delay=source_means(15), loss=0.10, dist="burst")
            add(f"E8_cleantrain_s{s}", seed=s, delay=source_means(15), loss=0.10, regime="clean")
    return C


def load_bundle(root, fold, regime):
    g = G(root)
    k = (fold, regime)
    if k not in g["models"]:
        b = pickle.load(open(Path(root) / f"results/models/fold{fold}_{regime}.pkl", "rb"))
        for m in b["models"].values():
            if m.family == "xgb":
                m.est.get_booster().set_param({"nthread": 1})
        g["models"][k] = b
    return g["models"][k]


def make_stream(root, sc, cond, bundle):
    g = G(root)
    ev = g["alerts"][g["alerts"].scenario == sc]
    t0 = None
    if cond["outage_source"]:
        ev, t0s = outage(ev, cond["outage_source"], cond["seed"], g["outage_windows"])
        t0 = t0s[sc]
    rep = replay(ev, mean_delay=cond["delay"], loss=cond["loss"], seed=cond["seed"], delay_dist=cond["dist"])
    st = Stream(rep)
    st.set_risk(bundle["risk_map"], bundle["prior"])
    st.attach_labels(g["labels"], g["codes"])
    all_ids = g["alerts"].alert_id[g["alerts"].scenario == sc].to_numpy()
    kept = pd.Series(all_ids).isin(set(rep.alert_id)).to_numpy()
    dq = {s: [float(x) for x in np.quantile(rep.delay[rep.source == s], [0.5, 0.9, 0.99])] if (rep.source == s).any()
          else None for s in SOURCE_ORDER}
    return st, {"outage_t0": t0, "kept_mask": np.packbits(kept), "n_kept": int(kept.sum()),
                "n_total": int(len(kept)), "delay_q50_q90_q99": dq}


def stage_tab(sc):
    st = G(None)["stages"] if _G else None
    return st[st.scenario == sc][["code", "first_positive_time", "detectable", "stage_id", "attack"]]


def run_policy(name, cond, models, sv, stv, tv, stt, hours_v, hours_t):
    kind, mkey, wait = POLICIES[name]
    model = models[mkey]
    B = cond["budget"]
    pol = Policy(name, kind, mkey, budget=B, wait=wait or "dafac", low=0.0, high=1.01)
    res = {}
    if kind in ("immediate", "fixed_wait"):
        cv = simulate(sv, pol, model)
        trv = candidate_truth(sv, cv)
        ths = np.unique(np.concatenate([np.linspace(0, 1, 101), np.quantile(cv["score"], np.linspace(0, 1, 201))
                                        if len(cv["score"]) else []]))
        grid = [({"low": float(t)}, m) for t, m in sweep(cv, trv, stv, hours_v, ths)]
        ct = simulate(stt, pol, model)
        trt = candidate_truth(stt, ct)
        for rule in ("fa1", "rec80"):
            prm, vm, note = select(grid, rule)
            pos = ct["score"] >= prm["low"]
            tm = finalize(score_counts(ct, trt, pos, tt_stage(stt), hours_t))
            c2 = dict(ct)
            c2["positive"] = pos
            res[rule] = {"params": prm, "val": vm, "test": tm, "note": note, "cand": c2, "truth": trt}
    else:
        grid = []
        for lo in LOW_GRID:
            for hi in HIGH_GRID:
                if hi <= lo:
                    continue
                p = Policy(name, kind, mkey, budget=B, wait=wait, low=lo, high=hi)
                cv = simulate(sv, p, model)
                grid.append(({"low": lo, "high": hi}, finalize(score_counts(cv, candidate_truth(sv, cv), cv["positive"],
                                                                           stv, hours_v))))
        cache = {}
        for rule in ("fa1", "rec80"):
            prm, vm, note = select(grid, rule)
            key = (prm["low"], prm["high"])
            if key not in cache:
                p = Policy(name, kind, mkey, budget=B, wait=wait, low=prm["low"], high=prm["high"])
                ct = simulate(stt, p, model)
                cache[key] = (ct, candidate_truth(stt, ct))
            ct, trt = cache[key]
            tm = finalize(score_counts(ct, trt, ct["positive"], tt_stage(stt), hours_t))
            res[rule] = {"params": prm, "val": vm, "test": tm, "note": note, "cand": ct, "truth": trt}
    return res


def tt_stage(stream):
    return stage_tab(stream.scenario)


def trace_frame(stream, cand, truth, policy, rule, model_version, cond):
    has_pos, all_neg, stg = truth
    ids = stream.rep.alert_id.to_numpy()
    srcs = stream.rep.source.to_numpy()
    rows = []
    for k in range(len(cand["start"])):
        e = stream.entities[cand["entity"][k]]
        r = e.rows[cand["ev_lo"][k]:cand["ev_hi"][k]]
        rows.append({
            "candidate_id": f"{cond['id']}:{stream.scenario}:{policy}:{rule}:{k}", "scenario": stream.scenario,
            "entity": cand["entity"][k], "sources": ",".join(sorted(set(srcs[r]))),
            "start": int(cand["start"][k]), "decision_time": int(cand["decision_time"][k]),
            "score": float(cand["score"][k]), "positive": bool(cand["positive"][k]), "reason": cand["reason"][k],
            "n_evidence": int(len(r)), "evidence_ids": ",".join(ids[r[:25]]) + ("" if len(r) <= 25 else f",...(+{len(r) - 25})"),
            "model_version": model_version, "policy": policy, "operating_point": rule,
            "waited_on_inferred_silence": bool(cand["waited_on_silence"][k]),
            "source_silence_is_inferred": True, "n_missing_sources": int(cand["n_missing"][k]),
            "eval_has_known_positive": bool(has_pos[k]), "eval_stage_codes": ",".join(map(str, stg[k])),
        })
    return pd.DataFrame(rows)


def run_job(root, cond, fold):
    t_start = time.time()
    g = G(root)
    out_p = Path(root) / f"results/jobs/{cond['id']}_f{fold}.json"
    if out_p.exists():
        return str(out_p), 0.0
    f = folds()[fold]
    bundle = load_bundle(root, fold, cond["regime"])
    sv, infov = make_stream(root, f["val"], cond, bundle)
    stt, infot = make_stream(root, f["test"], cond, bundle)
    Xv, yv, _ = sv.snapshots()
    Xt, yt, mt = stt.snapshots()
    models = {}
    au = {}
    for k, m in bundle["models"].items():
        mc = copy.copy(m).calibrate(Xv, yv)
        models[k] = mc
        pt = mc(Xt)
        au[f"auprc_{k}"] = auprc(yt, pt)
        au[f"auprc_{k}_offset0"] = auprc(yt[mt[:, 1] == 0], pt[mt[:, 1] == 0])
        au[f"auprc_{k}_offset900"] = auprc(yt[mt[:, 1] == 900], pt[mt[:, 1] == 900])
    au["snapshot_pos_rate_test"] = float(yt.mean())
    au["n_snapshots_test"] = int(len(yt))
    hours_v, hours_t = g["hours"][f["val"]], g["hours"][f["test"]]
    stv = stage_tab(f["val"])
    rows, traces = [], []
    for pname in cond["policies"]:
        res = run_policy(pname, cond, models, sv, stv, None, stt, hours_v, hours_t)
        mkey = POLICIES[pname][1]
        for rule, r in res.items():
            rows.append({"cond": cond["id"], "exp": cond["exp"], "seed": cond["seed"], "fold": fold,
                         "test": f["test"], "val": f["val"], "policy": pname, "op": rule, "params": r["params"],
                         "selection_note": r["note"], "model": models[mkey].version,
                         "model_hparams": models[mkey].params,
                         **{f"test_{k}": v for k, v in r["test"].items()},
                         **{f"val_{k}": v for k, v in r["val"].items() if k.startswith(("recall", "fa_per"))}})
            if cond["trace"]:
                traces.append(trace_frame(stt, r["cand"], r["truth"], pname, rule, models[mkey].version, cond))
    if traces:
        tp = Path(root) / f"results/traces/{cond['id']}_f{fold}.parquet"
        tp.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(traces, ignore_index=True).to_parquet(tp, index=False)
    mp = Path(root) / f"results/masks/{cond['id']}_f{fold}.npz"
    mp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(mp, val_kept=infov["kept_mask"], test_kept=infot["kept_mask"])
    cfg = {
        "cond": {k: v for k, v in cond.items()}, "fold": f, "software": {
            "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "platform": platform.platform()},
        "settings": {"history_s": HIST, "timer_s": TIMER, "cooldown_s": COOLDOWN, "q_window": QWIN, "q_pct": QPCT,
                     "budget_s": cond["budget"], "low_grid": LOW_GRID, "high_grid": HIGH_GRID,
                     "tie_rule": "arrivals first, timers second (same-second evaluations coincide)"},
        "source_means_s": cond["delay"], "loss": cond["loss"], "delay_dist": cond["dist"],
        "outage": {"source": cond["outage_source"], "t0_val": infov["outage_t0"], "t0_test": infot["outage_t0"],
                   "duration_s": 1800},
        "kept": {"val": [infov["n_kept"], infov["n_total"]], "test": [infot["n_kept"], infot["n_total"]],
                 "mask_file": str(mp.relative_to(root))},
        "delay_quantiles_test": infot["delay_q50_q90_q99"],
        "selected": [{"policy": r["policy"], "op": r["op"], "params": r["params"], "note": r["selection_note"],
                      "model": r["model"], "hparams": r["model_hparams"]} for r in rows],
        "seconds": time.time() - t_start,
    }
    cp = Path(root) / f"configs/{cond['id']}_f{fold}.json"
    json.dump(cfg, open(cp, "w"), indent=1, default=str)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"rows": rows, "auprc": {"cond": cond["id"], "exp": cond["exp"], "seed": cond["seed"], "fold": fold,
                                       "test": f["test"], **au},
               "delay_quantiles_test": infot["delay_q50_q90_q99"]}, open(out_p, "w"), default=str)
    return str(out_p), time.time() - t_start


def _job(args):
    return run_job(*args)


def main():
    root, cmd = sys.argv[1], sys.argv[2]
    g = G(root)
    if cmd == "train":
        regimes = sys.argv[3].split(",") if len(sys.argv) > 3 else ["aug", "clean"]
        fl = [int(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else range(8)
        jobs = [(f, r) for r in regimes for f in fl]
        with ProcessPoolExecutor(max_workers=min(8, len(jobs))) as ex:
            futs = [ex.submit(_train, root, folds()[f], r) for f, r in jobs]
            rows = [x.result() for x in futs]
        p = Path(root) / "results/model_selection.csv"
        old = pd.read_csv(p) if p.exists() else pd.DataFrame()
        new = pd.DataFrame(rows)
        allm = pd.concat([old, new]).drop_duplicates(["fold", "regime"], keep="last") if len(old) else new
        allm.sort_values(["regime", "fold"]).to_csv(p, index=False)
        print(new.to_string())
        return
    if cmd == "run":
        exp = sys.argv[3]
        workers = int(sys.argv[4]) if len(sys.argv) > 4 else 12
        jobs = []
        for c in conditions(exp):
            for fo in (c["folds"] if c["folds"] is not None else range(8)):
                if not (Path(root) / f"results/jobs/{c['id']}_f{fo}.json").exists():
                    jobs.append((root, c, fo))
        print(f"{len(jobs)} jobs", flush=True)
        t0 = time.time()
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_job, j) for j in jobs]
            for fu in as_completed(futs):
                p, s = fu.result()
                done += 1
                if done % 10 == 0 or done == len(jobs):
                    print(f"[{done}/{len(jobs)}] {time.time() - t0:.0f}s last={Path(p).name} {s:.0f}s", flush=True)


def _train(root, f, regime):
    g = G(root)
    return train_fold(root, f, regime, g["alerts"], g["labels"], g["codes"])


if __name__ == "__main__":
    main()
