"""v2 experiment runner (E9a-E13). Fresh output root; never reuses archived v1 artifacts.

  python -I src/run2.py <root> train <plan>        # plan: core | nested
  python -I src/run2.py <root> run <EXP|all> [workers]
  python -I src/run2.py <root> smoke               # small subset (validation-only parameter choices)
Each job writes results/jobs/<id>_f<k>.json, results/grids/<id>_f<k>.parquet (validation + descriptive test
grids), results/stages/<id>_f<k>.parquet, results/traces/<id>_f<k>.parquet (if traced),
results/masks/<id>_f<k>.npz and configs/<id>_f<k>.json (code hash, data checksums, versions, settings).
"""
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine2 import COOLDOWN, HIST, QPCT, QWIN, REASONS, TIMER, CandidateCache, Stream  # noqa: E402
from evaluate2 import RULES, finalize, score, select  # noqa: E402
from replay import SOURCE_ORDER, outage, replay, source_means  # noqa: E402
from train2 import Model, auprc, folds, load_bundle, train_bundle  # noqa: E402

SEEDS = [42, 123, 456, 789, 2026]
NEW_SEEDS = [9001, 9002, 9003]  # predeclared sensitivity seeds (not independent confirmation)
LOW = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5]
HIGH = [0.6, 0.9]
NEVER = 1.01
POL = {
    "immediate": ("immediate", "xgb_base", None), "freshness_immediate": ("immediate", "xgb_fresh", None),
    "fixed_wait": ("fixed_wait", "xgb_fresh", None), "lateness_only": ("adaptive", "xgb_fresh", "w_pooled"),
    "dafac": ("adaptive", "xgb_fresh", "w_dafac"), "dafac_ev": ("evidence", "xgb_fresh", "w_dafac"),
    "immediate_lr": ("immediate", "lr_base", None), "dafac_lr": ("adaptive", "lr_fresh", "w_dafac"),
    "dafac_no_fresh": ("adaptive", "xgb_base", "w_dafac"), "dafac_no_adaptive": ("adaptive", "xgb_fresh", "budget"),
    "dafac_pooled_q": ("adaptive", "xgb_fresh", "w_pooled_missing"),
    "dafac_ev_no_fresh": ("evidence", "xgb_base", "w_dafac"), "dafac_ev_pooled": ("evidence", "xgb_fresh", "w_pooled_missing"),
    "immediate_acc": ("immediate", "xgb_acc", None), "fixed_wait_acc": ("fixed_wait", "xgb_acc", None),
    "dafac_acc": ("adaptive", "xgb_acc", "w_dafac"), "dafac_ev_acc": ("evidence", "xgb_acc", "w_dafac"),
}
MAIN = ["immediate", "freshness_immediate", "fixed_wait", "lateness_only", "dafac"]
LRP = ["immediate_lr", "dafac_lr"]
EV = ["dafac_ev", "dafac_ev_no_fresh", "dafac_ev_pooled"]
ABL = ["dafac_no_fresh", "dafac_no_adaptive", "dafac_pooled_q"]
ACC = ["immediate_acc", "fixed_wait_acc", "dafac_acc", "dafac_ev_acc"]

_G = {}


def G(root):
    if not _G:
        r = Path(root)
        _G["alerts"] = pd.read_parquet(r / "data/normalized/alerts.parquet")
        _G["labels"] = pd.read_parquet(r / "data/normalized/labels.parquet").set_index("alert_id")
        st = pd.read_parquet(r / "data/normalized/stages.parquet")
        st["code"] = np.arange(len(st))
        st = st.rename(columns={"detectable_by_event_labels": "detectable"})
        _G["stages"] = st
        _G["codes"] = dict(zip(st.stage_id, st.code))
        d = pd.read_csv(r / "results/scenario_durations.csv")
        _G["hours"] = dict(zip(d.scenario, d.monitored_hours))
        main = st[~st.attack.isin(["service_stop", "dnsteal"])]
        _G["win_targeted"] = {sc: (g.onset.min() - 1800.0, g.end.max()) for sc, g in main.groupby("scenario")}
        _G["win_random"] = {sc: (float(lo), float(hi) - 1800.0) for sc, lo, hi in zip(d.scenario, d["min"], d["max"])}
        _G["bundles"] = {}
        h = hashlib.sha256()
        for p in sorted((r / "src").glob("*.py")):
            h.update(p.read_bytes())
        _G["code_hash"] = h.hexdigest()
        _G["data_sha"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((r / "data/normalized").glob("*.parquet"))}
    return _G


# ============================================================================ registry
def C(cid, **kw):
    base = dict(id=cid, exp=cid.split("_")[0], seed=0, delay=0.0, loss=0.0, dist="exponential", outage=None,
                budget=900, regime="aug", feat="exact", deadline_mode="exact", cooldown_mode="positive",
                cooldown=COOLDOWN, reopen="any", calib="single", policies=MAIN + LRP + ["dafac_ev"], trace=False,
                folds=list(range(8)))
    base.update(kw)
    return base


def E5(**kw):
    return dict(delay=source_means(15), loss=0.10, **kw)


def conditions(exp):
    out = []
    want = lambda e: exp in (e, "all")  # noqa: E731
    pol9 = MAIN + LRP
    if want("E9a"):  # lifecycle only: positive-only cooldown vs archived lifecycle, v1 features/deadline
        for cm in ("all", "positive"):
            out.append(C(f"E9a_{cm}_clean", feat="stale", deadline_mode="tick", cooldown_mode=cm, policies=pol9,
                         trace=(cm == "positive")))
            for s in SEEDS:
                out.append(C(f"E9a_{cm}_E5_s{s}", feat="stale", deadline_mode="tick", cooldown_mode=cm, policies=pol9,
                             seed=s, **E5()))
    if want("E9b"):  # incremental: + exact deadline (v1 features), then + exact history (refit)
        for tag, feat in (("dl", "stale"), ("dlhist", "exact")):
            out.append(C(f"E9b_{tag}_clean", feat=feat, policies=pol9, trace=(tag == "dlhist")))
            for s in SEEDS:
                out.append(C(f"E9b_{tag}_E5_s{s}", feat=feat, policies=pol9, seed=s, **E5()))
    if want("E10"):
        out.append(C("E10_clean", policies=MAIN + EV, trace=True))
        for s in SEEDS:
            out.append(C(f"E10_E5_s{s}", policies=MAIN + EV, seed=s, trace=(s == 42), **E5()))
    if want("E11"):
        for tag, kw in (("acc", {}), ("cd60", {"cooldown": 60}), ("cd60acc", {"cooldown": 60}),
                        ("novel", {"reopen": "novel"})):
            pols = (ACC + ["immediate", "fixed_wait", "dafac", "dafac_ev"]) if "acc" in tag else ["immediate", "fixed_wait", "dafac", "dafac_ev", "freshness_immediate", "lateness_only"]
            for s in SEEDS:
                out.append(C(f"E11_{tag}_E5_s{s}", policies=pols, seed=s, **kw, **E5()))
    if want("E12"):
        for tag, kw in (("nested", {"calib": "nested"}), ("xunk", {"regime": "aug_xunk"})):
            out.append(C(f"E12_{tag}_clean", policies=MAIN + ["dafac_ev"], **kw))
            for s in SEEDS:
                out.append(C(f"E12_{tag}_E5_s{s}", policies=MAIN + ["dafac_ev"], seed=s, **kw, **E5()))
    if want("E13"):  # frozen corrected pipeline (= E10 configuration), robustness
        P = MAIN + ["dafac_ev"]
        for s in SEEDS:
            for m in (1, 5, 15, 30, 60):
                out.append(C(f"E13_delay_m{m}_s{s}", policies=P, seed=s, delay=source_means(m)))
            for l in (5, 10, 20, 30):
                out.append(C(f"E13_loss_l{l}_s{s}", policies=P, seed=s, loss=l / 100))
            for src in SOURCE_ORDER:
                out.append(C(f"E13_outrand_{src}_s{s}", policies=P, seed=s, outage=(src, "random")))
                out.append(C(f"E13_outtarg_{src}_s{s}", policies=P, seed=s, outage=(src, "targeted")))
            for b in (5, 30):
                out.append(C(f"E13_budget{b}_s{s}", policies=["fixed_wait", "lateness_only", "dafac", "dafac_ev"],
                             seed=s, budget=b * 60, **E5()))
            out.append(C(f"E13_ablation_s{s}", policies=ABL + ["dafac_ev_no_fresh", "dafac_ev_pooled"], seed=s, **E5()))
            out.append(C(f"E13_equal_s{s}", policies=P, seed=s, delay={k: 900.0 for k in SOURCE_ORDER}, loss=0.10))
            out.append(C(f"E13_burst_s{s}", policies=P, seed=s, dist="burst", **E5()))
            out.append(C(f"E13_cleantrain_s{s}", policies=P, seed=s, regime="clean", **E5()))
        for s in NEW_SEEDS:
            out.append(C(f"E13_E5new_s{s}", policies=P, seed=s, **E5()))
    return out


# ============================================================================ models
def model_tag(cond, fold, inner=None):
    base = f"{cond['feat']}_{cond['regime']}_f{fold}"
    return base + (f"_in{inner}" if inner else "")


def get_bundle(root, tag):
    g = G(root)
    if tag not in g["bundles"]:
        g["bundles"][tag] = load_bundle(root, tag)
    return g["bundles"][tag]


def train_plan(plan):
    jobs = []
    for f in folds():
        k = f["fold"]
        if plan == "core":
            jobs += [(f"stale_aug_f{k}", f["fit"], f["val"], "aug", "stale", ("base", "fresh")),
                     (f"exact_aug_f{k}", f["fit"], f["val"], "aug", "exact", ("base", "fresh", "acc")),
                     (f"exact_clean_f{k}", f["fit"], f["val"], "clean", "exact", ("base", "fresh")),
                     (f"exact_aug_xunk_f{k}", f["fit"], f["val"], "aug_xunk", "exact", ("base", "fresh"))]
        if plan == "nested":
            seven = f["fit"] + [f["val"]]
            for v in seven:
                fit6 = [s for s in seven if s != v]
                jobs.append((f"exact_aug_f{k}_in{v}", fit6, v, "aug", "exact", ("base", "fresh")))
            jobs.append((f"exact_aug_f{k}_in_all7", seven, f["val"], "aug", "exact", ("base", "fresh")))
    return jobs


def _train(root, job):
    g = G(root)
    tag, fit, val, regime, hm, fsets = job
    return train_bundle(root, tag, fit, val, regime, hm, g["alerts"], g["labels"], g["codes"], fsets)


# ============================================================================ job
def stage_tab(sc):
    st = _G["stages"]
    return st[st.scenario == sc][["code", "first_positive_time", "onset", "detectable", "stage_id", "attack"]]


def make_stream(root, sc, cond, bundle):
    g = G(root)
    ev = g["alerts"][g["alerts"].scenario == sc]
    t0 = None
    if cond["outage"]:
        src, mode = cond["outage"]
        ev, t0s = outage(ev, src, cond["seed"], g["win_targeted"] if mode == "targeted" else g["win_random"])
        t0 = t0s[sc]
    rep = replay(ev, mean_delay=cond["delay"], loss=cond["loss"], seed=cond["seed"], delay_dist=cond["dist"])
    st = Stream(rep, hist_mode=cond["feat"])
    st.set_risk(bundle["risk_map"], bundle["prior"])
    st.attach_labels(g["labels"], g["codes"])
    all_ids = g["alerts"].alert_id[g["alerts"].scenario == sc].to_numpy()
    kept = pd.Series(all_ids).isin(set(rep.alert_id)).to_numpy()
    dq = {s: [float(x) for x in np.quantile(rep.delay[rep.source == s], [0.5, 0.9, 0.99])] if (rep.source == s).any()
          else None for s in SOURCE_ORDER}
    orig_end = float(g["alerts"].event_time[g["alerts"].scenario == sc].max())
    return st, {"outage_t0": t0, "kept": np.packbits(kept), "n_kept": int(kept.sum()), "n_total": int(len(kept)),
                "delay_q": dq, "obs_end": st.obs_end, "obs_extension_s": float(st.obs_end - orig_end)}


def param_grid(kind, val_scores):
    if kind in ("immediate", "fixed_wait"):
        q = np.quantile(val_scores, np.linspace(0.5, 0.9999, 30)) if len(val_scores) else []
        th = np.unique(np.round(np.concatenate([q, np.linspace(0.02, 0.98, 13)]), 6))
        return [{"low": float(t)} for t in th] + [{"low": NEVER}]
    g = []
    for lo in LOW:
        for hi in HIGH:
            if hi <= lo:
                continue
            if kind == "evidence":
                for fl in (0.0, 0.5):
                    g.append({"low": lo, "high": hi, "floor": round(fl * lo, 4)})
            else:
                g.append({"low": lo, "high": hi})
    g.append({"low": NEVER, "high": NEVER, **({"floor": NEVER} if kind == "evidence" else {})})
    return g


def build_caches(stream, models, cond, policies):
    by_model = {}
    for p in policies:
        kind, mk, w = POL[p]
        d = by_model.setdefault(mk, {"first": False, "end": False, "waits": set(), "minp": 1.0})
        if kind == "fixed_wait":
            d["end"] = True
        else:
            d["first"] = True
        if kind in ("adaptive", "evidence"):
            d["waits"].add(w)
            d["minp"] = min(d["minp"], 0.0 if kind == "evidence" else min(LOW))
    caches = {}
    for mk, d in by_model.items():
        caches[mk] = CandidateCache(stream, models[mk], cond["budget"], cond["deadline_mode"], need_first=d["first"],
                                    need_end=d["end"], traj_waits=tuple(sorted(d["waits"])), max_high=max(HIGH),
                                    min_wait_p=d["minp"])
    return caches


def run_params(cache, kind, prm, wait, cond):
    kw = dict(low=prm["low"], high=prm.get("high", NEVER), floor=prm.get("floor", 0.0))
    if kind in ("adaptive", "evidence"):
        kw["wait"] = wait
    return cache.run(kind, cooldown=cond["cooldown"], cooldown_mode=cond["cooldown_mode"], reopen=cond["reopen"], **kw)


def evaluate_policy(pname, cond, val_sets, test_set):
    """val_sets: list of (stream, caches, stage_tab, hours) (1 for single, 7 for nested)."""
    kind, mk, wait = POL[pname]
    vs0 = val_sets[0][1][mk]
    vscores = np.concatenate([d["pend" if kind == "fixed_wait" else "p0"] for vs in val_sets
                              for d in vs[1][mk].data.values()])
    grid = param_grid(kind, vscores)
    vgrid, tgrid = [], []
    budget = None if kind == "immediate" else cond["budget"]
    tst, tcaches, ttab, thours = test_set
    for prm in grid:
        vr = []
        for st, caches, tab, hrs in val_sets:
            c = run_params(caches[mk], kind, prm, wait, cond)
            vr.append(score(st, c, tab, hrs, budget)[0])
        vm = finalize({k: sum(r[k] for r in vr) for k in vr[0]})
        vgrid.append((prm, vm))
        c = run_params(tcaches[mk], kind, prm, wait, cond)
        tr, srows = score(tst, c, ttab, thours, budget, cond["cooldown_mode"], cond["reopen"])
        tgrid.append((prm, finalize(tr), c, srows))
    sel = {}
    for rule in RULES:
        prm, vm, note, feas = select(vgrid, rule)
        i = next(j for j, g in enumerate(vgrid) if g[0] == prm)
        sel[rule] = {"params": prm, "val": vm, "test": tgrid[i][1], "note": note, "feasible": feas,
                     "cand": tgrid[i][2], "stages": tgrid[i][3]}
    return sel, vgrid, [(g[0], g[1]) for g in tgrid]


def calibrated(bundle, X, y):
    out = {}
    for k, m in bundle["models"].items():
        mm = Model.from_json(m.to_json())
        mm.fit_platt(mm.raw(X), y)
        out[k] = mm
    return out


def run_job(root, cond, fold):
    t0 = time.time()
    g = G(root)
    out_p = Path(root) / f"results/jobs/{cond['id']}_f{fold}.json"
    if out_p.exists():
        return str(out_p), 0.0
    f = folds()[fold]
    need = {POL[p][1] for p in cond["policies"]}
    if cond["calib"] == "nested":
        seven = f["fit"] + [f["val"]]
        final = get_bundle(root, f"exact_aug_f{fold}_in_all7")
        oof = []  # (scenario, inner bundle, stream)
        Xs, ys, raws = [], [], {k: [] for k in need}
        for v in seven:
            b = get_bundle(root, f"exact_aug_f{fold}_in{v}")
            st, _ = make_stream(root, v, cond, b)
            X, y, _, _ = st.snapshots()
            for k in need:
                raws[k].append(b["models"][k].raw(X))
            ys.append(y)
            oof.append((v, b, st))
        y = np.concatenate(ys)
        platt = {}
        for k in need:
            m = Model.from_json(final["models"][k].to_json()).fit_platt(np.concatenate(raws[k]), y)
            platt[k] = m.platt
        val_sets = []
        for v, b, st in oof:
            ms = {}
            for k in need:
                m = Model.from_json(b["models"][k].to_json())
                m.platt = platt[k]
                ms[k] = m
            val_sets.append((st, build_caches(st, ms, cond, cond["policies"]), stage_tab(v), g["hours"][v]))
        tb = final
        tmodels = {}
        for k in need:
            m = Model.from_json(final["models"][k].to_json())
            m.platt = platt[k]
            tmodels[k] = m
        stt, infot = make_stream(root, f["test"], cond, tb)
        infov = {"kept": np.zeros(0, np.uint8), "outage_t0": None, "n_kept": None, "n_total": None, "obs_extension_s": None}
        versions = {k: tmodels[k].version for k in need}
    else:
        b = get_bundle(root, model_tag(cond, fold))
        sv, infov = make_stream(root, f["val"], cond, b)
        Xv, yv, _, _ = sv.snapshots()
        vmodels = {k: v for k, v in calibrated(b, Xv, yv).items() if k in need}
        val_sets = [(sv, build_caches(sv, vmodels, cond, cond["policies"]), stage_tab(f["val"]), g["hours"][f["val"]])]
        stt, infot = make_stream(root, f["test"], cond, b)
        tmodels = vmodels
        versions = {k: m.version for k, m in vmodels.items()}
    Xt, yt, _, mt = stt.snapshots()
    au = {f"auprc_{k}": auprc(yt, m(Xt)) for k, m in tmodels.items()}
    au.update({f"auprc_{k}_offset0": auprc(yt[mt[:, 1] == 0], m(Xt[mt[:, 1] == 0])) for k, m in tmodels.items()})
    tcaches = build_caches(stt, tmodels, cond, cond["policies"])
    test_set = (stt, tcaches, stage_tab(f["test"]), g["hours"][f["test"]])
    rows, grids, stages, traces = [], [], [], []
    for pname in cond["policies"]:
        sel, vgrid, tgrid = evaluate_policy(pname, cond, val_sets, test_set)
        for (prm, vm), (_, tm) in zip(vgrid, tgrid):
            grids.append({"policy": pname, "params": json.dumps(prm), **{f"val_{k}": v for k, v in vm.items()},
                          **{f"test_{k}": v for k, v in tm.items()}})
        seen = set()
        for rule, r in sel.items():
            rows.append({"cond": cond["id"], "exp": cond["exp"], "seed": cond["seed"], "fold": fold, "test": f["test"],
                         "val": f["val"], "policy": pname, "op": rule, "params": json.dumps(r["params"]),
                         "feasible": r["feasible"], "note": r["note"], "model": versions[POL[pname][1]],
                         **{f"test_{k}": v for k, v in r["test"].items()}, **{f"val_{k}": v for k, v in r["val"].items()}})
            for srow in r["stages"]:
                stages.append({"policy": pname, "op": rule, **srow})
            key = json.dumps(r["params"])
            if cond["trace"] and rule in ("fa1.0", "rec80", "rec80_15m") and key not in seen:
                seen.add(key)
                c = r["cand"]
                ids = stt.rep.alert_id.to_numpy()
                tr = pd.DataFrame({"entity": c["entity"], "start": c["start"], "decision_time": c["decision_time"],
                                   "deadline": c["end"], "score": c["score"], "positive": c["positive"],
                                   "reason": [REASONS[int(x)] for x in c["reason"]], "waited": c["waited"],
                                   "ev_lo": c["ev_lo"], "ev_hi": c["ev_hi"]})
                tr["n_evidence"] = tr.ev_hi - tr.ev_lo
                tr["evidence_ids"] = [",".join(ids[stt.entities[e].rows[lo:min(hi, lo + 10)]]) +
                                      ("" if hi - lo <= 10 else f",...(+{hi - lo - 10})")
                                      for e, lo, hi in zip(tr.entity, tr.ev_lo, tr.ev_hi)]
                tr["policy"], tr["params"], tr["model_version"] = pname, key, versions[POL[pname][1]]
                tr["source_silence_is_inferred"] = True
                traces.append(tr)
    R = Path(root) / "results"
    for sub in ("jobs", "grids", "stages", "traces", "masks"):
        (R / sub).mkdir(parents=True, exist_ok=True)
    pd.DataFrame(grids).to_parquet(R / f"grids/{cond['id']}_f{fold}.parquet", index=False)
    sdf = pd.DataFrame(stages)
    sdf["cond"], sdf["fold"] = cond["id"], fold
    sdf.to_parquet(R / f"stages/{cond['id']}_f{fold}.parquet", index=False)
    if traces:
        pd.concat(traces, ignore_index=True).to_parquet(R / f"traces/{cond['id']}_f{fold}.parquet", index=False)
    np.savez_compressed(R / f"masks/{cond['id']}_f{fold}.npz", val_kept=infov["kept"], test_kept=infot["kept"])
    import sklearn, xgboost, numba  # noqa: E401
    cfg = {"cond": cond, "fold": f, "code_sha256": g["code_hash"], "data_sha256": g["data_sha"],
           "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "numba": numba.__version__},
           "settings": {"history_s": HIST, "timer_s": TIMER, "q_window": QWIN, "q_pct": QPCT, "low": LOW, "high": HIGH,
                        "never_emit": NEVER, "tie_rule": "arrivals first, then scoring"},
           "models": versions, "outage_t0": {"val": infov["outage_t0"], "test": infot["outage_t0"]},
           "obs_extension_s_test": infot["obs_extension_s"], "delay_quantiles_test": infot["delay_q"],
           "kept_test": [infot["n_kept"], infot["n_total"]], "seconds": time.time() - t0}
    (Path(root) / "configs").mkdir(exist_ok=True)
    json.dump(cfg, open(Path(root) / f"configs/{cond['id']}_f{fold}.json", "w"), indent=1, default=str)
    json.dump({"rows": rows, "auprc": {"cond": cond["id"], "fold": fold, "test": f["test"], **au},
               "delay_q": infot["delay_q"]}, open(out_p, "w"), default=str)
    return str(out_p), time.time() - t0


def _job(a):
    return run_job(*a)


def main():
    root, cmd = sys.argv[1], sys.argv[2]
    G(root)
    if cmd == "train":
        jobs = train_plan(sys.argv[3])
        jobs = [j for j in jobs if not (Path(root) / f"results/models/{j[0]}.json").exists()]
        print(f"{len(jobs)} training jobs", flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=int(sys.argv[4]) if len(sys.argv) > 4 else 6) as ex:
            for fu in as_completed([ex.submit(_train, root, j) for j in jobs]):
                rows.append(fu.result())
                print(rows[-1]["tag"], rows[-1]["seconds"], flush=True)
        p = Path(root) / "results/model_selection.csv"
        old = pd.read_csv(p) if p.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(rows)]).drop_duplicates("tag", keep="last").sort_values("tag").to_csv(p, index=False)
        return
    if cmd in ("run", "smoke"):
        exp = sys.argv[3] if cmd == "run" else "smoke"
        workers = int(sys.argv[4]) if len(sys.argv) > 4 else 12
        if cmd == "smoke":
            conds = [dict(c, id="SMOKE_" + c["id"], folds=[0, 5]) for c in conditions("E10") if c["id"] in ("E10_clean", "E10_E5_s42")]
            for c in conds:
                c["trace"] = True
        else:
            conds = conditions(exp)
        jobs = [(root, c, k) for c in conds for k in c["folds"]
                if not (Path(root) / f"results/jobs/{c['id']}_f{k}.json").exists()]
        print(f"{len(jobs)} jobs", flush=True)
        t0 = time.time()
        done = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for fu in as_completed([ex.submit(_job, j) for j in jobs]):
                p, s = fu.result()
                done += 1
                if done % 10 == 0 or done == len(jobs):
                    print(f"[{done}/{len(jobs)}] {time.time() - t0:.0f}s last={Path(p).name} {s:.0f}s", flush=True)


if __name__ == "__main__":
    main()
