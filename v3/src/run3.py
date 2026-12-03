"""V3 runner (V3.1-V3.4). Validation grid first (fresh lifecycle per setting), selection on validation only,
then ONLY the selected settings are simulated on the held-out test scenario.

  python -I src/run3.py <root> run <EXP|all> [workers]
  python -I src/run3.py <root> list               # print job ids
Reuses V2 data, frozen V2 models (exact_aug_f*), V2 calibration (single validation scenario), V2 grids.
"""
import gzip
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

import run2  # noqa: E402
from engine2 import COOLDOWN, REASONS, CandidateCache  # noqa: E402
from evaluate2 import finalize, score  # noqa: E402
from evaluate3 import PRIMARY, RULES3, novel_skip_stats, select3  # noqa: E402
from replay import SOURCE_ORDER, source_means  # noqa: E402
from train2 import auprc, folds  # noqa: E402

MW = [0, 60, 120, 180, 300]
FIXED_B = [60, 120, 180, 300, 600, 900]
REOPEN = ["any", "novel"]
B_ADAPT = 900
PRIMARY_SEEDS = [9101, 9102, 9103]
REPEAT_SEEDS = [9001, 9002, 9003]
VAL_SEED_OFFSET = 100000  # validation replay seed = test seed + offset (distinct streams)
FAM = {
    "immediate": {"kind": "immediate", "model": "xgb_base", "wait": None, "sub": "reopen"},
    "freshness_immediate": {"kind": "immediate", "model": "xgb_fresh", "wait": None, "sub": "reopen"},
    "fixed_wait": {"kind": "fixed_wait", "model": "xgb_fresh", "wait": None, "sub": "B,reopen"},
    "lateness_only": {"kind": "adaptive", "model": "xgb_fresh", "wait": "w_pooled", "sub": "reopen"},
    "dafac_ev": {"kind": "evidence", "model": "xgb_fresh", "wait": "w_dafac", "sub": "reopen"},
    "dafac_mw": {"kind": "minwait", "model": "xgb_fresh", "wait": "w_dafac", "sub": "mw,reopen"},
    "dafac_mw_nofresh": {"kind": "minwait", "model": "xgb_base", "wait": "w_dafac", "sub": "mw,reopen"},
}


def C(cid, **kw):
    base = dict(id=cid, exp=cid.split("_")[0], seed=0, delay=0.0, loss=0.0, dist="exponential", outage=None,
                budget=B_ADAPT, regime="aug", feat="exact", deadline_mode="exact", cooldown_mode="positive",
                cooldown=COOLDOWN, reopen="any", calib="single", folds=list(range(8)), trace=False)
    base.update(kw)
    return base


def conditions(exp="all"):
    out = []
    want = lambda e: exp in (e, "all")  # noqa: E731
    E5 = dict(delay=source_means(15), loss=0.10)
    if want("V3clean"):
        out.append(C("V3clean"))
    for s in PRIMARY_SEEDS:
        if want("V3E5"):
            out.append(C(f"V3E5_s{s}", seed=s, trace=(s == PRIMARY_SEEDS[0]), **E5))
        if want("V3mild"):
            out.append(C(f"V3mild_s{s}", seed=s, delay=source_means(5), loss=0.10))
        if want("V3severe"):
            out.append(C(f"V3severe_s{s}", seed=s, delay=source_means(30), loss=0.10))
        if want("V3outrand"):
            for src in SOURCE_ORDER:
                out.append(C(f"V3outrand_{src}_s{s}", seed=s, outage=(src, "random")))
    for s in REPEAT_SEEDS:
        if want("V3E5rep"):
            out.append(C(f"V3E5rep_s{s}", seed=s, **E5))
    return out


def build_caches(stream, models):
    mws = [m for m in MW if m > 0]
    c = {"base": CandidateCache(stream, models["xgb_base"], B_ADAPT, "exact", need_first=True, need_end=False,
                                traj_waits=("w_dafac",), max_high=max(run2.HIGH), min_wait_p=0.0, min_waits=mws),
         "fresh": CandidateCache(stream, models["xgb_fresh"], B_ADAPT, "exact", need_first=True, need_end=True,
                                 traj_waits=("w_dafac", "w_pooled"), max_high=max(run2.HIGH), min_wait_p=0.0, min_waits=mws)}
    for B in FIXED_B:
        if B != B_ADAPT:
            c[f"fixed{B}"] = CandidateCache(stream, models["xgb_fresh"], B, "exact", need_first=False, need_end=True)
    return c


def cache_for(caches, fam, B=None):
    f = FAM[fam]
    if f["kind"] == "fixed_wait":
        return caches["fresh"] if B == B_ADAPT else caches[f"fixed{B}"]
    return caches["base"] if f["model"] == "xgb_base" else caches["fresh"]


def settings(fam, vcaches):
    """Deterministic list of (setting dict, params dict, complexity) for a family (validation scores only)."""
    f = FAM[fam]
    out = []
    for reopen in REOPEN:
        if f["kind"] == "immediate":
            sc = np.concatenate([d["p0"] for d in cache_for(vcaches, fam).data.values()])
            for prm in run2.param_grid("immediate", sc):
                out.append(({"reopen": reopen}, prm, (0, REOPEN.index(reopen))))
        elif f["kind"] == "fixed_wait":
            for B in FIXED_B:
                sc = np.concatenate([d["pend"] for d in cache_for(vcaches, fam, B).data.values()])
                for prm in run2.param_grid("fixed_wait", sc):
                    out.append(({"B": B, "reopen": reopen}, prm, (B, REOPEN.index(reopen))))
        elif f["kind"] == "adaptive":
            for prm in run2.param_grid("adaptive", []):
                out.append(({"reopen": reopen}, prm, (B_ADAPT, REOPEN.index(reopen))))
        elif f["kind"] == "evidence":
            for prm in run2.param_grid("evidence", []):
                out.append(({"reopen": reopen}, prm, (B_ADAPT, REOPEN.index(reopen))))
        else:
            for mw in MW:
                for prm in run2.param_grid("evidence", []):
                    out.append(({"mw": mw, "reopen": reopen}, prm, (mw, REOPEN.index(reopen))))
    return out


def simulate(caches, fam, setting, prm, cond):
    f = FAM[fam]
    cc = cache_for(caches, fam, setting.get("B"))
    kw = dict(low=prm["low"], high=prm.get("high", run2.NEVER), floor=prm.get("floor", 0.0), cooldown=cond["cooldown"],
              cooldown_mode=cond["cooldown_mode"], reopen=setting["reopen"])
    if f["kind"] in ("adaptive", "evidence", "minwait"):
        kw["wait"] = f["wait"]
    if f["kind"] == "minwait":
        kw["mw"] = setting["mw"]
    return cc.run(f["kind"], **kw)


def budget_of(fam, setting):
    k = FAM[fam]["kind"]
    return None if k == "immediate" else (setting["B"] if k == "fixed_wait" else B_ADAPT)


def run_job(root, cond, fold):
    t0 = time.time()
    R = Path(root)
    out_p = R / f"results/jobs/{cond['id']}_f{fold}.json"
    if out_p.exists():
        return str(out_p), 0.0
    g = run2.G(root)
    f = folds()[fold]
    b = run2.get_bundle(root, f"exact_aug_f{fold}")
    vcond = dict(cond, seed=cond["seed"] + VAL_SEED_OFFSET if cond["seed"] else 0)
    sv, infov = run2.make_stream(root, f["val"], vcond, b)
    Xv, yv, _, _ = sv.snapshots()
    models = {k: m for k, m in run2.calibrated(b, Xv, yv).items() if k in ("xgb_base", "xgb_fresh")}
    vtab, vh = run2.stage_tab(f["val"]), g["hours"][f["val"]]
    vcaches = build_caches(sv, models)
    # ---------------- validation grid (fresh lifecycle per setting) ----------------
    grid_rows, fam_grids = [], {}
    for fam in FAM:
        lst = []
        for setting, prm, cx in settings(fam, vcaches):
            c = simulate(vcaches, fam, setting, prm, cond)
            vm = finalize(score(sv, c, vtab, vh, budget_of(fam, setting))[0])
            lst.append((setting, prm, cx, vm))
            grid_rows.append({"family": fam, "setting": json.dumps(setting), "params": json.dumps(prm),
                              **{f"val_{k}": v for k, v in vm.items()}})
        fam_grids[fam] = lst
    # ---------------- selection (validation only) ----------------
    selections = []  # (family, level, setting_key, rule, setting, prm, note, feasible, vm)
    for fam, lst in fam_grids.items():
        G3 = [((s, p), vm, cx) for s, p, cx, vm in lst]
        for rule in RULES3:
            best, note, feas = select3(G3, rule)
            selections.append((fam, "family", "all", rule, best[0][0], best[0][1], note, feas, best[1]))
        keys = sorted({json.dumps(s, sort_keys=True) for s, _, _, _ in lst})
        for k in keys:
            sub = [((s, p), vm, cx) for s, p, cx, vm in lst if json.dumps(s, sort_keys=True) == k]
            for rule in (PRIMARY, "rec80"):
                best, note, feas = select3(sub, rule)
                selections.append((fam, "matched", k, rule, best[0][0], best[0][1], note, feas, best[1]))
    sel_frozen = [{"family": a, "level": l, "setting_key": k, "rule": r, "setting": s, "params": p, "note": n,
                   "feasible": fe} for a, l, k, r, s, p, n, fe, _ in selections]
    # ---------------- test: only selected settings ----------------
    stt, infot = run2.make_stream(root, f["test"], cond, b)
    Xt, yt, _, mt = stt.snapshots()
    au = {f"auprc_{k}": auprc(yt, m(Xt)) for k, m in models.items()}
    tcaches = build_caches(stt, models)
    ttab, th = run2.stage_tab(f["test"]), g["hours"][f["test"]]
    obs_hours = (stt.obs_end - float(g["alerts"].event_time[g["alerts"].scenario == f["test"]].min())) / 3600.0
    done, rows, stages, traces = {}, [], [], []
    for fam, level, key, rule, setting, prm, note, feas, vm in selections:
        sk = (fam, json.dumps(setting, sort_keys=True), json.dumps(prm, sort_keys=True))
        if sk not in done:
            c = simulate(tcaches, fam, setting, prm, cond)
            tr, srows = score(stt, c, ttab, th, budget_of(fam, setting), cond["cooldown_mode"], setting["reopen"])
            done[sk] = (finalize(tr), srows, novel_skip_stats(stt, c, setting["reopen"]), c)
        tm, srows, nov, c = done[sk]
        rows.append({"cond": cond["id"], "exp": cond["exp"], "seed": cond["seed"], "fold": fold, "test": f["test"],
                     "val": f["val"], "family": fam, "level": level, "setting_key": key, "rule": rule,
                     "setting": json.dumps(setting), "params": json.dumps(prm), "feasible": feas, "note": note,
                     "obs_hours_test": obs_hours, "obs_extension_s_test": infot["obs_extension_s"],
                     **{f"val_{k2}": v for k2, v in vm.items()}, **{f"test_{k2}": v for k2, v in tm.items()}, **nov})
        if level == "family" or rule == PRIMARY:
            for s_ in srows:
                stages.append({"family": fam, "level": level, "setting_key": key, "rule": rule, **s_})
        if cond["trace"] and level == "family" and rule == PRIMARY:
            ids = stt.rep.alert_id.to_numpy()
            tr = pd.DataFrame({"entity": c["entity"], "start": c["start"], "decision_time": c["decision_time"],
                               "deadline": c["end"], "score": c["score"], "positive": c["positive"],
                               "reason": [REASONS[int(x)] for x in c["reason"]], "waited": c["waited"],
                               "ev_lo": c["ev_lo"], "ev_hi": c["ev_hi"]})
            tr["evidence_ids"] = [",".join(ids[stt.entities[e].rows[lo:min(hi, lo + 5)]]) for e, lo, hi in zip(tr.entity, tr.ev_lo, tr.ev_hi)]
            tr["family"], tr["setting"], tr["params"] = fam, json.dumps(setting), json.dumps(prm)
            traces.append(tr)
    for sub in ("jobs", "grids", "stages", "traces", "masks", "selected"):
        (R / f"results/{sub}").mkdir(parents=True, exist_ok=True)
    with gzip.open(R / f"results/grids/{cond['id']}_f{fold}.csv.gz", "wt") as fh:
        pd.DataFrame(grid_rows).to_csv(fh, index=False)
    sdf = pd.DataFrame(stages)
    sdf["cond"], sdf["fold"], sdf["test"] = cond["id"], fold, f["test"]
    sdf.to_parquet(R / f"results/stages/{cond['id']}_f{fold}.parquet", index=False)
    if traces:
        pd.concat(traces, ignore_index=True).to_parquet(R / f"results/traces/{cond['id']}_f{fold}.parquet", index=False)
    np.savez_compressed(R / f"results/masks/{cond['id']}_f{fold}.npz", val_kept=infov["kept"], test_kept=infot["kept"])
    json.dump(sel_frozen, open(R / f"results/selected/{cond['id']}_f{fold}.json", "w"), default=str)
    import numba
    import sklearn
    import xgboost
    cfg = {"cond": cond, "fold": f, "val_seed": vcond["seed"], "code_sha256": code_hash(root), "data_sha256": g["data_sha"],
           "models": {k: m.version for k, m in models.items()},
           "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "sklearn": sklearn.__version__, "xgboost": xgboost.__version__, "numba": numba.__version__},
           "grid": {"MW": MW, "FIXED_B": FIXED_B, "REOPEN": REOPEN, "LOW": run2.LOW, "HIGH": run2.HIGH, "NEVER": run2.NEVER},
           "outage_t0": {"val": infov["outage_t0"], "test": infot["outage_t0"]}, "delay_q_test": infot["delay_q"],
           "seconds": time.time() - t0}
    (R / "configs").mkdir(exist_ok=True)
    json.dump(cfg, open(R / f"configs/{cond['id']}_f{fold}.json", "w"), indent=1, default=str)
    json.dump({"rows": rows, "auprc": {"cond": cond["id"], "fold": fold, **au}}, open(out_p, "w"), default=str)
    return str(out_p), time.time() - t0


_HASH = {}


def code_hash(root):
    if "h" not in _HASH:
        h = hashlib.sha256()
        for p in sorted((Path(root) / "src").glob("*.py")):
            h.update(p.read_bytes())
        _HASH["h"] = h.hexdigest()
    return _HASH["h"]


def _job(a):
    return run_job(*a)


def main():
    root, cmd = sys.argv[1], sys.argv[2]
    if cmd == "list":
        for c in conditions("all"):
            for k in c["folds"]:
                print(c["id"], k)
        return
    exp = sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    run2.G(root)
    jobs = [(root, c, k) for c in conditions(exp) for k in c["folds"]
            if not (Path(root) / f"results/jobs/{c['id']}_f{k}.json").exists()]
    print(f"{len(jobs)} jobs", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, fu in enumerate(as_completed([ex.submit(_job, j) for j in jobs])):
            p, s = fu.result()
            print(f"[{i + 1}/{len(jobs)}] {time.time() - t0:.0f}s {Path(p).name} {s:.0f}s", flush=True)


if __name__ == "__main__":
    main()
