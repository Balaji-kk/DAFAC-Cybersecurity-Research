"""V3 aggregation: reproduction gate, main tables, matched comparisons, selections, stage CSV, bootstrap, integrity,
novel-skip diagnostics, per-scenario diagnostics, plots.  python -I src/aggregate3.py <root> <v2_root>"""
import glob
import gzip
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate2 import finalize  # noqa: E402

CNT = ["n_stages", "n_detectable", "hours", "n_candidates", "n_positive", "n_fa", "n_fa_strict", "n_fa_unknown_only",
       "n_fa_mixed", "n_tp_decisions", "n_latency_violation", "n_detected", "det_5m", "det_15m", "det_30m", "det_inf",
       "wait_sum_pos", "n_waited", "n_timeout_violation", "n_evidence_reuse", "n_negative_cooldown_suppression"]
NOV = ["novel_skipped_arrivals", "novel_skipped_seconds", "novel_skipped_known_positive", "novel_skipped_mapped_positive"]
MET = ["recall_det_5m", "recall_det_15m", "recall_det_30m", "recall_det_inf", "recall_all_15m", "recall_all_inf",
       "fa_per_hour", "fa_strict_per_hour", "fa_unknown_only_per_hour", "fa_mixed_per_hour", "alerts_per_hour",
       "candidates_per_hour", "precision", "mean_wait_pos_s"]
FAMS = ["immediate", "freshness_immediate", "fixed_wait", "lateness_only", "dafac_ev", "dafac_mw", "dafac_mw_nofresh"]
COL = {"immediate": "#2a78d6", "freshness_immediate": "#eb6834", "fixed_wait": "#1baf7a", "lateness_only": "#eda100",
       "dafac_ev": "#e87ba4", "dafac_mw": "#6250d6", "dafac_mw_nofresh": "#008300"}
INK2 = "#52514e"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.color": "#e4e3df", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
NOTE = ("Held-out results, counts pooled over 8 outer folds, then mean ± sd over seeds. recall_det: 55 detectable stages; "
        "recall_all: 79 stages (ceiling 0.696). Selection on validation only (fresh lifecycle per setting). FA/h = positive "
        "decisions without known-positive evidence per original monitored hour. Exploratory: all scenarios examined before.")


def md(df):
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()])


def save(root, name, df, title, note=NOTE):
    d = Path(root) / "results/tables"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{name}.csv", index=False)
    (d / f"{name}.md").write_text(f"## {title}\n\n{note}\n\n{md(df)}\n")


def config_of(c):
    return pd.Series(c).str.replace(r"_s\d+$", "", regex=True)


def pool_rows(df, keys):
    out = []
    for k, g in df.groupby(keys):
        c = {x: g[f"test_{x}"].sum() for x in CNT}
        m = finalize(c)
        rec = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        rec.update({x: m[x] for x in MET})
        rec.update({x: c[x] for x in CNT})
        rec.update({x: g[x].sum() for x in NOV if x in g})
        rec["obs_hours"] = g.obs_hours_test.sum() if "obs_hours_test" in g else np.nan
        rec["fa_per_obs_hour"] = c["n_fa"] / rec["obs_hours"] if rec["obs_hours"] else np.nan
        rec["n_infeasible"] = int((~g.feasible.astype(bool)).sum()) if "feasible" in g else 0
        rec["n_folds"] = len(g)
        out.append(rec)
    return pd.DataFrame(out)


def seedsum(P, keys):
    gb = P.groupby(keys)
    cols = MET + ["fa_per_obs_hour"]
    S = pd.concat([gb[cols + ["n_infeasible"]].mean(), gb[cols].std(ddof=1).add_suffix("_sd"), gb.size().rename("n_seeds"),
                   gb[["n_timeout_violation", "n_evidence_reuse", "n_negative_cooldown_suppression", "n_latency_violation"] + [c for c in NOV if c in P]].sum()],
                  axis=1).reset_index()
    return S


def fmt(t, cols):
    t = t.copy()
    for c in cols:
        sd = t.get(f"{c}_sd")
        t[c] = [f"{m:.3f} ± {s:.3f}" if (sd is not None and pd.notna(s)) else f"{m:.3f}" for m, s in
                zip(t[c], sd if sd is not None else [np.nan] * len(t))]
    return t


def main(root, v2root):
    root, v2root = Path(root), Path(v2root)
    (root / "results/figures").mkdir(parents=True, exist_ok=True)
    # ======================= V3.0 reproduction gate =======================
    rep = []
    for p in sorted(glob.glob(str(root / "repro_root/results/jobs/E10_E5_s*.json"))):
        name = Path(p).name
        a = pd.DataFrame(json.load(open(p))["rows"])
        b = pd.DataFrame(json.load(open(v2root / "results/jobs" / name))["rows"])
        m = a.merge(b, on=["policy", "op"], suffixes=("_v3", "_v2"))
        for _, r in m.iterrows():
            diffs = {x: int(r[f"test_{x}_v3"] - r[f"test_{x}_v2"]) for x in ["det_5m", "det_15m", "det_30m", "det_inf", "n_fa",
                                                                            "n_fa_strict", "n_positive", "n_candidates", "n_tp_decisions"]}
            rep.append({"job": name, "policy": r.policy, "op": r.op, "params_equal": r.params_v3 == r.params_v2,
                        "n_count_fields_different": sum(v != 0 for v in diffs.values()), **{f"diff_{k}": v for k, v in diffs.items()}})
    R = pd.DataFrame(rep)
    gate = {}
    if len(R):
        save(root, "V3_0_reproduction_counts", R, "V3.0 reproduction gate: per fold/seed/policy/op count differences vs V2 job files",
             "All differences should be 0 (V2 runner executed on the V3 code base).")
        rr = []
        for p in sorted(glob.glob(str(root / "repro_root/results/jobs/E10_E5_s*.json"))):
            rr += json.load(open(p))["rows"]
        rr = pd.DataFrame(rr)
        P0 = pool_rows(rr, ["cond", "policy", "op"])
        P0["config"] = config_of(P0.cond)
        S0 = seedsum(P0, ["config", "policy", "op"])
        exp = {"immediate": (0.407, 0.451, 2.21), "fixed_wait": (0.407, 0.767, 0.89), "dafac_ev": (0.433, 0.567, 2.05)}
        g = []
        for pol, (r15, rinf, fa) in exp.items():
            q = S0[(S0.policy == pol) & (S0.op == "fa1.0")].iloc[0]
            ok = abs(q.recall_det_15m - r15) <= 0.0015 and abs(q.recall_det_inf - rinf) <= 0.0015 and abs(q.fa_per_hour - fa) <= 0.02
            g.append({"policy": pol, "expected_15m": r15, "got_15m": round(q.recall_det_15m, 4), "expected_inf": rinf,
                      "got_inf": round(q.recall_det_inf, 4), "expected_fa": fa, "got_fa": round(q.fa_per_hour, 3), "within_tolerance": ok})
        gate = {"rows_compared": int(len(R)), "rows_with_any_difference": int((R.n_count_fields_different > 0).sum()),
                "params_mismatch": int((~R.params_equal).sum()), "pooled": g}
        save(root, "V3_0_reproduction_pooled", pd.DataFrame(g), "V3.0 reproduction gate: pooled E10 E5 (op FA<=1/h) vs reported V2")
    json.dump(gate, open(root / "results/tables/V3_0_gate.json", "w"), indent=1, default=str)
    # ======================= V3 main =======================
    rows, au = [], []
    for p in sorted(glob.glob(str(root / "results/jobs/V3*.json"))):
        d = json.load(open(p))
        rows += d["rows"]
        au.append(d["auprc"])
    df = pd.DataFrame(rows)
    df["config"] = config_of(df.cond)
    df.to_csv(root / "results/per_fold_seed_selected_metrics.csv.gz", index=False, compression="gzip")
    df[["cond", "seed", "fold", "test", "val", "family", "level", "setting_key", "rule", "setting", "params", "feasible", "note"]].to_csv(
        root / "results/tables/selected_parameters.csv", index=False)
    P = pool_rows(df, ["cond", "config", "family", "level", "setting_key", "rule"])
    P.to_csv(root / "results/pooled_by_condition.csv", index=False)
    S = seedsum(P, ["config", "family", "level", "setting_key", "rule"])
    S.to_csv(root / "results/summary_by_config.csv", index=False)
    show = ["recall_det_5m", "recall_det_15m", "recall_det_30m", "recall_det_inf", "recall_all_inf", "fa_per_hour",
            "fa_strict_per_hour", "fa_unknown_only_per_hour", "fa_mixed_per_hour", "precision", "alerts_per_hour",
            "candidates_per_hour", "mean_wait_pos_s", "fa_per_obs_hour"]
    fam_o = {f: i for i, f in enumerate(FAMS)}
    srt = lambda t: t.assign(_o=t.family.map(fam_o)).sort_values(["config", "rule", "_o"]).drop(columns="_o")  # noqa: E731
    for cfg, title in (("V3E5", "Primary E5 (seeds 9101-9103)"), ("V3E5rep", "E5 repeat seeds 9001-9003"), ("V3clean", "Clean replay"),
                       ("V3mild", "Mild: 5 min + 10% loss"), ("V3severe", "Severe: 30 min + 10% loss")):
        t = S[(S.config == cfg) & (S.level == "family")]
        save(root, f"main_{cfg}", fmt(srt(t), show)[["config", "family", "rule", "n_infeasible"] + show], f"{title}: family-level validation-selected policies")
    t = S[S.config.str.startswith("V3outrand") & (S.level == "family") & (S.rule == "fa1.0")]
    save(root, "main_V3outrand", fmt(srt(t), show)[["config", "family", "rule", "n_infeasible"] + show], "Random single-source outage sensitivity (op FA<=1/h)")
    # matched lifecycle comparisons
    t = S[(S.config == "V3E5") & (S.level == "matched") & (S.rule == "fa1.0")]
    save(root, "matched_V3E5", fmt(t.sort_values(["family", "setting_key"]), show)[["family", "setting_key", "n_infeasible"] + show],
         "Primary E5: matched-lifecycle comparisons (selection within each sub-setting, op FA<=1/h)")
    # validation budget sensitivity
    t = S[(S.config == "V3E5") & (S.level == "family") & S.rule.str.startswith("fa")]
    piv = t.pivot_table(index="family", columns="rule", values=["recall_det_15m", "fa_per_hour"]).round(3)
    piv.columns = [f"{a}@{b}" for a, b in piv.columns]
    save(root, "budget_sensitivity_V3E5", piv.reset_index(), "Primary E5: validation FA-budget sensitivity (held-out recall@15m and realized FA/h)")
    # integrity & novel skips
    integ = S.groupby("config")[["n_timeout_violation", "n_evidence_reuse", "n_negative_cooldown_suppression", "n_latency_violation"]].sum().reset_index()
    save(root, "integrity_audit", integ, "Integrity audit (sums over all families/levels/rules/folds/seeds)",
         "Negative-cooldown suppression is checked for reopen='any' runs only; novelty-gate skips are audited separately.")
    nov = df[(df.level == "family") & (df.rule == "fa1.0")].copy()
    nov["reopen"] = nov.setting.map(lambda s: json.loads(s)["reopen"])
    nv = nov.groupby(["config", "family", "reopen"])[NOV].sum().reset_index()
    nv["n_fold_seeds"] = nov.groupby(["config", "family", "reopen"]).size().values
    save(root, "novel_skip_diagnostics", nv, "Novelty-gate skips (family-level op FA<=1/h; diagnostic only)",
         "Arrivals skipped after negative decisions until the next novel arrival second; mapped = known-positive alert mapped to a stage.")
    sel = df[(df.level == "family") & (df.rule == "fa1.0")]
    sp = sel.groupby(["config", "family", "setting"]).size().rename("n_fold_seeds").reset_index()
    save(root, "selected_settings_frequency", sp, "How often each sub-setting was selected (family level, op FA<=1/h)")
    # per scenario (Wheeler/Wardbeck diagnostics)
    ps = pool_rows(df[(df.level == "family") & (df.rule == "fa1.0") & (df.config == "V3E5")], ["family", "test"])
    save(root, "per_scenario_V3E5", ps[["family", "test", "recall_det_15m", "recall_det_inf", "fa_per_hour", "n_detectable", "det_15m",
                                        "det_inf", "n_fa", "n_infeasible"]].round(3), "Primary E5 per held-out scenario (family level, op FA<=1/h)")
    # stages: latency, onset-based recall
    st = pd.concat([pd.read_parquet(p) for p in glob.glob(str(root / "results/stages/V3*.parquet"))], ignore_index=True)
    st["config"] = config_of(st.cond)
    st.to_csv(root / "results/per_stage_detections.csv.gz", index=False, compression="gzip")
    fs = st[(st.level == "family") & (st.rule == "fa1.0")]
    lat = []
    for (cfg, fam), g in fs.groupby(["config", "family"]):
        det = g[g.detected]
        rec = {"config": cfg, "family": fam, "n_stage_instances": len(g), "n_detected": len(det),
               "lat_first_pos_median_s": det.latency_first_pos_s.median(), "lat_first_pos_p90_s": det.latency_first_pos_s.quantile(0.9),
               "lat_onset_median_s": det.latency_onset_s.median(), "lat_onset_p90_s": det.latency_onset_s.quantile(0.9),
               "negative_latency_first_pos": int((det.latency_first_pos_s < 0).sum()),
               "negative_latency_onset": int((det.latency_onset_s < 0).sum())}
        stg = pd.read_parquet(root / "data/normalized/stages.parquet")
        stg["code"] = np.arange(len(stg))
        det_codes = g.merge(stg[["code", "detectable_by_event_labels"]], on="code")
        dd = det_codes[det_codes.detectable_by_event_labels]
        for D, k in ((300, "5m"), (900, "15m"), (1800, "30m")):
            rec[f"onset_recall_det_{k}"] = float((dd.detected & (dd.latency_onset_s <= D)).sum() / max(len(dd), 1))
        lat.append(rec)
    save(root, "latency_and_onset_recall", pd.DataFrame(lat).round(3), "Latency (conditional on detection) and onset-based recall (family level, op FA<=1/h)",
         "Onset latency is measured from labels.csv stage start; it can be negative-free only if detection follows onset (counted, never clipped).")
    # bootstrap: scenario-cluster paired, 10,000 draws, seed 2026
    rng = np.random.default_rng(2026)
    B = 10000
    boot = []
    per = df[(df.level == "family")].groupby(["config", "family", "rule", "test"])[[f"test_{x}" for x in ("det_15m", "det_inf", "n_detectable", "n_fa", "hours")]].sum()
    for cfg in ("V3E5", "V3E5rep", "V3mild", "V3severe", "V3clean"):
        for rule in ("fa1.0", "fa0.5"):
            for a, b in [("dafac_mw", x) for x in ("dafac_ev", "fixed_wait", "dafac_mw_nofresh", "immediate", "freshness_immediate", "lateness_only")] + \
                        [("fixed_wait", "immediate"), ("fixed_wait", "dafac_ev")]:
                try:
                    A = per.loc[(cfg, a, rule)]
                    Bq = per.loc[(cfg, b, rule)]
                except KeyError:
                    continue
                sc = sorted(set(A.index) & set(Bq.index))
                A, Bq = A.loc[sc], Bq.loc[sc]
                idx = rng.integers(0, len(sc), (B, len(sc)))
                for metric, num, den in (("recall_det_15m", "test_det_15m", "test_n_detectable"), ("recall_det_inf", "test_det_inf", "test_n_detectable"),
                                         ("fa_per_hour", "test_n_fa", "test_hours")):
                    obs = A[num].sum() / A[den].sum() - Bq[num].sum() / Bq[den].sum()
                    diff = A[num].to_numpy()[idx].sum(1) / A[den].to_numpy()[idx].sum(1) - Bq[num].to_numpy()[idx].sum(1) / Bq[den].to_numpy()[idx].sum(1)
                    lo, hi = np.percentile(diff, [2.5, 97.5])
                    boot.append({"config": cfg, "rule": rule, "policy": a, "vs": b, "metric": metric, "diff": round(obs, 4),
                                 "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4), "excludes_zero": bool(lo > 0 or hi < 0)})
    save(root, "bootstrap_paired_scenario", pd.DataFrame(boot), "Paired scenario-cluster bootstrap (8 clusters, 10,000 draws, seed 2026; exploratory)",
         "Seeds summed within held-out scenario before resampling; no multiplicity correction; intervals including 0 do not support superiority.")
    # validation grids (compressed concatenation)
    with gzip.open(root / "results/validation_grids_all.csv.gz", "wt") as fh:
        first = True
        for p in sorted(glob.glob(str(root / "results/grids/V3*.csv.gz"))):
            g = pd.read_csv(p)
            g.insert(0, "job", Path(p).name.replace(".csv.gz", ""))
            g.to_csv(fh, index=False, header=first)
            first = False
    # AUPRC
    A = pd.DataFrame(au)
    A["config"] = config_of(A.cond)
    save(root, "AUPRC", A.groupby("config")[[c for c in A.columns if c.startswith("auprc")]].mean().reset_index().round(3), "Held-out AUPRC (shared snapshots)")
    # ---------------- figures ----------------
    def bars(cfgs, name, title, rule="fa1.0"):
        t = S[S.config.isin(cfgs) & (S.level == "family") & (S.rule == rule)]
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        x = np.arange(len(cfgs))
        w = 0.8 / len(FAMS)
        for ax, (m, lab) in zip(axes, (("recall_det_15m", "detectable recall @15 min"), ("recall_det_inf", "eventual recall"), ("fa_per_hour", "FA / hour"))):
            for i, f_ in enumerate(FAMS):
                q = t[t.family == f_].set_index("config").reindex(cfgs)
                ax.bar(x + (i - (len(FAMS) - 1) / 2) * w, q[m], w * 0.92, yerr=q.get(f"{m}_sd"), color=COL[f_], label=f_, capsize=2, edgecolor="#fcfcfb")
            ax.set_xticks(x)
            ax.set_xticklabels(cfgs, fontsize=7)
            ax.set_title(lab, fontsize=9)
            if m != "fa_per_hour":
                ax.set_ylim(0, 1.05)
                ax.axhline(0.8, color=INK2, lw=1, ls=":")
            else:
                ax.axhline(1.0, color=INK2, lw=1, ls=":")
        axes[0].legend(fontsize=7, loc="upper left")
        fig.suptitle(f"{title} (validation rule {rule})")
        fig.tight_layout()
        fig.savefig(root / f"results/figures/{name}.png", dpi=150)
        plt.close(fig)
    bars(["V3clean", "V3mild", "V3E5", "V3severe", "V3E5rep"], "V3_main_fa1", "V3 family-level selected policies")
    bars(["V3clean", "V3mild", "V3E5", "V3severe", "V3E5rep"], "V3_main_fa0.5", "V3 family-level selected policies", "fa0.5")
    t = S[(S.config == "V3E5") & (S.level == "matched") & (S.rule == "fa1.0")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, m in zip(axes, ("recall_det_15m", "recall_det_inf", "fa_per_hour")):
        for fam in ("dafac_mw", "dafac_mw_nofresh"):
            for ro, ls in (("any", "-"), ("novel", "--")):
                q = t[(t.family == fam) & t.setting_key.str.contains(f'"reopen": "{ro}"')].copy()
                q["mw"] = q.setting_key.map(lambda s: json.loads(s)["mw"])
                q = q.sort_values("mw")
                ax.errorbar(q.mw, q[m], yerr=q[f"{m}_sd"], marker="o", ls=ls, color=COL[fam], label=f"{fam} ({ro})", capsize=2)
        ax.set_xlabel("min_wait_s")
        ax.set_title(m, fontsize=9)
    axes[0].legend(fontsize=7)
    fig.suptitle("Primary E5: matched minimum-window sweep (selection within each window, op FA<=1/h)")
    fig.tight_layout()
    fig.savefig(root / "results/figures/V3_minwindow_matched.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, m in zip(axes, ("recall_det_15m", "recall_det_inf", "fa_per_hour")):
        for ro, ls in (("any", "-"), ("novel", "--")):
            q = t[(t.family == "fixed_wait") & t.setting_key.str.contains(f'"reopen": "{ro}"')].copy()
            q["B"] = q.setting_key.map(lambda s: json.loads(s)["B"])
            q = q.sort_values("B")
            ax.errorbar(q.B, q[m], yerr=q[f"{m}_sd"], marker="o", ls=ls, color=COL["fixed_wait"], label=f"fixed_wait ({ro})", capsize=2)
        ax.set_xlabel("fixed wait B (s)")
        ax.set_title(m, fontsize=9)
    axes[0].legend(fontsize=7)
    fig.suptitle("Primary E5: matched fixed-wait budget sweep (op FA<=1/h)")
    fig.tight_layout()
    fig.savefig(root / "results/figures/V3_fixedwait_matched.png", dpi=150)
    plt.close(fig)
    print(json.dumps(gate, default=str)[:600])
    print(srt(S[(S.config == "V3E5") & (S.level == "family") & (S.rule == "fa1.0")])[["family", "recall_det_15m", "recall_det_inf", "fa_per_hour", "n_infeasible"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
