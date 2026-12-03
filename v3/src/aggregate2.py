"""v2 aggregation: pooled tables, seed summaries, per-scenario results, paired scenario-cluster bootstrap,
integrity audit, latency quantiles, source observability audit, figures.  python -I src/aggregate2.py <root>"""
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate2 import FA_BUDGETS, finalize  # noqa: E402

CNT = ["n_stages", "n_detectable", "hours", "n_candidates", "n_positive", "n_fa", "n_fa_strict", "n_fa_unknown_only",
       "n_fa_mixed", "n_tp_decisions", "n_latency_violation", "n_detected", "det_5m", "det_15m", "det_30m", "det_inf",
       "wait_sum_pos", "n_waited", "n_timeout_violation", "n_evidence_reuse", "n_negative_cooldown_suppression"]
MET = ["recall_det_5m", "recall_det_15m", "recall_det_30m", "recall_det_inf", "recall_all_15m", "recall_all_inf",
       "fa_per_hour", "fa_strict_per_hour", "fa_unknown_only_per_hour", "fa_mixed_per_hour", "alerts_per_hour",
       "candidates_per_hour", "precision", "mean_wait_pos_s"]
SHOW = ["recall_det_5m", "recall_det_15m", "recall_det_30m", "recall_det_inf", "recall_all_inf", "fa_per_hour",
        "fa_strict_per_hour", "alerts_per_hour", "candidates_per_hour", "precision", "mean_wait_pos_s"]
ORDER = ["immediate", "freshness_immediate", "fixed_wait", "lateness_only", "dafac", "dafac_ev", "dafac_ev_no_fresh",
         "dafac_ev_pooled", "immediate_lr", "dafac_lr", "dafac_no_fresh", "dafac_no_adaptive", "dafac_pooled_q",
         "immediate_acc", "fixed_wait_acc", "dafac_acc", "dafac_ev_acc"]
COL = {"immediate": "#2a78d6", "freshness_immediate": "#eb6834", "fixed_wait": "#1baf7a", "lateness_only": "#eda100",
       "dafac": "#e87ba4", "dafac_ev": "#6250d6", "dafac_ev_no_fresh": "#008300", "dafac_ev_pooled": "#e34948"}
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.color": "#e4e3df", "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": "#fcfcfb",
                     "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
NOTE = ("Held-out results pooled over 8 leave-one-scenario-out folds (counts summed), mean ± sd over seeds. "
        "recall_det: 55 detectable stages (frozen); recall_all: 79 stages (ceiling 0.696). Thresholds chosen on "
        "validation only; `feasible`=False means the validation constraint could not be met and a predeclared "
        "fallback was used. FA/h = positive decisions without known-positive evidence per original monitored hour.")


def md(df):
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()])


def save(root, name, df, title, note=NOTE):
    d = Path(root) / "results/tables"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{name}.csv", index=False)
    (d / f"{name}.md").write_text(f"## {title}\n\n{note}\n\n{md(df)}\n")


def srt(t):
    o = {k: i for i, k in enumerate(ORDER)}
    return t.assign(_o=t.policy.map(o).fillna(99)).sort_values([c for c in ("config", "op") if c in t] + ["_o"]).drop(columns="_o")


def fmt(t, cols):
    t = t.copy()
    for c in cols:
        if f"{c}_sd" in t:
            t[c] = [f"{m:.3f} ± {s:.3f}" if pd.notna(s) else f"{m:.3f}" for m, s in zip(t[c], t[f"{c}_sd"])]
        else:
            t[c] = t[c].map(lambda v: f"{v:.3f}")
    return t


def main(root):
    root = Path(root)
    (root / "results/figures").mkdir(parents=True, exist_ok=True)
    rows, au = [], []
    for p in sorted(glob.glob(str(root / "results/jobs/*.json"))):
        d = json.load(open(p))
        rows += d["rows"]
        au.append(d["auprc"])
    df = pd.DataFrame(rows)
    df["config"] = df.cond.str.replace(r"_s\d+$", "", regex=True)
    df.to_csv(root / "results/all_job_rows.csv", index=False)
    # ---- pooled per condition (sum over folds), then seed summary
    pooled = []
    for (cond, pol, op), g in df.groupby(["cond", "policy", "op"]):
        m = finalize({k: g[f"test_{k}"].sum() for k in CNT})
        pooled.append({"cond": cond, "config": g.config.iat[0], "exp": g.exp.iat[0], "seed": g.seed.iat[0], "policy": pol,
                       "op": op, "n_folds": len(g), "n_infeasible_folds": int((~g.feasible.astype(bool)).sum()),
                       **{k: m[k] for k in MET}, **{k: m[k] for k in CNT}})
    P = pd.DataFrame(pooled)
    P.to_csv(root / "results/pooled_by_condition.csv", index=False)
    gb = P.groupby(["config", "exp", "policy", "op"])
    S = pd.concat([gb[MET + ["n_infeasible_folds"]].mean(), gb[MET].std(ddof=1).add_suffix("_sd"), gb.size().rename("n_seeds"),
                   gb[["n_timeout_violation", "n_evidence_reuse", "n_negative_cooldown_suppression", "n_latency_violation"]].sum()],
                  axis=1).reset_index()
    S.to_csv(root / "results/summary_by_config.csv", index=False)

    def tab(configs, ops=("fa1.0", "rec80", "rec80_15m"), pols=None):
        t = S[S.config.isin(configs) & S.op.isin(ops)]
        if pols:
            t = t[t.policy.isin(pols)]
        return srt(t)

    cols = ["config", "policy", "op", "n_infeasible_folds"] + SHOW
    # ---- E9a / E9b / E10 / E11 / E12
    for name, cfgs, title in (
            ("E9a_lifecycle", ["E9a_all_clean", "E9a_positive_clean", "E9a_all_E5", "E9a_positive_E5"],
             "E9a: archived lifecycle (cooldown after every decision, 'all') vs positive-only cooldown; v1 features/deadline"),
            ("E9b_deadline_history", ["E9a_positive_clean", "E9b_dl_clean", "E9b_dlhist_clean", "E9a_positive_E5", "E9b_dl_E5", "E9b_dlhist_E5"],
             "E9b: + exact candidate deadline (dl), + exact history windows & refit (dlhist)"),
            ("E10_main", ["E10_clean", "E10_E5"], "E10: corrected pipeline, evidence-aware DAFAC vs baselines"),
            ("E11_evidence_cooldown", ["E10_E5", "E11_acc_E5", "E11_cd60_E5", "E11_cd60acc_E5", "E11_novel_E5"],
             "E11: accumulated-evidence features (acc), 60 s cooldown, novel-evidence reopening (E5 condition)"),
            ("E12_calibration_unknown", ["E10_clean", "E12_nested_clean", "E12_xunk_clean", "E10_E5", "E12_nested_E5", "E12_xunk_E5"],
             "E12: nested scenario-level cross-fitted calibration/thresholds; unknown-label training audit")):
        t = tab(cfgs)
        save(root, name, fmt(t, SHOW)[cols], title)
    # FA-budget sensitivity
    t = S[S.config.isin(["E10_E5", "E10_clean"]) & S.op.str.startswith("fa")]
    piv = t.pivot_table(index=["config", "policy"], columns="op", values="recall_det_15m").reset_index()
    piv2 = t.pivot_table(index=["config", "policy"], columns="op", values="fa_per_hour").reset_index()
    save(root, "E12_fa_budget_sensitivity_recall15", srt(piv).round(3), "Validation FA budget sensitivity: held-out recall_det@15m")
    save(root, "E12_fa_budget_sensitivity_realized_fa", srt(piv2).round(3), "Validation FA budget sensitivity: realized held-out FA/h")
    # ---- E13 robustness
    e13 = S[S.exp == "E13"]
    save(root, "E13_robustness", fmt(srt(e13[e13.op.isin(["fa1.0", "rec80", "rec80_15m"])]), SHOW)[cols],
         "E13: frozen corrected pipeline robustness (delay, loss, random vs targeted outages, budgets, ablations, sensitivity)")
    # ---- integrity
    integ = S.groupby("config")[["n_timeout_violation", "n_evidence_reuse", "n_negative_cooldown_suppression",
                                 "n_latency_violation"]].sum().reset_index()
    save(root, "integrity_audit", integ, "Integrity audit (counts over all policies/ops/folds/seeds)",
         "Negative-cooldown suppression is only checked for positive-only cooldown configurations with reopen='any'.")
    # ---- per-scenario (seed-summed) and bootstrap
    per = df.groupby(["config", "policy", "op", "test"])[[f"test_{k}" for k in CNT]].sum().reset_index()
    per.columns = [c.replace("test_", "") if c.startswith("test_") and c != "test" else c for c in per.columns]
    fin = per.apply(lambda r: pd.Series(finalize({k: r[k] for k in CNT})), axis=1)
    perf = pd.concat([per[["config", "policy", "op", "test"]], fin[["recall_det_15m", "recall_det_inf", "fa_per_hour",
                                                                    "n_detectable", "det_15m", "det_inf"]]], axis=1)
    save(root, "per_scenario_E10", srt(perf[perf.config.isin(["E10_E5", "E10_clean"]) & perf.op.isin(["fa1.0", "rec80"])]).round(3),
         "Per held-out scenario (counts summed over seeds)")
    rng = np.random.default_rng(2026)
    B = 2000
    boot = []
    pairs = [("dafac_ev", b) for b in ("immediate", "freshness_immediate", "fixed_wait", "lateness_only", "dafac", "dafac_ev_no_fresh")] + \
            [("dafac", b) for b in ("immediate", "fixed_wait")]
    for cfg in ("E10_E5", "E10_clean", "E13_delay_m60", "E13_burst"):
        for op in ("fa1.0", "rec80", "rec80_15m"):
            for a, b in pairs:
                A = per[(per.config == cfg) & (per.op == op) & (per.policy == a)].set_index("test")
                Bq = per[(per.config == cfg) & (per.op == op) & (per.policy == b)].set_index("test")
                if A.empty or Bq.empty:
                    continue
                sc = sorted(set(A.index) & set(Bq.index))
                A, Bq = A.loc[sc], Bq.loc[sc]
                for metric, num, den in (("recall_det_15m", "det_15m", "n_detectable"), ("recall_det_inf", "det_inf", "n_detectable"),
                                         ("fa_per_hour", "n_fa", "hours")):
                    obs = A[num].sum() / A[den].sum() - Bq[num].sum() / Bq[den].sum()
                    idx = rng.integers(0, len(sc), (B, len(sc)))
                    an, ad = A[num].to_numpy()[idx].sum(1), A[den].to_numpy()[idx].sum(1)
                    bn, bd = Bq[num].to_numpy()[idx].sum(1), Bq[den].to_numpy()[idx].sum(1)
                    diff = an / ad - bn / bd
                    lo, hi = np.percentile(diff, [2.5, 97.5])
                    boot.append({"config": cfg, "op": op, "policy": a, "vs": b, "metric": metric, "diff": round(obs, 4),
                                 "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4), "excludes_zero": bool(lo > 0 or hi < 0)})
    save(root, "bootstrap_paired_scenario", pd.DataFrame(boot), "Paired scenario-cluster bootstrap (8 clusters, 2000 reps; exploratory)",
         "Seeds are summed within each held-out scenario; scenarios are resampled with replacement. Repeated disruption "
         "draws are not treated as independent attack scenarios. Intervals that include zero do not support superiority.")
    # ---- latency quantiles (selected ops)
    st = []
    for p in glob.glob(str(root / "results/stages/*.parquet")):
        st.append(pd.read_parquet(p))
    if st:
        L = pd.concat(st)
        L["config"] = L.cond.str.replace(r"_s\d+$", "", regex=True)
        L = L[L.config.isin(["E10_E5", "E10_clean", "E9a_all_E5", "E9a_positive_E5"]) & L.op.isin(["fa1.0", "rec80", "rec80_15m"])]
        q = L[L.detected].groupby(["config", "policy", "op"]).agg(
            n_detections=("latency_first_pos_s", "size"),
            lat_first_pos_p50_s=("latency_first_pos_s", "median"),
            lat_first_pos_p90_s=("latency_first_pos_s", lambda x: np.percentile(x, 90)),
            lat_onset_p50_s=("latency_onset_s", "median"),
            lat_onset_p90_s=("latency_onset_s", lambda x: np.percentile(x, 90))).reset_index()
        save(root, "latency_quantiles", srt(q).round(1), "Detection latency quantiles (conditional on detection)",
             "n_detections = detected stage instances pooled over folds and seeds (conditional sample size).")
    # ---- AUPRC
    A = pd.DataFrame(au)
    A["config"] = A.cond.str.replace(r"_s\d+$", "", regex=True)
    cols_a = [c for c in A.columns if c.startswith("auprc_")]
    save(root, "AUPRC", A.groupby("config")[cols_a].mean().reset_index().round(3), "Held-out AUPRC on shared fixed snapshots")
    # ---- source observability audit
    al = pd.read_parquet(root / "data/normalized/alerts.parquet")
    lb = pd.read_parquet(root / "data/normalized/labels.parquet")
    x = al.merge(lb[["alert_id", "label_status", "stage_id"]], on="alert_id")
    x = x[x.stage_id.notna()]
    obs = x.groupby(["stage_id", "source"]).size().unstack(fill_value=0)
    stg = pd.read_parquet(root / "data/normalized/stages.parquet")
    obs = stg[["stage_id", "scenario", "attack", "detectable_by_event_labels"]].merge(obs.reset_index(), on="stage_id", how="left").fillna(0)
    save(root, "source_observability_audit", obs, "Known-positive alerts per stage and logical source",
         "Stages with zero alerts from every source are unobservable under the author event labels (24 of 79).")
    summ = obs.groupby("attack")[["wazuh", "suricata", "aminer"]].apply(lambda g: (g > 0).sum()).reset_index()
    save(root, "source_observability_by_attack", summ, "Number of stages (of 8) with >=1 known-positive alert, per source")
    # ---- figures
    def barfig(cfgs, pols, name, title, op="fa1.0"):
        t = S[S.config.isin(cfgs) & (S.op == op) & S.policy.isin(pols)]
        if t.empty:
            return
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        x = np.arange(len(cfgs))
        w = 0.8 / len(pols)
        for ax, (m, lab) in zip(axes, (("recall_det_15m", "detectable-stage recall @15 min"), ("recall_det_inf", "eventual recall"),
                                      ("fa_per_hour", "false alerts / hour"))):
            for i, p in enumerate(pols):
                q = t[t.policy == p].set_index("config").reindex(cfgs)
                ax.bar(x + (i - (len(pols) - 1) / 2) * w, q[m], w * 0.92, yerr=q.get(f"{m}_sd"), color=COL.get(p, "#999"),
                       label=p, capsize=2, edgecolor="#fcfcfb")
            ax.set_xticks(x)
            ax.set_xticklabels([c.replace("_", "\n", 1) for c in cfgs], fontsize=7)
            ax.set_title(lab, fontsize=9)
            if m != "fa_per_hour":
                ax.set_ylim(0, 1.05)
                ax.axhline(0.8, color=INK2, lw=1, ls=":")
            else:
                ax.axhline(1.0, color=INK2, lw=1, ls=":")
        axes[0].legend(fontsize=7, loc="upper left")
        fig.suptitle(f"{title} (op={op})", color=INK)
        fig.tight_layout()
        fig.savefig(root / f"results/figures/{name}.png", dpi=150)
        plt.close(fig)
    main_p = ["immediate", "freshness_immediate", "fixed_wait", "lateness_only", "dafac", "dafac_ev"]
    barfig(["E9a_all_clean", "E9a_positive_clean", "E9a_all_E5", "E9a_positive_E5"], main_p[:5], "E9a_lifecycle", "E9a lifecycle correction")
    barfig(["E9a_positive_E5", "E9b_dl_E5", "E9b_dlhist_E5"], main_p[:5], "E9b_incremental", "E9b incremental corrections (E5)")
    for op in ("fa1.0", "rec80", "rec80_15m"):
        barfig(["E10_clean", "E10_E5"], main_p + ["dafac_ev_no_fresh", "dafac_ev_pooled"], f"E10_main_{op}", "E10 main comparison", op)
    barfig(["E10_E5", "E11_acc_E5", "E11_cd60_E5", "E11_novel_E5"], ["immediate", "fixed_wait", "dafac", "dafac_ev"], "E11", "E11 variants")
    barfig(["E10_E5", "E12_nested_E5", "E12_xunk_E5"], main_p, "E12", "E12 calibration / unknown handling")
    barfig(["E13_outrand_wazuh", "E13_outrand_suricata", "E13_outrand_aminer", "E13_outtarg_wazuh", "E13_outtarg_suricata",
            "E13_outtarg_aminer"], main_p, "E13_outages", "E13 random vs targeted outages")
    barfig(["E10_E5", "E13_equal", "E13_burst", "E13_cleantrain", "E13_E5new"], main_p, "E13_sensitivity", "E13 sensitivity")
    # delay / loss curves
    for kind, xs, lab in (("delay_m", [1, 5, 15, 30, 60], "delay scale m (min)"), ("loss_l", [5, 10, 20, 30], "loss (%)")):
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for ax, m in zip(axes, ("recall_det_15m", "recall_det_inf", "fa_per_hour")):
            for p in main_p:
                q = S[(S.op == "fa1.0") & (S.policy == p) & S.config.isin([f"E13_{kind}{v}" for v in xs])].copy()
                q["x"] = q.config.str.extract(r"(\d+)$").astype(int)
                q = q.sort_values("x")
                ax.errorbar(q.x, q[m], yerr=q[f"{m}_sd"], marker="o", ms=5, lw=2, color=COL[p], label=p, capsize=2)
            ax.set_xlabel(lab)
            ax.set_title(m, fontsize=9)
            if m != "fa_per_hour":
                ax.set_ylim(0, 1.05)
                ax.axhline(0.8, color=INK2, lw=1, ls=":")
        axes[0].legend(fontsize=7)
        fig.suptitle(f"E13: {lab} (op=fa1.0)", color=INK)
        fig.tight_layout()
        fig.savefig(root / f"results/figures/E13_{kind.rstrip('_ml')}.png", dpi=150)
        plt.close(fig)
    # budget deadline curves
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for ax, p in zip(axes, ["fixed_wait", "lateness_only", "dafac", "dafac_ev"]):
        for b, cfg, c in ((5, "E13_budget5", "#2a78d6"), (15, "E10_E5", "#eb6834"), (30, "E13_budget30", "#1baf7a")):
            q = S[(S.config == cfg) & (S.policy == p) & (S.op == "fa1.0")]
            if q.empty:
                continue
            ax.plot([5, 15, 30, 60], [q[f"recall_det_{d}"].iat[0] for d in ("5m", "15m", "30m", "inf")], marker="o", lw=2, color=c,
                    label=f"budget {b} min")
        ax.set_xticks([5, 15, 30, 60])
        ax.set_xticklabels(["5", "15", "30", "∞"])
        ax.set_title(p, fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.axhline(0.8, color=INK2, lw=1, ls=":")
    axes[0].legend(fontsize=7)
    axes[0].set_ylabel("detectable-stage recall")
    fig.suptitle("E13: deadline-recall by waiting budget (E5 condition, op=fa1.0)", color=INK)
    fig.tight_layout()
    fig.savefig(root / "results/figures/E13_budget_deadline.png", dpi=150)
    plt.close(fig)
    # descriptive test frontier with validation-selected points (E10_E5)
    gr = []
    for p in glob.glob(str(root / "results/grids/E10_E5_s*_f*.parquet")):
        g = pd.read_parquet(p)
        g["file"] = Path(p).stem
        gr.append(g)
    if gr:
        G = pd.concat(gr)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        for ax, m in zip(axes, ("test_recall_det_15m", "test_recall_det_inf")):
            for p in main_p:
                q = G[G.policy == p]
                ax.scatter(q.test_fa_per_hour, q[m], s=6, alpha=0.15, color=COL[p])
                s = S[(S.config == "E10_E5") & (S.policy == p) & (S.op == "fa1.0")]
                if not s.empty:
                    ax.scatter(s.fa_per_hour, s[m.replace("test_", "")], s=90, marker="*", color=COL[p], edgecolor=INK, label=p)
            ax.set_xscale("symlog", linthresh=0.1)
            ax.set_xlabel("held-out FA/h (per fold, descriptive)")
            ax.set_ylabel(m.replace("test_", ""))
            ax.set_ylim(0, 1.05)
        axes[0].legend(fontsize=7)
        fig.suptitle("E10 E5: per-fold test frontiers (dots, descriptive only) and validation-selected pooled op fa1.0 (stars)", color=INK)
        fig.tight_layout()
        fig.savefig(root / "results/figures/E10_test_frontier.png", dpi=150)
        plt.close(fig)
    print(srt(S[S.config.isin(["E10_E5", "E10_clean", "E9a_all_E5", "E9a_positive_E5"]) & S.op.isin(["fa1.0", "rec80", "rec80_15m"])])
          [["config", "policy", "op", "recall_det_15m", "recall_det_inf", "fa_per_hour", "n_infeasible_folds"]].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
