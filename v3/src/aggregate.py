"""Aggregate job results into tables (CSV + Markdown) and figures (PNG).

Pooling: counts are summed over the 8 held-out folds for each condition (so recall = detected stages /
inventory stages over all scenarios, FA/h = false alerts / total monitored hours). Seeds are then
summarized as mean and sd across the 5 perturbation seeds.
Usage: python -I src/aggregate.py <root>
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import finalize  # noqa: E402

COUNTS = ["n_stages", "n_detectable", "hours", "n_candidates", "n_positive", "n_fa", "n_fa_strict", "n_tp_decisions",
          "det_5m", "det_15m", "det_30m", "det_inf", "latency_sum", "latency_n", "wait_sum_pos", "n_waited_silence"]
METRICS = ["recall_all_5m", "recall_all_15m", "recall_all_30m", "recall_all_inf", "recall_det_5m", "recall_det_15m",
           "recall_det_30m", "recall_det_inf", "fa_per_hour", "fa_strict_per_hour", "alerts_per_hour",
           "precision_decisions", "mean_latency_s", "mean_wait_pos_s", "candidates_per_hour"]
# fixed categorical order (validated palette, light mode); color follows the policy, never its rank
COLORS = {"immediate": "#2a78d6", "freshness_immediate": "#eb6834", "fixed_wait": "#1baf7a",
          "lateness_only": "#eda100", "dafac": "#e87ba4", "dafac_no_fresh": "#008300",
          "dafac_no_adaptive": "#6250d6", "dafac_pooled_q": "#e34948",
          "immediate_lr": "#2a78d6", "dafac_lr": "#e87ba4"}
MARKERS = {"immediate": "o", "freshness_immediate": "s", "fixed_wait": "^", "lateness_only": "D", "dafac": "P",
           "dafac_no_fresh": "v", "dafac_no_adaptive": "X", "dafac_pooled_q": "<", "immediate_lr": "o", "dafac_lr": "P"}
MAIN = ["immediate", "freshness_immediate", "fixed_wait", "lateness_only", "dafac"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
OPS = {"fa1": "FA budget 1/h (validation)", "rec80": "80% detectable-recall target (validation)"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})


def load(root):
    rows, au, dq = [], [], []
    for p in sorted((Path(root) / "results/jobs").glob("*.json")):
        d = json.load(open(p))
        rows += d["rows"]
        au.append(d["auprc"])
        dq.append({"cond": d["auprc"]["cond"], "fold": d["auprc"]["fold"], **{
            f"{s}_{q}": (v[i] if v else np.nan) for s, v in d["delay_quantiles_test"].items()
            for i, q in enumerate(["p50", "p90", "p99"])}})
    return pd.DataFrame(rows), pd.DataFrame(au), pd.DataFrame(dq)


def pool(df):
    out = []
    for (cond, pol, op), g in df.groupby(["cond", "policy", "op"]):
        c = {k: g[f"test_{k}"].sum() for k in COUNTS}
        m = finalize(c)
        out.append({"cond": cond, "exp": g.exp.iat[0], "seed": g.seed.iat[0], "policy": pol, "op": op,
                    "n_folds": len(g), **{k: m[k] for k in METRICS}, "n_stages": c["n_stages"],
                    "n_detectable": c["n_detectable"], "det_inf": c["det_inf"]})
    p = pd.DataFrame(out)
    p["config"] = p.cond.str.replace(r"_s\d+$", "", regex=True)
    return p


def seed_summary(p):
    g = p.groupby(["config", "exp", "policy", "op"])
    mean = g[METRICS].mean()
    sd = g[METRICS].std(ddof=1).add_suffix("_sd")
    n = g.size().rename("n_seeds")
    return pd.concat([mean, sd, n], axis=1).reset_index()


def fmt(s, cols, sd=True):
    t = s.copy()
    for c in cols:
        if sd and f"{c}_sd" in t and t[f"{c}_sd"].notna().any():
            t[c] = [f"{m:.3f} ± {d:.3f}" if pd.notna(d) else f"{m:.3f}" for m, d in zip(t[c], t[f"{c}_sd"])]
        else:
            t[c] = t[c].map(lambda v: f"{v:.3f}")
    return t


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def save_table(root, name, df, title, notes=""):
    d = Path(root) / "results/tables"
    d.mkdir(parents=True, exist_ok=True)
    df.to_csv(d / f"{name}.csv", index=False)
    with open(d / f"{name}.md", "w") as f:
        f.write(f"## {title}\n\n{notes}\n\n{md(df)}\n")


def lineplot(ax, sub, x, y, policies, xlabel):
    for pol in policies:
        q = sub[sub.policy == pol].sort_values(x)
        if q.empty:
            continue
        ax.errorbar(q[x], q[y], yerr=q.get(f"{y}_sd"), color=COLORS[pol], marker=MARKERS[pol], ms=6, lw=2,
                    capsize=2, label=pol, ls="--" if pol.endswith("_lr") else "-")
    ax.set_xlabel(xlabel)
    ax.set_ylim(0, 1.05)


def fig_grid(root, s, cfgs, xvals, xlabel, name, title):
    sub = s[s.config.isin(cfgs)].copy()
    sub["x"] = sub.config.map(dict(zip(cfgs, xvals)))
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for i, op in enumerate(["fa1", "rec80"]):
        for j, y in enumerate(["recall_det_15m", "recall_det_inf"]):
            ax = axes[i, j]
            lineplot(ax, sub[sub.op == op], "x", y, MAIN, xlabel)
            ax.axhline(0.8, color=INK2, lw=1, ls=":")
            ax.text(ax.get_xlim()[1], 0.81, "80% target", ha="right", va="bottom", color=INK2, fontsize=8)
            ax.set_title(f"{OPS[op]}\n{y.replace('recall_det_', 'detectable-stage recall @ ')}", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel("recall (55 detectable stages)")
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle(title, color=INK)
    fig.tight_layout()
    fig.savefig(Path(root) / f"results/figures/{name}.png", dpi=150)
    plt.close(fig)
    out = sub[["config", "x", "policy", "op", "recall_det_15m", "recall_det_15m_sd", "recall_det_inf",
               "recall_det_inf_sd", "recall_all_15m", "recall_all_inf", "fa_per_hour", "fa_per_hour_sd"]]
    return out.sort_values(["op", "policy", "x"])


def bars(ax, labels, groups, values, errs, policies):
    n = len(policies)
    w = 0.8 / n
    x = np.arange(len(groups))
    for k, pol in enumerate(policies):
        v = [values.get((g, pol), np.nan) for g in groups]
        e = [errs.get((g, pol), 0) for g in groups]
        ax.bar(x + (k - (n - 1) / 2) * w, v, w * 0.92, yerr=e, color=COLORS[pol], label=pol, capsize=2,
               edgecolor="#fcfcfb", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)


def main(root):
    root = Path(root)
    (root / "results/figures").mkdir(parents=True, exist_ok=True)
    df, au, dq = load(root)
    df.to_csv(root / "results/all_job_rows.csv", index=False)
    p = pool(df)
    p.to_csv(root / "results/pooled_by_condition.csv", index=False)
    s = seed_summary(p)
    s.to_csv(root / "results/summary_by_config.csv", index=False)
    show = ["recall_all_15m", "recall_all_inf", "recall_det_5m", "recall_det_15m", "recall_det_30m",
            "recall_det_inf", "fa_per_hour", "fa_strict_per_hour", "alerts_per_hour", "precision_decisions",
            "mean_latency_s", "mean_wait_pos_s"]
    order = {k: i for i, k in enumerate(MAIN + ["immediate_lr", "dafac_lr", "dafac_no_fresh", "dafac_no_adaptive",
                                                 "dafac_pooled_q"])}
    srt = lambda t: t.assign(_o=t.policy.map(order)).sort_values(["op", "_o"]).drop(columns="_o")  # noqa: E731
    note = ("Pooled over 8 held-out scenarios. recall_all denominator = 79 labels.csv stages (ceiling 55/79 = 0.696 "
            "under author event labels); recall_det denominator = 55 stages with >=1 known-positive alert. "
            "FA = positive decision with no known-positive evidence (unknown-only evidence counted as false). "
            "Thresholds chosen on the validation scenario only.")
    # E0 / E1
    for e in ("E0", "E1"):
        t = srt(s[s.config == e])[["policy", "op"] + show]
        save_table(root, f"{e}_table", fmt(t, show, sd=False), f"{e}: clean replay", note)
    # E5 main
    t = srt(s[s.config == "E5"])
    save_table(root, "E5_main_comparison", fmt(t[["policy", "op"] + show + [f"{c}_sd" for c in show]], show)[
        ["policy", "op"] + show], "E5: delay scale 15 min (450/900/1800 s) + 10% loss, mean ± sd over 5 seeds", note)
    # E5 per held-out scenario (seed-averaged)
    e5 = df[df.exp == "E5"]
    per = []
    for (test, pol, op), g in e5.groupby(["test", "policy", "op"]):
        m = finalize({k: g[f"test_{k}"].sum() for k in COUNTS})
        per.append({"held_out": test, "policy": pol, "op": op, **{k: round(m[k], 3) for k in
                    ["recall_all_inf", "recall_det_15m", "recall_det_inf", "fa_per_hour"]},
                    "stages": int(g.test_n_stages.iat[0]), "detectable": int(g.test_n_detectable.iat[0])})
    save_table(root, "E5_per_heldout_scenario", pd.DataFrame(per).sort_values(["op", "policy", "held_out"]),
               "E5 per held-out scenario (counts pooled over 5 seeds)", note)
    # E2/E3
    t2 = fig_grid(root, s, [f"E2_m{m}" for m in (1, 5, 15, 30, 60)], [1, 5, 15, 30, 60], "delay scale m (min); means = 0.5m/m/2m",
                  "E2_recall_vs_delay", "E2: recall vs injected delay (no loss)")
    save_table(root, "E2_recall_vs_delay", t2.round(3), "E2: recall vs delay scale", note)
    dq["config"] = dq.cond.str.replace(r"_s\d+$", "", regex=True)
    dqs = dq[dq.config.str.startswith("E2")].groupby("config").mean(numeric_only=True).drop(columns="fold").round(1)
    save_table(root, "E2_per_source_delay_quantiles", dqs.reset_index(),
               "E2: realized per-source delay quantiles on held-out replays (s), mean over folds/seeds")
    t3 = fig_grid(root, s, [f"E3_l{l}" for l in (5, 10, 20, 30)], [5, 10, 20, 30], "loss probability per source (%)",
                  "E3_recall_vs_loss", "E3: recall vs record loss (no delay)")
    save_table(root, "E3_recall_vs_loss", t3.round(3), "E3: recall vs loss", note)
    # E4 outage
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    srcs = ["wazuh", "suricata", "aminer"]
    rows4 = []
    for ax, op in zip(axes, ["fa1", "rec80"]):
        sub = s[(s.exp == "E4") & (s.op == op)]
        vals = {(c.split("_")[1], r.policy): r.recall_det_15m for c, r in zip(sub.config, sub.itertuples())}
        errs = {(c.split("_")[1], r.policy): r.recall_det_15m_sd for c, r in zip(sub.config, sub.itertuples())}
        bars(ax, [f"{x} outage" for x in srcs], srcs, vals, errs, MAIN)
        ax.set_title(OPS[op], fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.axhline(0.8, color=INK2, lw=1, ls=":")
        rows4.append(sub)
    axes[0].set_ylabel("detectable-stage recall @ 15 min")
    axes[1].legend(fontsize=7, loc="lower right")
    fig.suptitle("E4: one 30-min logical-source outage (seeded, overlapping attack chain)", color=INK)
    fig.tight_layout()
    fig.savefig(root / "results/figures/E4_outage.png", dpi=150)
    plt.close(fig)
    t4 = srt(pd.concat(rows4))
    save_table(root, "E4_outage", fmt(t4[["config", "policy", "op"] + show + [f"{c}_sd" for c in show]], show)[
        ["config", "policy", "op"] + show], "E4: per-source outage robustness", note)
    # E5 figures
    sub = s[s.config == "E5"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    pols = MAIN + ["immediate_lr", "dafac_lr"]
    for ax, y, lab in zip(axes[:2], ["recall_det_15m", "recall_det_inf"], ["@ 15 min", "eventual"]):
        for k, op in enumerate(["fa1", "rec80"]):
            q = sub[sub.op == op].set_index("policy").reindex(pols)
            x = np.arange(len(pols)) + (k - 0.5) * 0.38
            ax.bar(x, q[y], 0.36, yerr=q[f"{y}_sd"], color=[COLORS[p_] for p_ in pols], capsize=2,
                   hatch=None if op == "fa1" else "///", edgecolor="#fcfcfb", label=OPS[op])
        ax.set_xticks(np.arange(len(pols)))
        ax.set_xticklabels(pols, rotation=35, ha="right", fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.axhline(0.8, color=INK2, lw=1, ls=":")
        ax.set_title(f"detectable-stage recall {lab}", fontsize=9)
    axes[0].legend(fontsize=7, loc="upper left")
    for k, op in enumerate(["fa1", "rec80"]):
        q = sub[sub.op == op].set_index("policy").reindex(pols)
        x = np.arange(len(pols)) + (k - 0.5) * 0.38
        axes[2].bar(x, q.fa_per_hour, 0.36, yerr=q.fa_per_hour_sd, color=[COLORS[p_] for p_ in pols], capsize=2,
                    hatch=None if op == "fa1" else "///", edgecolor="#fcfcfb")
    axes[2].axhline(1.0, color=INK2, lw=1, ls=":")
    axes[2].set_xticks(np.arange(len(pols)))
    axes[2].set_xticklabels(pols, rotation=35, ha="right", fontsize=7)
    axes[2].set_title("false alerts / hour (held-out)", fontsize=9)
    fig.suptitle("E5 main comparison: delay m=15 min + 10% loss (solid = FA-budget op, hatched = 80%-recall op)", color=INK)
    fig.tight_layout()
    fig.savefig(root / "results/figures/E5_main_comparison.png", dpi=150)
    plt.close(fig)
    # tradeoff scatter
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for pol in pols:
        for op, mk in (("fa1", "o"), ("rec80", "s")):
            q = sub[(sub.policy == pol) & (sub.op == op)]
            if q.empty:
                continue
            ax.errorbar(q.fa_per_hour, q.recall_det_inf, xerr=q.fa_per_hour_sd, yerr=q.recall_det_inf_sd, fmt=mk,
                        color=COLORS[pol], ms=7, capsize=2, mfc="none" if pol.endswith("_lr") else COLORS[pol])
            ax.annotate(f"{pol} ({op})", (q.fa_per_hour.iat[0], q.recall_det_inf.iat[0]), fontsize=6.5, color=INK2,
                        xytext=(4, 3), textcoords="offset points")
    ax.axhline(0.8, color=INK2, lw=1, ls=":")
    ax.set_xlabel("false alerts / hour (held-out)")
    ax.set_ylabel("detectable-stage recall (eventual)")
    ax.set_title("E5 recall vs false-alert trade-off (circle = FA op, square = recall op)", fontsize=9)
    fig.tight_layout()
    fig.savefig(root / "results/figures/E5_tradeoff.png", dpi=150)
    plt.close(fig)
    # E6 deadline-recall curves
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    rows6 = []
    for ax, pol in zip(axes, ["fixed_wait", "lateness_only", "dafac"]):
        for b, cfg, col in ((5, "E6_b5", "#2a78d6"), (15, "E5", "#eb6834"), (30, "E6_b30", "#1baf7a")):
            q = s[(s.config == cfg) & (s.policy == pol) & (s.op == "rec80")]
            if q.empty:
                continue
            y = [q[f"recall_det_{d}"].iat[0] for d in ("5m", "15m", "30m", "inf")]
            ax.plot([5, 15, 30, 60], y, marker="o", color=col, lw=2, label=f"budget {b} min")
            rows6.append({"policy": pol, "budget_min": b, **{f"recall_det_{d}": q[f"recall_det_{d}"].iat[0]
                          for d in ("5m", "15m", "30m", "inf")}, "fa_per_hour": q.fa_per_hour.iat[0]})
        ax.set_xticks([5, 15, 30, 60])
        ax.set_xticklabels(["5", "15", "30", "∞"])
        ax.set_xlabel("deadline (min)")
        ax.set_title(f"{pol} (80%-recall op)", fontsize=9)
        ax.axhline(0.8, color=INK2, lw=1, ls=":")
        ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("detectable-stage recall")
    axes[0].legend(fontsize=7)
    fig.suptitle("E6: deadline–recall curves by waiting budget (m=15 min + 10% loss)", color=INK)
    fig.tight_layout()
    fig.savefig(root / "results/figures/E6_deadline_recall.png", dpi=150)
    plt.close(fig)
    save_table(root, "E6_deadline_recall", pd.DataFrame(rows6).round(3), "E6: deadline-recall by budget (mean over seeds)")
    # E7 ablation
    abl = ["dafac", "dafac_no_fresh", "dafac_no_adaptive", "dafac_pooled_q"]
    t7 = pd.concat([s[(s.config == "E5") & (s.policy == "dafac")], s[s.exp == "E7"]])
    t7 = srt(t7)
    save_table(root, "E7_ablation", fmt(t7[["policy", "op"] + show + [f"{c}_sd" for c in show]], show)[
        ["policy", "op"] + show], "E7: ablations under E5 conditions", note)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, op in zip(axes, ["fa1", "rec80"]):
        q = t7[t7.op == op].set_index("policy").reindex(abl)
        x = np.arange(4)
        for k, (y, h) in enumerate((("recall_det_15m", None), ("recall_det_inf", "///"))):
            ax.bar(x + (k - 0.5) * 0.38, q[y], 0.36, yerr=q[f"{y}_sd"], color=[COLORS[a] for a in abl], hatch=h,
                   edgecolor="#fcfcfb", capsize=2, label=y.replace("recall_det_", "recall @ "))
        ax.set_xticks(x)
        ax.set_xticklabels(abl, rotation=20, ha="right", fontsize=7)
        ax.set_title(OPS[op], fontsize=9)
        ax.axhline(0.8, color=INK2, lw=1, ls=":")
    axes[0].set_ylabel("detectable-stage recall")
    axes[0].legend(fontsize=7)
    fig.suptitle("E7: ablations (solid = @15 min, hatched = eventual)", color=INK)
    fig.tight_layout()
    fig.savefig(root / "results/figures/E7_ablation.png", dpi=150)
    plt.close(fig)
    # E8 sensitivity
    cfg8 = {"E5": "default (aug training, exp delays 450/900/1800)", "E8_equal": "equal means 900/900/900",
            "E8_burst": "burst delay", "E8_cleantrain": "clean-only training"}
    t8 = s[s.config.isin(cfg8)].copy()
    t8 = t8[t8.policy.isin(MAIN)]
    t8["setting"] = t8.config.map(cfg8)
    t8 = srt(t8)
    save_table(root, "E8_sensitivity", fmt(t8[["setting", "policy", "op"] + show + [f"{c}_sd" for c in show]], show)[
        ["setting", "policy", "op"] + show], "E8: sensitivity analysis", note)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, op in zip(axes, ["fa1", "rec80"]):
        q = t8[t8.op == op]
        vals = {(r.config, r.policy): r.recall_det_15m for r in q.itertuples()}
        errs = {(r.config, r.policy): r.recall_det_15m_sd for r in q.itertuples()}
        bars(ax, [cfg8[c].split(" (")[0] for c in cfg8], list(cfg8), vals, errs, MAIN)
        ax.set_title(OPS[op], fontsize=9)
        ax.axhline(0.8, color=INK2, lw=1, ls=":")
        ax.tick_params(axis="x", labelsize=7)
    axes[0].set_ylabel("detectable-stage recall @ 15 min")
    axes[1].legend(fontsize=7)
    fig.suptitle("E8: sensitivity (m=15 min + 10% loss unless stated)", color=INK)
    fig.tight_layout()
    fig.savefig(root / "results/figures/E8_sensitivity.png", dpi=150)
    plt.close(fig)
    # AUPRC
    au["config"] = au.cond.str.replace(r"_s\d+$", "", regex=True)
    cols = [c for c in au.columns if c.startswith("auprc_")]
    a = au.groupby("config")[cols].mean().reset_index()
    a = a[a.config.isin(["E1", "E5", "E2_m60", "E3_l30", "E8_cleantrain"])]
    save_table(root, "AUPRC_shared_snapshots", a.round(3),
               "AUPRC on shared fixed scoring snapshots (held-out, mean over folds/seeds)",
               "Snapshots: fixed segmentation (open at first arrival, offsets 0/30/60/120/300/600/900/1800 s); "
               "label = known-positive evidence arrived by snapshot time. Same snapshots for every model.")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    models = ["auprc_lr_base", "auprc_lr_fresh", "auprc_xgb_base", "auprc_xgb_fresh"]
    mcol = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]
    x = np.arange(len(a))
    for k, (m, c) in enumerate(zip(models, mcol)):
        ax.bar(x + (k - 1.5) * 0.2, a[m], 0.19, color=c, label=m.replace("auprc_", ""), edgecolor="#fcfcfb")
    ax.set_xticks(x)
    ax.set_xticklabels(a.config)
    ax.set_ylabel("AUPRC (held-out snapshots)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=7, ncol=4, loc="upper center")
    ax.set_title("Model discrimination on shared snapshots", fontsize=9)
    fig.tight_layout()
    fig.savefig(root / "results/figures/AUPRC.png", dpi=150)
    plt.close(fig)
    # dataset audit figure
    aud = pd.read_csv(root / "results/dataset_audit.csv")
    fig, ax = plt.subplots(figsize=(9, 3.6))
    scs = sorted(aud.scenario.unique())
    for k, (src, c) in enumerate(zip(["wazuh", "suricata", "aminer"], ["#2a78d6", "#eb6834", "#1baf7a"])):
        v = aud[aud.source == src].set_index("scenario").reindex(scs).retained_count
        ax.bar(np.arange(len(scs)) + (k - 1) * 0.27, v, 0.25, color=c, label=src, edgecolor="#fcfcfb")
    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(scs)))
    ax.set_xticklabels(scs)
    ax.set_ylabel("retained alerts (log)")
    ax.legend(fontsize=8)
    ax.set_title("AIT-ADS retained alerts per scenario and logical source", fontsize=9)
    fig.tight_layout()
    fig.savefig(root / "results/figures/dataset_alert_counts.png", dpi=150)
    plt.close(fig)
    # headline: best validation-selected recall vs 80% target
    hl = s[s.config.isin(["E1", "E5"])][["config", "policy", "op", "recall_all_inf", "recall_det_15m", "recall_det_inf",
                                          "fa_per_hour"]].round(3)
    save_table(root, "headline_vs_80pct_target", srt(hl), "Headline: held-out recall vs the 80% target", note)
    print(srt(s[s.config.isin(["E1", "E5"])])[["config", "policy", "op", "recall_all_inf", "recall_det_15m",
                                                 "recall_det_inf", "fa_per_hour"]].round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1])
