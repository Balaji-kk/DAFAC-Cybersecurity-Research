"""v2 training: fold construction, risk encoding, snapshot training, HP selection, calibration.
Models are stored as JSON (XGBoost native JSON + plain LR coefficients); no pickles are loaded.

Regimes: 'aug' (clean + one perturbed training replay, seed 7) | 'clean' | 'aug_xunk' (aug, but training
snapshots whose evidence is unknown-only are excluded instead of treated as negative).
Feature semantics: 'exact' (v2 history windows) or 'stale' (v1) - models must match the stream mode.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from engine2 import FSETS, Stream
from replay import replay, source_means

SCENARIOS = ["fox", "harrison", "russellmitchell", "santos", "shaw", "wardbeck", "wheeler", "wilson"]
RISK_M = 50.0
TRAIN_AUG = {"mean_delay": source_means(15), "loss": 0.10, "seed": 7}
LR_GRID = [0.1, 1.0, 10.0]
XGB_GRID = [{"max_depth": d, "n_estimators": n} for d in (3, 6) for n in (200, 500)]


def folds():
    S = sorted(SCENARIOS)
    return [{"fold": k, "test": S[k], "val": S[(k + 1) % 8],
             "fit": [s for s in S if s not in (S[k], S[(k + 1) % 8])]} for k in range(8)]


def auprc(y, p):
    if y is None or len(y) == 0 or y.sum() == 0 or y.sum() == len(y):
        return float("nan")
    return float(average_precision_score(y, p))


def risk_map(alerts, labels_idx, fit):
    d = alerts[alerts.scenario.isin(fit)][["alert_id", "category"]]
    st = labels_idx.label_status.reindex(d.alert_id.to_numpy()).to_numpy()
    y = st == "known_positive"
    prior = float(y.mean())
    g = pd.DataFrame({"c": d.category.to_numpy(), "y": y}).groupby("c").y.agg(["sum", "count"])
    return ((g["sum"] + RISK_M * prior) / (g["count"] + RISK_M)).to_dict(), prior


class Model:
    """Calibrated scorer. family: lr|xgb; fset: base|fresh|acc."""

    def __init__(self, family, fset, params, version, payload, val_auprc=float("nan")):
        self.family, self.fset, self.params, self.version, self.val_auprc = family, fset, params, version, val_auprc
        self.idx = FSETS[fset]
        self.payload = payload
        self.platt = None
        if family == "xgb":
            self.booster = xgb.Booster()
            self.booster.load_model(bytearray(payload["model"].encode()))
            self.booster.set_param({"nthread": 1})

    def raw(self, X):
        Z = X[:, self.idx]
        if self.family == "xgb":
            return self.booster.inplace_predict(Z)
        p = self.payload
        z = (Z - np.array(p["mean"])) / np.array(p["scale"])
        return 1.0 / (1.0 + np.exp(-(z @ np.array(p["coef"]) + p["intercept"])))

    def fit_platt(self, raw, y):
        r = np.clip(raw, 1e-6, 1 - 1e-6)
        lg = np.log(r / (1 - r)).reshape(-1, 1)
        if y.sum() == 0 or y.sum() == len(y):
            self.platt = (1.0, 0.0)
        else:
            m = LogisticRegression(C=1e6, max_iter=1000).fit(lg, y)
            self.platt = (float(m.coef_[0, 0]), float(m.intercept_[0]))
        return self

    def __call__(self, X):
        r = np.clip(self.raw(X), 1e-6, 1 - 1e-6)
        lg = np.log(r / (1 - r))
        a, b = self.platt if self.platt else (1.0, 0.0)
        return 1.0 / (1.0 + np.exp(-(a * lg + b)))

    def to_json(self):
        return {"family": self.family, "fset": self.fset, "params": self.params, "version": self.version,
                "payload": self.payload, "val_auprc": self.val_auprc}

    @staticmethod
    def from_json(d):
        return Model(d["family"], d["fset"], d["params"], d["version"], d["payload"], d.get("val_auprc", float("nan")))


def build_stream(alerts_sc, labels_idx, codes, rm, prior, hist_mode, **kw):
    st = Stream(replay(alerts_sc, **kw), hist_mode=hist_mode)
    st.set_risk(rm, prior)
    st.attach_labels(labels_idx, codes)
    return st


def regime_data(alerts, labels_idx, codes, scenarios, rm, prior, regime, hist_mode):
    Xs, ys = [], []
    for sc in scenarios:
        a = alerts[alerts.scenario == sc]
        reps = [dict(mean_delay=0.0, loss=0.0, seed=0)]
        if regime in ("aug", "aug_xunk"):
            reps.append(TRAIN_AUG)
        for kw in reps:
            X, y, unk, _ = build_stream(a, labels_idx, codes, rm, prior, hist_mode, **kw).snapshots()
            if regime == "aug_xunk":
                keep = ~unk
                X, y = X[keep], y[keep]
            Xs.append(X)
            ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


def fit_family(Xtr, ytr, Xva, yva, family, fset, version):
    idx = FSETS[fset]
    best = None
    if family == "lr":
        for C in LR_GRID:
            sc = StandardScaler().fit(Xtr[:, idx])
            sd = np.where(sc.scale_ > 0, sc.scale_, 1.0)
            m = LogisticRegression(C=C, max_iter=3000).fit((Xtr[:, idx] - sc.mean_) / sd, ytr)
            payload = {"mean": sc.mean_.tolist(), "scale": sd.tolist(), "coef": m.coef_[0].tolist(),
                       "intercept": float(m.intercept_[0])}
            mod = Model("lr", fset, {"C": C}, version, payload)
            s = auprc(yva, mod.raw(Xva))
            if best is None or s > best[0]:
                best = (s, mod)
    else:
        for hp in XGB_GRID:
            est = xgb.XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                    n_jobs=4, random_state=0, **hp).fit(Xtr[:, idx], ytr)
            payload = {"model": est.get_booster().save_raw("json").decode()}
            mod = Model("xgb", fset, hp, version, payload)
            s = auprc(yva, mod.raw(Xva))
            if best is None or s > best[0]:
                best = (s, mod)
    best[1].val_auprc = best[0]
    return best[1]


def train_bundle(root, tag, fit, val, regime, hist_mode, alerts, labels_idx, codes, fsets=("base", "fresh", "acc")):
    """Train LR+XGB for each feature set on `fit`, select HPs on `val`. Saves JSON bundle."""
    t0 = time.time()
    rm, prior = risk_map(alerts, labels_idx, fit)
    Xtr, ytr = regime_data(alerts, labels_idx, codes, fit, rm, prior, regime, hist_mode)
    Xva, yva = regime_data(alerts, labels_idx, codes, [val], rm, prior, "aug" if regime != "clean" else "clean", hist_mode)
    models = {}
    for fset in fsets:
        for fam in ("lr", "xgb"):
            models[f"{fam}_{fset}"] = fit_family(Xtr, ytr, Xva, yva, fam, fset, f"{fam}_{fset}_{tag}")
    out = {"tag": tag, "fit": fit, "val": val, "regime": regime, "hist_mode": hist_mode, "risk_map": rm,
           "prior": prior, "n_train": int(len(ytr)), "pos_rate": float(ytr.mean()),
           "models": {k: m.to_json() for k, m in models.items()}, "seconds": time.time() - t0}
    p = Path(root) / f"results/models/{tag}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, "w"))
    return {"tag": tag, "regime": regime, "hist_mode": hist_mode, "n_train": len(ytr), "pos_rate": round(float(ytr.mean()), 4),
            **{f"{k}_val_auprc": round(m.val_auprc, 4) for k, m in models.items()},
            **{f"{k}_params": json.dumps(m.params) for k, m in models.items()}, "seconds": round(time.time() - t0, 1)}


def load_bundle(root, tag):
    d = json.load(open(Path(root) / f"results/models/{tag}.json"))
    d["models"] = {k: Model.from_json(v) for k, v in d["models"].items()}
    return d
