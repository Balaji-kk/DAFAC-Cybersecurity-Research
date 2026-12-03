"""Fold construction, category-risk encoding, snapshot training, HP selection and Platt calibration.

All fitting uses only the six fitting scenarios of a fold; HP selection and calibration use only the
validation scenario. Held-out scenarios are never used for tuning.
"""
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from engine import BASE_IDX, FRESH_IDX, Stream
from evaluate import auprc
from replay import replay, source_means

SCENARIOS = ["fox", "harrison", "russellmitchell", "santos", "shaw", "wardbeck", "wheeler", "wilson"]
RISK_M = 50.0
TRAIN_AUG = {"mean_delay": source_means(15), "loss": 0.10, "seed": 7}  # training-only augmentation seed
LR_GRID = [0.1, 1.0, 10.0]
XGB_GRID = [{"max_depth": d, "n_estimators": n} for d in (3, 6) for n in (200, 500)]


def folds():
    S = sorted(SCENARIOS)
    return [{"fold": k, "test": S[k], "val": S[(k + 1) % len(S)],
             "fit": [s for s in S if s not in (S[k], S[(k + 1) % len(S)])]} for k in range(len(S))]


def risk_map(alerts, labels, fit):
    lab = labels.reset_index() if "alert_id" not in labels.columns else labels
    d = alerts[alerts.scenario.isin(fit)][["alert_id", "category"]].merge(
        lab[["alert_id", "label_status"]], on="alert_id")
    d["y"] = d.label_status == "known_positive"
    prior = float(d.y.mean())
    g = d.groupby("category").y.agg(["sum", "count"])
    rm = ((g["sum"] + RISK_M * prior) / (g["count"] + RISK_M)).to_dict()
    return rm, prior


def build_stream(alerts_sc, labels, stage_codes, rm, prior, **rep_kw):
    rep = replay(alerts_sc, **rep_kw)
    st = Stream(rep)
    st.set_risk(rm, prior)
    st.attach_labels(labels, stage_codes)
    return st


def regime_streams(alerts, labels, stage_codes, scenarios, rm, prior, regime):
    out = []
    for sc in scenarios:
        a = alerts[alerts.scenario == sc]
        out.append(build_stream(a, labels, stage_codes, rm, prior, mean_delay=0.0, loss=0.0, seed=0))
        if regime == "aug":
            out.append(build_stream(a, labels, stage_codes, rm, prior, **TRAIN_AUG))
    return out


def stack(streams):
    Xs, ys = [], []
    for st in streams:
        X, y, _ = st.snapshots()
        Xs.append(X)
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


class Model:
    def __init__(self, family, fset, est, params, val_auprc, version):
        self.family, self.fset, self.est, self.params, self.val_auprc, self.version = family, fset, est, params, val_auprc, version
        self.idx = BASE_IDX if fset == "base" else FRESH_IDX
        self.platt = None

    def raw(self, X):
        Z = X[:, self.idx]
        if self.family == "xgb":
            return self.est.get_booster().inplace_predict(Z)
        return self.est.predict_proba(Z)[:, 1]

    def calibrate(self, X, y):
        r = np.clip(self.raw(X), 1e-6, 1 - 1e-6)
        lg = np.log(r / (1 - r)).reshape(-1, 1)
        self.platt = LogisticRegression(C=1e6, max_iter=1000).fit(lg, y)
        return self

    def __call__(self, X):
        r = np.clip(self.raw(X), 1e-6, 1 - 1e-6)
        lg = np.log(r / (1 - r)).reshape(-1, 1)
        if self.platt is None:
            return r
        a, b = self.platt.coef_[0, 0], self.platt.intercept_[0]
        return 1.0 / (1.0 + np.exp(-(a * lg[:, 0] + b)))


def fit_models(Xtr, ytr, Xva, yva, fold, regime):
    models = {}
    for fset, idx in (("base", BASE_IDX), ("fresh", FRESH_IDX)):
        best = None
        for C in LR_GRID:
            est = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Xtr[:, idx], ytr)
            s = auprc(yva, est.predict_proba(Xva[:, idx])[:, 1])
            if best is None or s > best[0]:
                best = (s, est, {"C": C})
        models[f"lr_{fset}"] = Model("lr", fset, best[1], best[2], best[0], f"lr_{fset}_f{fold}_{regime}")
        best = None
        for hp in XGB_GRID:
            est = xgb.XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                                    n_jobs=4, random_state=0, eval_metric="aucpr", **hp).fit(Xtr[:, idx], ytr)
            s = auprc(yva, est.predict_proba(Xva[:, idx])[:, 1])
            if best is None or s > best[0]:
                best = (s, est, hp)
        models[f"xgb_{fset}"] = Model("xgb", fset, best[1], best[2], best[0], f"xgb_{fset}_f{fold}_{regime}")
    return models


def train_fold(root, f, regime, alerts, labels, stage_codes):
    t0 = time.time()
    rm, prior = risk_map(alerts, labels, f["fit"])
    Xtr, ytr = stack(regime_streams(alerts, labels, stage_codes, f["fit"], rm, prior, regime))
    Xva, yva = stack(regime_streams(alerts, labels, stage_codes, [f["val"]], rm, prior, regime))
    models = fit_models(Xtr, ytr, Xva, yva, f["fold"], regime)
    bundle = {"fold": f, "regime": regime, "risk_map": rm, "prior": prior, "models": models,
              "n_train": int(len(ytr)), "train_pos_rate": float(ytr.mean()), "n_val": int(len(yva)),
              "seconds": time.time() - t0}
    p = Path(root) / f"results/models/fold{f['fold']}_{regime}.pkl"
    p.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(bundle, open(p, "wb"))
    return {"fold": f["fold"], "regime": regime, "n_train": len(ytr), "pos_rate": float(ytr.mean()),
            **{f"{k}_val_auprc": m.val_auprc for k, m in models.items()},
            **{f"{k}_params": str(m.params) for k, m in models.items()}, "seconds": round(time.time() - t0, 1)}
