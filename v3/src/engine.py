"""Causal candidate engine: per-entity streams, causal features, deterministic scheduler and policies.

Scheduler semantics (documented tie rule):
  * Arrivals are binned to integer seconds: a record with arrival_time a is processed at ceil(a).
  * Timer ticks fire every TIMER seconds on a global grid (multiples of TIMER).
  * At an instant t, all arrivals with ceil(a) <= t are processed FIRST, then the timer/evaluation.
    Consequently arrival- and tick-evaluations at the same t coincide in a single evaluation.
  * Every feature at t uses only records with ceil(arrival_time) <= t (asserted in tests).
  * A candidate for entity e opens at the first arrival for e that is not in cooldown and when no
    candidate for e is active. It is evaluated at every arrival second of e and every timer tick
    until closed. Cooldown (shared across policies) starts at the close time.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from replay import SOURCE_ORDER

NS = len(SOURCE_ORDER)
HIST = 1800          # 30-min event history
TIMER = 30           # 30-s timer
COOLDOWN = 300       # 5-min cooldown
QWIN = 200           # recent delays per source
QPCT = 0.90          # percentile
SIL_CAP = 7200.0
EXPECT_WIN = 86400   # source expected for entity if seen in the last 24h

BASE_FEATURES = (["age", "ev_n"] + [f"ev_n_{s}" for s in SOURCE_ORDER] + [f"ev_has_{s}" for s in SOURCE_ORDER] +
                 ["ev_ncat", "ev_max_sev", "ev_mean_sev", "ev_max_risk", "ev_mean_risk", "ev_mean_lat",
                  "ev_max_lat", "ev_staleness", "hist_n"] + [f"hist_n_{s}" for s in SOURCE_ORDER] +
                 ["hist_ncat", "hist_max_risk", "hist_mean_lat"])
FRESH_ONLY = ([f"ent_sil_{s}" for s in SOURCE_ORDER] + [f"glob_sil_{s}" for s in SOURCE_ORDER] +
              [f"q_{s}" for s in SOURCE_ORDER] + ["w_dafac", "n_missing"])
ALL_FEATURES = BASE_FEATURES + FRESH_ONLY
BASE_IDX = np.array([ALL_FEATURES.index(f) for f in BASE_FEATURES])
FRESH_IDX = np.arange(len(ALL_FEATURES))


def _rolling_q(t, d):
    """90th pct of the last QWIN observed delays, evaluated after each arrival (causal)."""
    if len(d) == 0:
        return np.zeros(0)
    return pd.Series(d).rolling(QWIN, min_periods=1).quantile(QPCT, interpolation="linear").to_numpy()


@dataclass
class Entity:
    name: str
    rows: np.ndarray          # row index into scenario replay frame
    at: np.ndarray            # ceil(arrival) int64
    src: np.ndarray
    cat: np.ndarray
    sev: np.ndarray           # -1 if missing
    lat: np.ndarray
    et: np.ndarray
    cnt: np.ndarray           # (n+1, NS) cumulative counts
    cum_lat: np.ndarray
    cum_sev: np.ndarray
    cum_sevn: np.ndarray
    hist_ncat: np.ndarray
    src_at: list
    risk: np.ndarray = None
    cum_risk: np.ndarray = None
    hist_maxrisk: np.ndarray = None
    # label-side arrays (attached only for training targets / offline evaluation)
    pos: np.ndarray = None
    cum_pos: np.ndarray = None
    cum_neg: np.ndarray = None
    stage: np.ndarray = None


class Stream:
    """All entities of one scenario under one replay. Built from label-free replay output."""

    def __init__(self, rep: pd.DataFrame):
        rep = rep.reset_index(drop=True)
        self.rep = rep
        self.scenario = rep.scenario.iat[0] if len(rep) else None
        at = np.ceil(rep.arrival_time.to_numpy() - 1e-9).astype(np.int64)
        src = rep.source.map({s: i for i, s in enumerate(SOURCE_ORDER)}).to_numpy().astype(np.int64)
        cat = pd.factorize(rep.category)[0].astype(np.int64)
        self.categories = rep.category.to_numpy()
        sev = np.nan_to_num(rep.severity.to_numpy(dtype=float), nan=-1.0)
        lat = rep.arrival_time.to_numpy() - rep.event_time.to_numpy()
        et = rep.event_time.to_numpy()
        # global per-source delay quantiles (causal)
        self.g_at, self.g_q = [], []
        order = np.argsort(at, kind="stable")
        for k in range(NS):
            m = order[src[order] == k]
            self.g_at.append(at[m])
            self.g_q.append(_rolling_q(at[m], lat[m]))
        self.p_at = at[order]
        self.p_q = _rolling_q(self.p_at, lat[order])
        self.entities = {}
        for name, idx in rep.groupby("entity").indices.items():
            idx = np.asarray(idx)
            idx = idx[np.lexsort((rep.arrival_time.to_numpy()[idx], at[idx]))]
            a = at[idx]
            s_ = src[idx]
            cnt = np.zeros((len(idx) + 1, NS), np.int64)
            cnt[1:][np.arange(len(idx)), s_] = 1
            cnt = np.cumsum(cnt, axis=0)
            sv = sev[idx]
            valid = sv >= 0
            c = cat[idx]
            # distinct categories in (at-HIST, at] evaluated at each arrival (two-pointer)
            hn = np.zeros(len(idx), np.int64)
            counts = {}
            lo = 0
            for i in range(len(idx)):
                counts[c[i]] = counts.get(c[i], 0) + 1
                while a[lo] <= a[i] - HIST:
                    counts[c[lo]] -= 1
                    if counts[c[lo]] == 0:
                        del counts[c[lo]]
                    lo += 1
                hn[i] = len(counts)
            self.entities[name] = Entity(
                name=name, rows=idx, at=a, src=s_, cat=c, sev=sv, lat=lat[idx], et=et[idx], cnt=cnt,
                cum_lat=np.concatenate([[0.0], np.cumsum(lat[idx])]),
                cum_sev=np.concatenate([[0.0], np.cumsum(np.where(valid, sv, 0.0))]),
                cum_sevn=np.concatenate([[0], np.cumsum(valid)]),
                hist_ncat=hn, src_at=[a[s_ == k] for k in range(NS)])

    # ---------------------------------------------------------------- fold-dependent / label-side
    def set_risk(self, risk_map, prior):
        for e in self.entities.values():
            r = np.array([risk_map.get(x, prior) for x in self.categories[e.rows]])
            e.risk = r
            e.cum_risk = np.concatenate([[0.0], np.cumsum(r)])
            e.hist_maxrisk = pd.Series(r, index=pd.to_datetime(e.at, unit="s")).rolling(f"{HIST}s").max().to_numpy()

    def attach_labels(self, labels: pd.DataFrame, stage_codes: dict):
        """labels indexed by alert_id. Used ONLY for training targets / offline evaluation."""
        lab = labels.reindex(self.rep.alert_id.to_numpy())
        status = lab.label_status.to_numpy()
        stg = lab.stage_id.map(stage_codes).fillna(-1).astype(np.int64).to_numpy()
        for e in self.entities.values():
            st = status[e.rows]
            e.pos = st == "known_positive"
            e.cum_pos = np.concatenate([[0], np.cumsum(e.pos)])
            e.cum_neg = np.concatenate([[0], np.cumsum(st == "known_negative")])
            e.stage = stg[e.rows]

    # ---------------------------------------------------------------- features
    def features(self, e: Entity, i_s: int, s: int, P: np.ndarray):
        """Causal features for candidate (start s, first evidence index i_s) at times P (sorted)."""
        at = e.at
        hi = np.searchsorted(at, P, "right")
        lo_h = np.searchsorted(at, P - HIST, "right")
        lo_x = np.searchsorted(at, P - EXPECT_WIN, "right")
        n_ev_max = hi[-1] - i_s
        sl = slice(i_s, i_s + n_ev_max)
        k = hi - 1 - i_s
        ev_cnt = e.cnt[hi] - e.cnt[i_s]
        ev_n = ev_cnt.sum(1)
        h_cnt = e.cnt[hi] - e.cnt[lo_h]
        h_n = h_cnt.sum(1)
        c = e.cat[sl]
        first = np.zeros(n_ev_max, np.int64)
        first[np.unique(c, return_index=True)[1]] = 1
        ev_ncat = np.cumsum(first)[k]
        ev_max_sev = np.maximum.accumulate(e.sev[sl])[k]
        nsev = e.cum_sevn[hi] - e.cum_sevn[i_s]
        ev_mean_sev = np.where(nsev > 0, (e.cum_sev[hi] - e.cum_sev[i_s]) / np.maximum(nsev, 1), -1.0)
        ev_max_risk = np.maximum.accumulate(e.risk[sl])[k]
        ev_mean_risk = (e.cum_risk[hi] - e.cum_risk[i_s]) / np.maximum(ev_n, 1)
        ev_mean_lat = (e.cum_lat[hi] - e.cum_lat[i_s]) / np.maximum(ev_n, 1)
        ev_max_lat = np.maximum.accumulate(e.lat[sl])[k]
        ev_stale = P - np.maximum.accumulate(e.et[sl])[k]
        age = (P - s).astype(float)
        last = hi - 1
        hist_ncat = np.where(at[last] > P - HIST, e.hist_ncat[last], 0)
        hist_maxrisk = np.where(at[last] > P - HIST, e.hist_maxrisk[last], 0.0)
        hist_mean_lat = (e.cum_lat[hi] - e.cum_lat[lo_h]) / np.maximum(h_n, 1)
        # freshness / source silence (inferred, never observed directly)
        ent_sil = np.empty((len(P), NS))
        glob_sil = np.empty((len(P), NS))
        q = np.zeros((len(P), NS))
        for j in range(NS):
            sa = e.src_at[j]
            ix = np.searchsorted(sa, P, "right") - 1
            ent_sil[:, j] = np.where(ix >= 0, np.minimum(P - sa[np.maximum(ix, 0)], SIL_CAP), SIL_CAP) if len(sa) else SIL_CAP
            ga = self.g_at[j]
            ix = np.searchsorted(ga, P, "right") - 1
            if len(ga):
                glob_sil[:, j] = np.where(ix >= 0, np.minimum(P - ga[np.maximum(ix, 0)], SIL_CAP), SIL_CAP)
                q[:, j] = np.where(ix >= 0, self.g_q[j][np.maximum(ix, 0)], 0.0)
            else:
                glob_sil[:, j] = SIL_CAP
        expected = (e.cnt[hi] - e.cnt[lo_x]) > 0
        missing = expected & (ev_cnt == 0)
        n_missing = missing.sum(1)
        w_dafac = np.maximum(0.0, np.max(np.where(missing, q - age[:, None], 0.0), axis=1))
        ixp = np.searchsorted(self.p_at, P, "right") - 1
        qp = np.where(ixp >= 0, self.p_q[np.maximum(ixp, 0)], 0.0) if len(self.p_at) else np.zeros(len(P))
        aux = {
            "hi": hi, "w_dafac": w_dafac, "n_missing": n_missing,
            "w_pooled": np.maximum(0.0, qp - age),
            "w_pooled_missing": np.where(n_missing > 0, np.maximum(0.0, qp - age), 0.0),
            "missing": missing,
        }
        X = np.column_stack([
            age, np.log1p(ev_n), np.log1p(ev_cnt), (ev_cnt > 0).astype(float), ev_ncat, ev_max_sev, ev_mean_sev,
            ev_max_risk, ev_mean_risk, ev_mean_lat, ev_max_lat, ev_stale, np.log1p(h_n), np.log1p(h_cnt),
            hist_ncat, hist_maxrisk, hist_mean_lat, ent_sil, glob_sil, q, w_dafac, n_missing]).astype(np.float32)
        return X, aux

    # ---------------------------------------------------------------- snapshots (shared, policy-free)
    def snapshots(self, offsets=(0, 30, 60, 120, 300, 600, 900, 1800), seg=1800):
        """Fixed segmentation: open at first arrival after cooldown, snapshots at s+offsets, close at s+seg.
        Used identically for training targets and for AUPRC on every model."""
        Xs, ys, meta = [], [], []
        P_off = np.asarray(offsets, np.int64)
        for name, e in self.entities.items():
            i = 0
            n = len(e.at)
            while i < n:
                s = int(e.at[i])
                P = s + P_off
                X, aux = self.features(e, i, s, P)
                Xs.append(X)
                if e.pos is not None:
                    ys.append((e.cum_pos[aux["hi"]] - e.cum_pos[i]) > 0)
                meta.append(np.column_stack([np.full(len(P), s), P_off]))
                i = int(np.searchsorted(e.at, s + seg + COOLDOWN, "left"))
        if not Xs:
            return np.zeros((0, len(ALL_FEATURES)), np.float32), np.zeros(0, bool), np.zeros((0, 2))
        return np.vstack(Xs), (np.concatenate(ys) if ys else None), np.vstack(meta)


# -------------------------------------------------------------------- policies
@dataclass
class Policy:
    name: str
    kind: str                 # immediate | fixed_wait | adaptive
    model: str                # 'base' or 'fresh' feature set
    budget: int = 900
    wait: str = "dafac"       # adaptive only: dafac | pooled | pooled_missing | budget
    low: float = 0.5
    high: float = 1.01


def eval_points(s, budget):
    if budget <= 0:
        return np.array([s], np.int64)
    t_end = s + budget
    first_tick = (s // TIMER + 1) * TIMER
    timeout = -(-t_end // TIMER) * TIMER
    ticks = np.arange(first_tick, timeout + 1, TIMER, dtype=np.int64)
    return ticks


def simulate(stream: Stream, policy: Policy, scorer, trace=False):
    """Run one policy over all entities of a scenario. scorer(X_fresh_full) -> calibrated p.
    Returns dict of numpy arrays (one row per candidate)."""
    out = {k: [] for k in ["entity", "start", "decision_time", "score", "positive", "reason", "ev_lo", "ev_hi",
                           "waited_on_silence", "n_missing"]}
    for name, e in stream.entities.items():
        at = e.at
        n = len(at)
        i = 0
        while i < n:
            s = int(at[i])
            B = 0 if policy.kind == "immediate" else policy.budget
            if B > 0:
                j_end = int(np.searchsorted(at, s + B, "left"))
                arr = np.unique(at[i:j_end])
                P = np.union1d(arr, eval_points(s, B))
            else:
                P = np.array([s], np.int64)
            X, aux = stream.features(e, i, s, P)
            p = scorer(X)
            if policy.kind == "immediate":
                j = 0
                pos = p[0] >= policy.low
                reason = "immediate"
                waited = False
            elif policy.kind == "fixed_wait":
                j = int(np.argmax(P >= s + B))
                pos = p[j] >= policy.low
                reason = "fixed_wait_timeout"
                waited = False
            else:
                w = {"dafac": aux["w_dafac"], "pooled": aux["w_pooled"],
                     "pooled_missing": aux["w_pooled_missing"],
                     "budget": np.maximum(0.0, (s + B) - P).astype(float)}[policy.wait]
                high = p >= policy.high
                waitc = (P < s + B) & (w > 0) & (p >= policy.low)
                stop = high | ~waitc
                j = int(np.argmax(stop)) if stop.any() else len(P) - 1
                if high[j]:
                    pos, reason = True, "high_score"
                else:
                    pos, reason = bool(p[j] >= policy.low), "timeout_or_no_wait"
                waited = bool(j > 0 and waitc[:j].any())
            t_dec = int(P[j])
            out["entity"].append(name)
            out["start"].append(s)
            out["decision_time"].append(t_dec)
            out["score"].append(float(p[j]))
            out["positive"].append(bool(pos))
            out["reason"].append(reason)
            out["ev_lo"].append(i)
            out["ev_hi"].append(int(aux["hi"][j]))
            out["waited_on_silence"].append(waited)
            out["n_missing"].append(int(aux["n_missing"][j]))
            i = int(np.searchsorted(at, t_dec + COOLDOWN, "left"))
            if i < n and at[i] <= t_dec:  # never reuse evidence already consumed
                i = int(np.searchsorted(at, t_dec, "right"))
    return {k: np.asarray(v) for k, v in out.items()}


def candidate_truth(stream: Stream, cand):
    """Attach offline truth to candidates: has_pos, all_known_neg, stage codes in evidence."""
    has_pos, all_neg, stages = [], [], []
    for name, lo, hi in zip(cand["entity"], cand["ev_lo"], cand["ev_hi"]):
        e = stream.entities[name]
        npos = e.cum_pos[hi] - e.cum_pos[lo]
        nneg = e.cum_neg[hi] - e.cum_neg[lo]
        has_pos.append(npos > 0)
        all_neg.append(nneg == hi - lo)
        st = e.stage[lo:hi]
        stages.append(np.unique(st[st >= 0]) if npos > 0 else np.zeros(0, np.int64))
    return np.asarray(has_pos), np.asarray(all_neg), stages
