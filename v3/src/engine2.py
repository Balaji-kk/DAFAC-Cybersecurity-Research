"""v2 causal candidate engine (P0 corrections) with threshold-dependent lifecycles.

Key semantics (see README_v2.md):
  * Arrivals are binned to ceil(arrival_time) integer seconds; timers tick on a global 30-s grid.
    At an instant t, all arrivals with ceil(a) <= t are processed BEFORE scoring (arrivals first,
    timers second). Every feature at t uses only those arrivals.
  * A candidate for an entity starts at an arrival second s and its evidence is every arrival of
    that entity in [s, t]. It is evaluated at its own arrival seconds and timer ticks until closed.
  * cooldown_mode='positive' (v2 default): after a POSITIVE emission the next candidate may open
    only at an arrival second >= t_dec + cooldown; after a NEGATIVE decision it opens at the first
    arrival second strictly after t_dec. cooldown_mode='all' reproduces the archived v1 lifecycle.
    Arrivals consumed by a closed candidate are never reused.
  * deadline_mode='exact' (v2): evaluation points are s, timer ticks in (s, s+B) and exactly s+B;
    arrivals up to AND including s+B are evidence. 'tick' reproduces v1 (timeout rounded up to a tick).
  * hist_mode='exact' (v2): history distinct-category count and max risk are recomputed over the
    exact window (P-HIST, P] at each evaluation time. 'stale' reproduces v1 (anchored at the last arrival).
  * Observation horizon: the replay is observed until obs_end = last arrival second of the scenario
    (reported; extends past the original monitored horizon when delays push arrivals later).
    Candidate deadlines beyond obs_end are truncated to obs_end (flag horizon_truncated).

Threshold-dependent lifecycles: the decision of a candidate that starts at s depends only on causal
evidence in [s, t] (not on earlier decisions), so scores are cached per (s, t) - identical evidence and
evaluation time - and the LIFECYCLE (which starts are visited) is re-simulated for every parameter
setting by `walk`. `reference_simulate` is an independent slow implementation used in tests.
"""
import numpy as np
import pandas as pd
from numba import njit

SOURCE_ORDER = ["wazuh", "suricata", "aminer"]
NS = 3
HIST = 1800
TIMER = 30
COOLDOWN = 300
QWIN = 200
QPCT = 0.90
SIL_CAP = 7200.0
EXPECT_WIN = 86400
TAU = 600.0          # decay constant for accumulated evidence (E11)
NOVEL_GAP = 300      # an alert is 'novel' if its category was not seen on the entity in the last 300 s

BASE_FEATURES = (["age", "ev_n"] + [f"ev_n_{s}" for s in SOURCE_ORDER] + [f"ev_has_{s}" for s in SOURCE_ORDER] +
                 ["ev_ncat", "ev_max_sev", "ev_mean_sev", "ev_max_risk", "ev_mean_risk", "ev_mean_lat",
                  "ev_max_lat", "ev_staleness", "hist_n"] + [f"hist_n_{s}" for s in SOURCE_ORDER] +
                 ["hist_ncat", "hist_max_risk", "hist_mean_lat"])
FRESH_ONLY = ([f"ent_sil_{s}" for s in SOURCE_ORDER] + [f"glob_sil_{s}" for s in SOURCE_ORDER] +
              [f"q_{s}" for s in SOURCE_ORDER] + ["w_dafac", "n_missing"])
ACC_ONLY = ["acc_risk", "acc_novel_risk"] + [f"acc_risk_{s}" for s in SOURCE_ORDER]
ALL_FEATURES = BASE_FEATURES + FRESH_ONLY + ACC_ONLY
FSETS = {
    "base": np.array([ALL_FEATURES.index(f) for f in BASE_FEATURES]),
    "fresh": np.array([ALL_FEATURES.index(f) for f in BASE_FEATURES + FRESH_ONLY]),
    "acc": np.arange(len(ALL_FEATURES)),
}


# ============================================================================ numba kernels
@njit(cache=True)
def _range_distinct(prev, lo, hi):
    """For each query q: number of distinct values in positions [lo[q], hi[q]) given prev[j] = previous
    position with the same value (or -1). Offline BIT sweep, O((n+Q) log n)."""
    n = prev.shape[0]
    Q = lo.shape[0]
    out = np.zeros(Q, np.int64)
    order = np.argsort(hi)
    bit = np.zeros(n + 1, np.int64)
    j = 0
    for qi in range(Q):
        q = order[qi]
        h = hi[q]
        while j < h:
            k = j + 1
            while k <= n:
                bit[k] += 1
                k += k & (-k)
            if prev[j] >= 0:
                k = prev[j] + 1
                while k <= n:
                    bit[k] -= 1
                    k += k & (-k)
            j += 1
        l = lo[q]
        if h <= l:
            out[q] = 0
            continue
        s = 0
        k = h
        while k > 0:
            s += bit[k]
            k -= k & (-k)
        k = l
        while k > 0:
            s -= bit[k]
            k -= k & (-k)
        out[q] = s
    return out


class RangeMax:
    """Sparse table for O(1) range max over [lo, hi); empty ranges return `empty`."""

    def __init__(self, a):
        a = np.asarray(a, np.float64)
        self.n = len(a)
        self.t = [a]
        k = 1
        while (1 << k) <= self.n:
            p = self.t[-1]
            h = 1 << (k - 1)
            self.t.append(np.maximum(p[:-h], p[h:]))
            k += 1

    def query(self, lo, hi, empty=0.0):
        lo = np.asarray(lo, np.int64)
        hi = np.asarray(hi, np.int64)
        ln = hi - lo
        out = np.full(len(lo), empty, np.float64)
        m = ln > 0
        if m.any():
            k = np.floor(np.log2(ln[m])).astype(np.int64)
            res = np.empty(m.sum())
            for kk in np.unique(k):
                sel = k == kk
                idx = np.nonzero(m)[0][sel]
                tab = self.t[kk]
                res[sel] = np.maximum(tab[lo[idx]], tab[hi[idx] - (1 << kk)])
            out[m] = res
        return out


@njit(cache=True)
def _decide_traj(off, P, p, w, end, kind, low, high, floor):
    """Per candidate start (row of `off`) return (close index into flat arrays, positive, reason).
    kind 0 = dafac-style (wait iff P<end & w>0 & p>=low); kind 1 = evidence-aware
    (wait iff P<end & w>0 & p>=floor). Release when p>=high. reason: 0 high_score, 1 timeout,
    2 dismiss_or_emit (no wait), 3 horizon handled by caller."""
    n = off.shape[0] - 1
    jc = np.empty(n, np.int64)
    pos = np.empty(n, np.bool_)
    rs = np.empty(n, np.int64)
    for i in range(n):
        a, b = off[i], off[i + 1]
        done = False
        for j in range(a, b):
            if p[j] >= high:
                jc[i] = j
                pos[i] = True
                rs[i] = 0
                done = True
                break
            if kind == 0:
                wait = (P[j] < end[i]) and (w[j] > 0) and (p[j] >= low)
            else:
                wait = (P[j] < end[i]) and (w[j] > 0) and (p[j] >= floor)
            if not wait:
                jc[i] = j
                pos[i] = p[j] >= low
                rs[i] = 1 if P[j] >= end[i] else 2
                done = True
                break
        if not done:
            jc[i] = b - 1
            pos[i] = p[b - 1] >= low
            rs[i] = 1
    return jc, pos, rs


@njit(cache=True)
def _decide_mw(off, P, p, w, flags, bit, E, S, mw, low, high, floor, complete):
    """V3 minimum-evidence-window rule over valid rows (base points | exact s+mw point).
    Returns (close row, positive, reason, error). reason: 0 high_score, 1 deadline, 2 no_wait/dismiss,
    4 incomplete trajectory (error)."""
    n = off.shape[0] - 1
    jc = np.empty(n, np.int64)
    pos = np.zeros(n, np.bool_)
    rs = np.empty(n, np.int64)
    err = 0
    for i in range(n):
        a, b = off[i], off[i + 1]
        done = False
        last = -1
        for j in range(a, b):
            if (flags[j] & 1) == 0 and (flags[j] & bit) == 0:
                continue
            last = j
            if p[j] >= high:
                jc[i] = j
                pos[i] = True
                rs[i] = 0
                done = True
                break
            if P[j] >= E[i]:
                jc[i] = j
                pos[i] = p[j] >= low
                rs[i] = 1
                done = True
                break
            lim = S[i] + mw
            if lim > E[i]:
                lim = E[i]
            if P[j] < lim:
                continue
            if w[j] > 0 and p[j] >= floor:
                continue
            jc[i] = j
            pos[i] = p[j] >= low
            rs[i] = 2
            done = True
            break
        if not done:
            jc[i] = last if last >= 0 else a
            pos[i] = False
            rs[i] = 4
            err += 1
    return jc, pos, rs, err


@njit(cache=True)
def _walk(U, t_dec, pos, cooldown, positive_only, novel_ok, require_novel):
    """Visit candidate starts in time order. U: sorted arrival seconds; t_dec/pos: decision for a
    candidate starting at U[k]. Returns visited indices."""
    n = U.shape[0]
    out = np.empty(n, np.int64)
    m = 0
    k = 0
    while k < n:
        out[m] = k
        m += 1
        td = t_dec[k]
        if pos[k] or not positive_only:
            thr = td + cooldown
            # first U >= thr and > td
            lo, hi = k + 1, n
            while lo < hi:
                mid = (lo + hi) // 2
                if U[mid] < thr or U[mid] <= td:
                    lo = mid + 1
                else:
                    hi = mid
            nk = lo
        else:
            lo, hi = k + 1, n
            while lo < hi:
                mid = (lo + hi) // 2
                if U[mid] <= td:
                    lo = mid + 1
                else:
                    hi = mid
            nk = lo
            if require_novel:
                while nk < n and not novel_ok[nk]:
                    nk += 1
        if nk <= k:
            nk = k + 1
        k = nk
    return out[:m]


def _rolling_q(d):
    if len(d) == 0:
        return np.zeros(0)
    return pd.Series(d).rolling(QWIN, min_periods=1).quantile(QPCT, interpolation="linear").to_numpy()


# ============================================================================ stream
class Entity:
    pass


class Stream:
    def __init__(self, rep: pd.DataFrame, hist_mode="exact"):
        rep = rep.reset_index(drop=True)
        self.rep = rep
        self.hist_mode = hist_mode
        self.scenario = rep.scenario.iat[0] if len(rep) else None
        at = np.ceil(rep.arrival_time.to_numpy() - 1e-9).astype(np.int64)
        self.obs_end = int(at.max()) if len(at) else 0
        src = rep.source.map({s: i for i, s in enumerate(SOURCE_ORDER)}).to_numpy().astype(np.int64)
        cat = pd.factorize(rep.category)[0].astype(np.int64)
        self.categories = rep.category.to_numpy()
        sev = np.nan_to_num(rep.severity.to_numpy(dtype=float), nan=-1.0)
        lat = rep.arrival_time.to_numpy() - rep.event_time.to_numpy()
        et = rep.event_time.to_numpy()
        order = np.argsort(at, kind="stable")
        self.g_at, self.g_q = [], []
        for k in range(NS):
            m = order[src[order] == k]
            self.g_at.append(at[m])
            self.g_q.append(_rolling_q(lat[m]))
        self.p_at = at[order]
        self.p_q = _rolling_q(lat[order])
        self.entities = {}
        for name, idx in rep.groupby("entity").indices.items():
            idx = np.asarray(idx)
            idx = idx[np.lexsort((rep.arrival_time.to_numpy()[idx], at[idx]))]
            e = Entity()
            e.name, e.rows = name, idx
            e.at, e.src, e.cat, e.sev, e.lat, e.et = at[idx], src[idx], cat[idx], sev[idx], lat[idx], et[idx]
            n = len(idx)
            cnt = np.zeros((n + 1, NS), np.int64)
            cnt[1:][np.arange(n), e.src] = 1
            e.cnt = np.cumsum(cnt, axis=0)
            valid = e.sev >= 0
            e.cum_lat = np.concatenate([[0.0], np.cumsum(e.lat)])
            e.cum_sev = np.concatenate([[0.0], np.cumsum(np.where(valid, e.sev, 0.0))])
            e.cum_sevn = np.concatenate([[0], np.cumsum(valid)])
            # previous position of same category (for exact range-distinct)
            prev = np.full(n, -1, np.int64)
            last = {}
            for j, c in enumerate(e.cat):
                if c in last:
                    prev[j] = last[c]
                last[c] = j
            e.prev = prev
            # novel: category not seen on the entity within the previous NOVEL_GAP seconds
            pa = np.where(prev >= 0, e.at[np.maximum(prev, 0)], -10 ** 12)
            e.novel = (e.at - pa) > NOVEL_GAP
            e.rm_sev = RangeMax(e.sev)
            e.rm_lat = RangeMax(e.lat)
            e.rm_et = RangeMax(e.et)
            e.src_at = [e.at[e.src == k] for k in range(NS)]
            if hist_mode == "stale":  # v1 semantics: values anchored at each arrival
                hn = np.zeros(n, np.int64)
                counts, lo = {}, 0
                for i in range(n):
                    counts[e.cat[i]] = counts.get(e.cat[i], 0) + 1
                    while e.at[lo] <= e.at[i] - HIST:
                        counts[e.cat[lo]] -= 1
                        if counts[e.cat[lo]] == 0:
                            del counts[e.cat[lo]]
                        lo += 1
                    hn[i] = len(counts)
                e.stale_ncat = hn
            # unique arrival seconds (candidate starts)
            e.U, e.Ui = np.unique(e.at, return_index=True)
            nov_sec = np.zeros(len(e.U), bool)
            sec_id = np.searchsorted(e.U, e.at)
            np.logical_or.at(nov_sec, sec_id, e.novel)
            e.U_novel = nov_sec
            e.pos = None
            self.entities[name] = e

    def set_risk(self, risk_map, prior):
        for e in self.entities.values():
            r = np.array([risk_map.get(x, prior) for x in self.categories[e.rows]], np.float64)
            e.risk = r
            e.cum_risk = np.concatenate([[0.0], np.cumsum(r)])
            e.rm_risk = RangeMax(r)
            if self.hist_mode == "stale":
                e.stale_maxrisk = pd.Series(r, index=pd.to_datetime(e.at, unit="s")).rolling(f"{HIST}s").max().to_numpy()
            # block-based decayed sums (blocks of 3600 s > HIST so a window spans <= 2 blocks)
            blk = (e.at // 3600) * 3600
            base = np.exp((e.at - blk) / TAU)
            e.blk = blk
            e.acc = {"risk": np.concatenate([[0.0], np.cumsum(r * base)]),
                     "novel": np.concatenate([[0.0], np.cumsum(r * e.novel * base)])}
            for k in range(NS):
                e.acc[f"src{k}"] = np.concatenate([[0.0], np.cumsum(r * (e.src == k) * base)])

    def attach_labels(self, labels: pd.DataFrame, stage_codes: dict):
        lab = labels.reindex(self.rep.alert_id.to_numpy())
        status = lab.label_status.to_numpy()
        stg = lab.stage_id.map(stage_codes).fillna(-1).astype(np.int64).to_numpy()
        for e in self.entities.values():
            st = status[e.rows]
            e.pos = st == "known_positive"
            e.cum_pos = np.concatenate([[0], np.cumsum(e.pos)])
            e.cum_neg = np.concatenate([[0], np.cumsum(st == "known_negative")])
            e.cum_unk = np.concatenate([[0], np.cumsum(st == "unknown")])
            e.stage = stg[e.rows]

    # ------------------------------------------------------------------ batch features
    def _acc(self, e, key, lo_h, hi, P):
        C = e.acc[key]
        out = np.zeros(len(P))
        m = hi > lo_h
        if not m.any():
            return out
        b2 = (P // 3600) * 3600
        split = np.searchsorted(e.at, b2, "left")  # first index in block of P
        split = np.clip(split, lo_h, hi)
        # part in previous block(s): indices [lo_h, split)
        s1 = C[split] - C[lo_h]
        b1 = b2 - 3600
        out += np.where(split > lo_h, s1 * np.exp((b1 - P) / TAU), 0.0)
        s2 = C[hi] - C[split]
        out += np.where(hi > split, s2 * np.exp((b2 - P) / TAU), 0.0)
        return np.where(m, out, 0.0)

    def features_batch(self, e, lo, s, P):
        """Rows: candidate with first evidence index lo (arrival second s) evaluated at time P."""
        lo = np.asarray(lo, np.int64)
        s = np.asarray(s, np.int64)
        P = np.asarray(P, np.int64)
        at = e.at
        hi = np.searchsorted(at, P, "right")
        lo_h = np.searchsorted(at, P - HIST, "right")
        lo_x = np.searchsorted(at, P - EXPECT_WIN, "right")
        ev_cnt = e.cnt[hi] - e.cnt[lo]
        ev_n = ev_cnt.sum(1)
        h_cnt = e.cnt[hi] - e.cnt[lo_h]
        h_n = h_cnt.sum(1)
        ev_ncat = _range_distinct(e.prev, lo, hi)
        ev_max_sev = e.rm_sev.query(lo, hi, -1.0)
        nsev = e.cum_sevn[hi] - e.cum_sevn[lo]
        ev_mean_sev = np.where(nsev > 0, (e.cum_sev[hi] - e.cum_sev[lo]) / np.maximum(nsev, 1), -1.0)
        ev_max_risk = e.rm_risk.query(lo, hi, 0.0)
        ev_mean_risk = (e.cum_risk[hi] - e.cum_risk[lo]) / np.maximum(ev_n, 1)
        ev_mean_lat = (e.cum_lat[hi] - e.cum_lat[lo]) / np.maximum(ev_n, 1)
        ev_max_lat = e.rm_lat.query(lo, hi, 0.0)
        ev_stale = np.where(ev_n > 0, P - e.rm_et.query(lo, hi, 0.0), 0.0)
        age = (P - s).astype(float)
        if self.hist_mode == "exact":
            hist_ncat = _range_distinct(e.prev, lo_h, hi)
            hist_maxrisk = e.rm_risk.query(lo_h, hi, 0.0)
        else:
            last = np.maximum(hi - 1, 0)
            ok = (hi > 0) & (at[last] > P - HIST)
            hist_ncat = np.where(ok, e.stale_ncat[last], 0)
            hist_maxrisk = np.where(ok, e.stale_maxrisk[last], 0.0)
        hist_mean_lat = (e.cum_lat[hi] - e.cum_lat[lo_h]) / np.maximum(h_n, 1)
        R = len(P)
        ent_sil = np.full((R, NS), SIL_CAP)
        glob_sil = np.full((R, NS), SIL_CAP)
        q = np.zeros((R, NS))
        for j in range(NS):
            sa = e.src_at[j]
            if len(sa):
                ix = np.searchsorted(sa, P, "right") - 1
                ent_sil[:, j] = np.where(ix >= 0, np.minimum(P - sa[np.maximum(ix, 0)], SIL_CAP), SIL_CAP)
            ga = self.g_at[j]
            if len(ga):
                ix = np.searchsorted(ga, P, "right") - 1
                glob_sil[:, j] = np.where(ix >= 0, np.minimum(P - ga[np.maximum(ix, 0)], SIL_CAP), SIL_CAP)
                q[:, j] = np.where(ix >= 0, self.g_q[j][np.maximum(ix, 0)], 0.0)
        expected = (e.cnt[hi] - e.cnt[lo_x]) > 0
        missing = expected & (ev_cnt == 0)
        n_missing = missing.sum(1)
        w_dafac = np.maximum(0.0, np.max(np.where(missing, q - age[:, None], 0.0), axis=1))
        if len(self.p_at):
            ixp = np.searchsorted(self.p_at, P, "right") - 1
            qp = np.where(ixp >= 0, self.p_q[np.maximum(ixp, 0)], 0.0)
        else:
            qp = np.zeros(R)
        acc = [self._acc(e, "risk", lo_h, hi, P), self._acc(e, "novel", lo_h, hi, P)] + \
              [self._acc(e, f"src{k}", lo_h, hi, P) for k in range(NS)]
        X = np.column_stack([
            age, np.log1p(ev_n), np.log1p(ev_cnt), (ev_cnt > 0).astype(float), ev_ncat, ev_max_sev, ev_mean_sev,
            ev_max_risk, ev_mean_risk, ev_mean_lat, ev_max_lat, ev_stale, np.log1p(h_n), np.log1p(h_cnt),
            hist_ncat, hist_maxrisk, hist_mean_lat, ent_sil, glob_sil, q, w_dafac, n_missing,
            np.log1p(np.column_stack(acc))]).astype(np.float32)
        aux = {"hi": hi, "w_dafac": w_dafac, "n_missing": n_missing, "w_pooled": np.maximum(0.0, qp - age),
               "w_pooled_missing": np.where(n_missing > 0, np.maximum(0.0, qp - age), 0.0)}
        return X, aux

    # ------------------------------------------------------------------ fixed snapshots
    def snapshots(self, offsets=(0, 30, 60, 120, 300, 600, 900, 1800), seg=1800):
        """Fixed segmentation shared by training targets and AUPRC (policy-free).
        Returns X, y_pos (known-positive evidence arrived), unk_only flag, meta(start, offset)."""
        Xs, ys, us, meta = [], [], [], []
        off = np.asarray(offsets, np.int64)
        for e in self.entities.values():
            starts = []
            i, n = 0, len(e.at)
            while i < n:
                starts.append(i)
                i = int(np.searchsorted(e.at, e.at[i] + seg + COOLDOWN, "left"))
            if not starts:
                continue
            st = np.array(starts)
            lo = np.repeat(st, len(off))
            s = e.at[lo]
            P = s + np.tile(off, len(st))
            X, aux = self.features_batch(e, lo, s, P)
            Xs.append(X)
            if e.pos is not None:
                hi = aux["hi"]
                npos = e.cum_pos[hi] - e.cum_pos[lo]
                nunk = e.cum_unk[hi] - e.cum_unk[lo]
                ys.append(npos > 0)
                us.append((npos == 0) & (nunk > 0))
            meta.append(np.column_stack([s, P - s]))
        if not Xs:
            z = np.zeros(0, bool)
            return np.zeros((0, len(ALL_FEATURES)), np.float32), z, z, np.zeros((0, 2))
        return np.vstack(Xs), np.concatenate(ys), np.concatenate(us), np.vstack(meta)


# ============================================================================ cached candidates
class CandidateCache:
    """Scores for every possible candidate start of every entity, under one model and budget.
    Caches (s, t)-keyed scores only; lifecycles are re-simulated per parameter setting."""

    def __init__(self, stream, scorer, budget, deadline_mode="exact", need_first=True, need_end=False,
                 traj_waits=(), max_high=0.9, min_wait_p=0.0, min_waits=()):
        self.st, self.B, self.mode = stream, int(budget), deadline_mode
        self.min_waits = tuple(sorted({int(m) for m in min_waits if int(m) > 0}))
        if any(m > self.B for m in self.min_waits):
            raise ValueError("min_wait_s must satisfy 0 <= min_wait_s <= budget")
        if self.min_waits and self.mode != "exact":
            raise ValueError("minimum windows require exact deadline mode")
        self.data = {}
        for name, e in stream.entities.items():
            d = {"U": e.U.astype(np.int64), "Ui": e.Ui.astype(np.int64)}
            U, Ui = d["U"], d["Ui"]
            end = self._end(U)
            d["end"], d["trunc"] = end, end < self._nominal_end(U)
            if need_first:
                X, aux = stream.features_batch(e, Ui, U, U)
                d["p0"], d["aux0"] = scorer(X), aux
            if need_end:
                X, aux = stream.features_batch(e, Ui, U, end)
                d["pend"], d["hi_end"] = scorer(X), aux["hi"]
            if traj_waits or self.min_waits:
                d["traj"] = self._trajectories(e, d, scorer, traj_waits, max_high, min_wait_p)
            self.data[name] = d

    def _nominal_end(self, U):
        if self.mode == "exact":
            return U + self.B
        return -(-(U + self.B) // TIMER) * TIMER  # v1: timeout rounded up to the next tick

    def _end(self, U):
        return np.minimum(self._nominal_end(U), self.st.obs_end)

    def _points(self, e, s, i, end):
        if self.B <= 0:
            return np.array([s], np.int64)
        if self.mode == "exact":
            j = int(np.searchsorted(e.at, end, "right"))
            ticks = np.arange((s // TIMER + 1) * TIMER, end, TIMER, dtype=np.int64)
            pts = np.unique(np.concatenate([[s], e.at[i:j], ticks, [end]]))
        else:
            j = int(np.searchsorted(e.at, s + self.B, "left"))
            ticks = np.arange((s // TIMER + 1) * TIMER, end + 1, TIMER, dtype=np.int64)
            pts = np.unique(np.concatenate([[s], e.at[i:j], ticks]))
            pts = pts[pts <= end]
            if pts[-1] < end:
                pts = np.append(pts, end)
        return pts

    def _build_points(self, U, Ui, idx, horizon, end):
        """Vectorized exact-mode points for starts idx up to horizon (<= end):
        base = {s} U arrival seconds <= horizon U ticks in (s, end) with tick <= horizon U {end if horizon==end};
        extra bit (1<<(k+1)) marks the exact point s+min_waits[k] (< end, <= horizon). Returns cid, P, flags."""
        s0, h, en = U[idx], horizon, end[idx]
        jx = np.searchsorted(U, h, "right")
        na = jx - idx
        ft = (s0 // TIMER + 1) * TIMER
        lim = np.minimum(en - 1, h)  # ticks strictly < end and <= horizon
        nt = np.maximum(0, (lim - ft) // TIMER + 1)
        nt = np.where(lim >= ft, nt, 0)
        cid_a = np.repeat(np.arange(len(idx)), na)
        pa = U[np.repeat(idx, na) + (np.arange(na.sum()) - np.repeat(np.cumsum(na) - na, na))]
        cid_t = np.repeat(np.arange(len(idx)), nt)
        pt = np.repeat(ft, nt) + TIMER * (np.arange(nt.sum()) - np.repeat(np.cumsum(nt) - nt, nt))
        full = h >= en
        cid_e = np.nonzero(full)[0]
        parts_c = [cid_a, cid_t, np.arange(len(idx)), cid_e]
        parts_p = [pa, pt, s0, en[cid_e]]
        parts_f = [np.ones(len(pa), np.int64), np.ones(len(pt), np.int64), np.ones(len(idx), np.int64),
                   np.ones(len(cid_e), np.int64)]
        for k, m in enumerate(self.min_waits):
            pm = s0 + m
            ok = (pm < en) & (pm <= h)
            c = np.nonzero(ok)[0]
            parts_c.append(c)
            parts_p.append(pm[c])
            parts_f.append(np.full(len(c), 1 << (k + 1), np.int64))
        cid = np.concatenate(parts_c)
        Pall = np.concatenate(parts_p).astype(np.int64)
        fl = np.concatenate(parts_f)
        o = np.lexsort((Pall, cid))
        cid, Pall, fl = cid[o], Pall[o], fl[o]
        newgrp = np.ones(len(cid), bool)
        newgrp[1:] = (cid[1:] != cid[:-1]) | (Pall[1:] != Pall[:-1])
        g = np.cumsum(newgrp) - 1
        flags = np.zeros(g[-1] + 1 if len(g) else 0, np.int64)
        np.bitwise_or.at(flags, g, fl)
        return cid[newgrp], Pall[newgrp], flags

    def _score_rows(self, e, U, Ui, idx, cid, P, scorer):
        X, aux = self.st.features_batch(e, Ui[idx][cid], U[idx][cid], P)
        return scorer(X), aux

    def _trajectories(self, e, d, scorer, waits, max_high, min_wait_p):
        U, Ui, end = d["U"], d["Ui"], d["end"]
        p0, aux0 = d["p0"], d["aux0"]
        need = np.zeros(len(U), bool)
        for w in waits:
            w0 = np.maximum(0.0, end - U).astype(float) if w == "budget" else aux0[w]
            need |= (w0 > 0) & (p0 < max_high) & (p0 >= min_wait_p) & (U < end)
        if not self.min_waits:
            return self._trajectories_v2(e, d, scorer, np.nonzero(need)[0])
        # V3: every start that is not released/decided at s must wait through a forced window
        # any start not decided at its first point may need to wait (incl. never-emit, where high > 1)
        need_mw = (U < end) & ~need
        full_idx = np.nonzero(need)[0]
        part_idx = np.nonzero(need_mw)[0]
        hmax = max(self.min_waits)
        wkeys = [w for w in ("w_dafac", "w_pooled", "w_pooled_missing") if w in waits] or ["w_dafac"]
        pieces = {}
        if len(part_idx):
            h = np.minimum(U[part_idx] + hmax, end[part_idx])
            cid, P, fl = self._build_points(U, Ui, part_idx, h, end)
            pp, aux = self._score_rows(e, U, Ui, part_idx, cid, P, scorer)
            own = np.bincount(cid, minlength=len(part_idx))
            off = np.concatenate([[0], np.cumsum(own)])
            complete = h >= end[part_idx]
            wany = np.zeros(len(P), bool)
            for w in wkeys:
                wany |= aux[w] > 0
            cont = np.zeros(len(part_idx), bool)
            ar = np.arange(len(P))
            for k in range(len(self.min_waits)):
                valid = ((fl & 1) > 0) | ((fl & (1 << (k + 1))) > 0)
                lastv = np.maximum.reduceat(np.where(valid, ar, -1), off[:-1])
                okr = lastv >= 0
                cont |= okr & wany[np.maximum(lastv, 0)]  # conservative: continue whenever a wait signal is active
            cont &= ~complete
            keep = ~cont
            # keep partial trajectories that provably decide within the horizon
            rows_keep = np.repeat(keep, own)
            sub = {"cid": np.searchsorted(np.nonzero(keep)[0], cid[rows_keep]), "P": P[rows_keep], "fl": fl[rows_keep],
                   "p": pp[rows_keep], "aux": {k2: v[rows_keep] for k2, v in aux.items()},
                   "idx": part_idx[keep], "complete": complete[keep]}
            pieces["part"] = sub
            full_idx = np.union1d(full_idx, part_idx[cont])
        if len(full_idx):
            cid, P, fl = self._build_points(U, Ui, full_idx, end[full_idx], end)
            pp, aux = self._score_rows(e, U, Ui, full_idx, cid, P, scorer)
            pieces["full"] = {"cid": cid, "P": P, "fl": fl, "p": pp, "aux": aux, "idx": full_idx,
                              "complete": np.ones(len(full_idx), bool)}
        # merge pieces ordered by start index (rows within a start already sorted by P)
        if not pieces:
            return {"idx": np.zeros(0, np.int64)}
        key = np.concatenate([pc["idx"][pc["cid"]] for pc in pieces.values()])
        Pc = np.concatenate([pc["P"] for pc in pieces.values()]).astype(np.int64)
        o = np.lexsort((Pc, key))
        def cat(f):
            return np.concatenate([f(pc) for pc in pieces.values()])[o]
        t = {}
        t["P"] = Pc[o]
        t["p"] = cat(lambda pc: pc["p"])
        t["flags"] = cat(lambda pc: pc["fl"]).astype(np.int64)
        t["hi"] = cat(lambda pc: pc["aux"]["hi"]).astype(np.int64)
        for w in ("w_dafac", "w_pooled", "w_pooled_missing"):
            t[w] = cat(lambda pc, w=w: pc["aux"][w])
        t["n_missing"] = cat(lambda pc: pc["aux"]["n_missing"])
        ks = key[o]
        t["idx"], own_all = np.unique(ks, return_counts=True)
        comp = {int(i): bool(c) for pc in pieces.values() for i, c in zip(pc["idx"], pc["complete"])}
        comp_all = [comp[int(i)] for i in t["idx"]]
        own_all = np.array(own_all, np.int64)
        t["off"] = np.concatenate([[0], np.cumsum(own_all)]).astype(np.int64)
        t["end_row"] = np.repeat(end[t["idx"]], own_all)
        t["budget"] = np.maximum(0.0, t["end_row"] - t["P"]).astype(float)
        t["complete"] = np.array(comp_all, bool)
        return t

    def _trajectories_v2(self, e, d, scorer, idx):
        U, Ui, end = d["U"], d["Ui"], d["end"]
        t = {"idx": idx}
        if len(idx) and self.mode == "exact" and self.B > 0:
            # vectorized: points = U[k..j] (arrival seconds <= end) U ticks in (s, end) U {end}
            s0, en = U[idx], end[idx]
            jx = np.searchsorted(U, en, "right")
            na = jx - idx
            ft = (s0 // TIMER + 1) * TIMER
            nt = np.maximum(0, -(-(en - ft) // TIMER))
            cid_a = np.repeat(np.arange(len(idx)), na)
            pa = U[np.repeat(idx, na) + (np.arange(na.sum()) - np.repeat(np.cumsum(na) - na, na))]
            cid_t = np.repeat(np.arange(len(idx)), nt)
            pt = np.repeat(ft, nt) + TIMER * (np.arange(nt.sum()) - np.repeat(np.cumsum(nt) - nt, nt))
            cid = np.concatenate([cid_a, cid_t, np.arange(len(idx))])
            Pall = np.concatenate([pa, pt, en]).astype(np.int64)
            o = np.lexsort((Pall, cid))
            cid, Pall = cid[o], Pall[o]
            keep = np.ones(len(cid), bool)
            keep[1:] = (cid[1:] != cid[:-1]) | (Pall[1:] != Pall[:-1])
            keep &= Pall <= en[cid]
            cid, P = cid[keep], Pall[keep]
            own = np.bincount(cid, minlength=len(idx))
            lo, s = Ui[idx][cid], U[idx][cid]
        elif len(idx):
            lo_l, s_l, P_l, own = [], [], [], []
            for k in idx:
                pts = self._points(e, int(U[k]), int(Ui[k]), int(end[k]))
                lo_l.append(np.full(len(pts), Ui[k]))
                s_l.append(np.full(len(pts), U[k]))
                P_l.append(pts)
                own.append(len(pts))
            lo, s, P = np.concatenate(lo_l), np.concatenate(s_l), np.concatenate(P_l)
        if len(idx):
            X, aux = self.st.features_batch(e, lo, s, P)
            t["P"], t["p"], t["hi"] = P, scorer(X), aux["hi"]
            for w in ("w_dafac", "w_pooled", "w_pooled_missing"):
                t[w] = aux[w]
            t["end_row"] = np.repeat(end[idx], own)
            t["budget"] = np.maximum(0.0, t["end_row"] - P).astype(float)
            t["off"] = np.concatenate([[0], np.cumsum(own)]).astype(np.int64)
            t["n_missing"] = aux["n_missing"]
            t["flags"] = np.ones(len(P), np.int64)
            t["complete"] = np.ones(len(idx), bool)
        return t

    # ------------------------------------------------------------------ decisions per start
    def decisions(self, name, kind, low=0.0, high=1.01, wait="w_dafac", floor=0.0, mw=0):
        """Return arrays over all starts of entity: t_dec, pos, hi(evidence end), reason, waited, score.
        waited := decision time > start (actual waiting, V3 correction)."""
        d = self.data[name]
        U, end = d["U"], d["end"]
        n = len(U)
        if kind == "minwait":
            return self._decisions_mw(d, low, high, wait, floor, int(mw))
        if kind == "immediate":
            pos = d["p0"] >= low
            return U.copy(), pos, d["aux0"]["hi"], np.full(n, 2), np.zeros(n, bool), d["p0"]
        if kind == "fixed_wait":
            pos = d["pend"] >= low
            rs = np.where(d["trunc"], 3, 1)
            return end.copy(), pos, d["hi_end"], rs, end > U, d["pend"]
        # adaptive / evidence-aware
        p0, aux0 = d["p0"], d["aux0"]
        w0 = np.maximum(0.0, end - U).astype(float) if wait == "budget" else aux0[wait]
        t_dec = U.copy()
        hi = aux0["hi"].copy()
        sc = p0.copy()
        pos = p0 >= low
        rs = np.full(n, 2)
        rs[p0 >= high] = 0
        pos[p0 >= high] = True
        waited = np.zeros(n, bool)
        thr = floor if kind == "evidence" else low
        cand = (p0 < high) & (w0 > 0) & (p0 >= thr) & (U < end)
        t = d.get("traj", {"idx": np.zeros(0, np.int64)})
        if cand.any():
            ti = t["idx"]
            loc = np.searchsorted(ti, np.nonzero(cand)[0])
            ok = (loc < len(ti)) & (ti[np.minimum(loc, max(len(ti) - 1, 0))] == np.nonzero(cand)[0]) if len(ti) else np.zeros(cand.sum(), bool)
            if not ok.all():
                raise RuntimeError("trajectory cache missing a candidate that must wait (bug)")
            sel = loc
            off = t["off"]
            offs = np.concatenate([off[sel][:, None], off[sel + 1][:, None]], axis=1)
            o2 = np.empty(len(sel) + 1, np.int64)
            # build compact offset table for selected rows
            lens = offs[:, 1] - offs[:, 0]
            o2[0] = 0
            o2[1:] = np.cumsum(lens)
            take = np.concatenate([np.arange(a, b) for a, b in offs]) if len(offs) else np.zeros(0, np.int64)
            # V2 kinds use only base evaluation points (exclude V3 exact min-window points)
            basem = (t["flags"][take] & 1) > 0
            if not basem.all():
                grp = np.repeat(np.arange(len(sel)), lens)
                take = take[basem]
                lens = np.bincount(grp[basem], minlength=len(sel))
                o2[1:] = np.cumsum(lens)
            if not t["complete"][sel].all():
                raise RuntimeError("V2 policy reached an incomplete V3 trajectory (bug)")
            wv = t["budget"] if wait == "budget" else t[wait]
            jc, ps, r = _decide_traj(o2, t["P"][take], t["p"][take], wv[take], end[np.nonzero(cand)[0]],
                                     1 if kind == "evidence" else 0, low, high, floor)
            gj = take[jc]
            ci = np.nonzero(cand)[0]
            t_dec[ci] = t["P"][gj]
            hi[ci] = t["hi"][gj]
            sc[ci] = t["p"][gj]
            pos[ci] = ps
            r = np.where((r == 1) & d["trunc"][ci], 3, r)
            rs[ci] = r
        waited = t_dec > U
        return t_dec, pos, hi, rs, waited, sc

    def _decisions_mw(self, d, low, high, wait, floor, mw):
        if mw < 0 or mw > self.B:
            raise ValueError("min_wait_s must satisfy 0 <= min_wait_s <= budget")
        if mw > 0 and mw not in self.min_waits:
            raise ValueError(f"cache was not built with min_wait {mw}")
        U, end = d["U"], d["end"]
        n = len(U)
        p0, aux0 = d["p0"], d["aux0"]
        w0 = aux0[wait]
        t_dec = U.copy()
        hi = aux0["hi"].copy()
        sc = p0.copy()
        rel = p0 >= high
        atend = (~rel) & (U >= end)
        pos = np.where(rel, True, p0 >= low)
        rs = np.where(rel, 0, np.where(atend, 1, 2))
        if mw > 0:
            cand = (~rel) & (~atend)
        else:
            cand = (~rel) & (~atend) & (w0 > 0) & (p0 >= floor)
        t = d.get("traj", {"idx": np.zeros(0, np.int64)})
        ci = np.nonzero(cand)[0]
        if len(ci):
            ti = t["idx"]
            loc = np.searchsorted(ti, ci)
            if len(ti) == 0 or not (loc < len(ti)).all() or not (ti[np.minimum(loc, len(ti) - 1)] == ci).all():
                raise RuntimeError("trajectory cache missing a candidate that must wait (bug)")
            off = t["off"]
            a0, b0 = off[loc], off[loc + 1]
            lens = b0 - a0
            o2 = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
            take = (np.repeat(a0 - o2[:-1], lens) + np.arange(lens.sum())).astype(np.int64)
            bit = (1 << (self.min_waits.index(mw) + 1)) if mw > 0 else 0
            jc, ps, r, err = _decide_mw(o2, t["P"][take], t["p"][take], t[wait][take], t["flags"][take], bit,
                                        end[ci], U[ci], mw, low, high, floor, t["complete"][loc])
            if err:
                raise RuntimeError(f"{err} candidates ran past an incomplete trajectory (bug)")
            gj = take[jc]
            t_dec[ci] = t["P"][gj]
            hi[ci] = t["hi"][gj]
            sc[ci] = t["p"][gj]
            pos[ci] = ps
            rs[ci] = np.where((r == 1) & d["trunc"][ci], 3, r)
        rs = np.where((rs == 1) & d["trunc"], 3, rs)
        waited = t_dec > U
        return t_dec, pos, hi, rs, waited, sc

    def run(self, kind, low=0.0, high=1.01, wait="w_dafac", floor=0.0, cooldown=COOLDOWN,
            cooldown_mode="positive", reopen="any", mw=0):
        """Fresh lifecycle simulation for one parameter setting. Returns candidate table."""
        out = {k: [] for k in ("entity", "start", "decision_time", "positive", "score", "ev_lo", "ev_hi",
                               "reason", "waited", "end")}
        for name, d in self.data.items():
            t_dec, pos, hi, rs, waited, sc = self.decisions(name, kind, low, high, wait, floor, mw)
            vis = _walk(d["U"], t_dec, pos, int(cooldown), cooldown_mode == "positive", d.get("nov", self.st.entities[name].U_novel),
                        reopen == "novel")
            out["entity"].append(np.full(len(vis), name, dtype=object))
            out["start"].append(d["U"][vis])
            out["decision_time"].append(t_dec[vis])
            out["positive"].append(pos[vis])
            out["score"].append(sc[vis])
            out["ev_lo"].append(d["Ui"][vis])
            out["ev_hi"].append(hi[vis])
            out["reason"].append(rs[vis])
            out["waited"].append(waited[vis])
            out["end"].append(d["end"][vis])
        return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}


REASONS = {0: "high_score", 1: "deadline", 2: "no_wait", 3: "horizon_truncated", 4: "error_incomplete"}


# ============================================================================ slow reference
def reference_simulate(stream, scorer, kind, budget, low=0.0, high=1.01, wait="w_dafac", floor=0.0,
                       cooldown=COOLDOWN, cooldown_mode="positive", deadline_mode="exact", reopen="any", mw=0):
    """Independent per-candidate event loop (slow). Used only to test CandidateCache.run."""
    cc = CandidateCache.__new__(CandidateCache)
    cc.st, cc.B, cc.mode = stream, int(budget), deadline_mode
    rows = []
    for name, e in stream.entities.items():
        at, n = e.at, len(e.at)
        i = 0
        while i < n:
            s = int(at[i])
            end = int(cc._end(np.array([s]))[0])
            if kind == "immediate" or budget <= 0:
                P = np.array([s])
            else:
                P = cc._points(e, s, i, end)
                if kind == "minwait" and mw > 0 and s + mw < end:
                    P = np.unique(np.append(P, s + mw))
            X, aux = stream.features_batch(e, np.full(len(P), i), np.full(len(P), s), P)
            p = scorer(X)
            if kind == "immediate":
                j, pos = 0, p[0] >= low
            elif kind == "fixed_wait":
                j = len(P) - 1
                pos = p[j] >= low
            elif kind == "minwait":
                w = aux[wait]
                j, pos = len(P) - 1, False
                for jj in range(len(P)):
                    if p[jj] >= high:
                        j, pos = jj, True
                        break
                    if P[jj] >= end:
                        j, pos = jj, p[jj] >= low
                        break
                    if P[jj] < min(s + mw, end):
                        continue
                    if w[jj] > 0 and p[jj] >= floor:
                        continue
                    j, pos = jj, p[jj] >= low
                    break
            else:
                w = np.maximum(0.0, end - P).astype(float) if wait == "budget" else aux[wait]
                j = len(P) - 1
                pos = p[j] >= low
                for jj in range(len(P)):
                    if p[jj] >= high:
                        j, pos = jj, True
                        break
                    thr = floor if kind == "evidence" else low
                    if not ((P[jj] < end) and (w[jj] > 0) and (p[jj] >= thr)):
                        j, pos = jj, p[jj] >= low
                        break
            t_dec = int(P[j])
            rows.append((name, s, t_dec, bool(pos), int(aux["hi"][j])))
            if pos or cooldown_mode == "all":
                nxt = int(np.searchsorted(at, t_dec + cooldown, "left"))
                nxt = max(nxt, int(np.searchsorted(at, t_dec, "right")))
            else:
                nxt = int(np.searchsorted(at, t_dec, "right"))
                if reopen == "novel":
                    while nxt < n:
                        sec = at[nxt]
                        a, b = np.searchsorted(at, sec, "left"), np.searchsorted(at, sec, "right")
                        if e.novel[a:b].any():
                            break
                        nxt = int(b)
            assert nxt > i
            i = nxt
    return pd.DataFrame(rows, columns=["entity", "start", "decision_time", "positive", "ev_hi"])
