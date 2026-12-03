import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import engine as v1  # noqa: E402
from engine2 import (COOLDOWN, HIST, TIMER, ALL_FEATURES, CandidateCache, RangeMax, Stream,  # noqa: E402
                     _range_distinct, reference_simulate)
from replay import replay  # noqa: E402

IX = {f: i for i, f in enumerate(ALL_FEATURES)}


def frame(rows):
    df = pd.DataFrame(rows, columns=["event_time", "source", "entity", "category"])
    df["alert_id"] = [f"a{i}" for i in range(len(df))]
    df["scenario"] = "toy"
    df["severity"] = 0.5
    df["event_time"] = df.event_time.astype(float)
    return df


def rand_frame(seed, n=300, ents=("h1", "h2"), span=6000):
    r = np.random.default_rng(seed)
    t = np.sort(r.integers(1_000_000, 1_000_000 + span, n))
    return frame([(int(t[i]), ["wazuh", "suricata", "aminer"][r.integers(3)], ents[r.integers(len(ents))],
                   f"C{r.integers(6)}") for i in range(n)])


def stream(df, hist_mode="exact", **kw):
    kw = {"mean_delay": 0.0, "loss": 0.0, "seed": 0, **kw}
    st = Stream(replay(df, **kw), hist_mode=hist_mode)
    st.set_risk({f"C{k}": 0.1 * k for k in range(6)}, 0.05)
    return st


def toy_scorer(X):
    """Deterministic function of features shared by v1 and v2 column layouts (first 25 columns)."""
    z = 1.3 * X[:, IX["ev_n"]] + 0.8 * X[:, IX["ev_max_risk"]] + 0.002 * X[:, IX["age"]] - 1.5
    return 1 / (1 + np.exp(-z))


def const(v):
    return lambda X: np.full(len(X), v)


class Kernels(unittest.TestCase):
    def test_range_distinct_and_max(self):
        r = np.random.default_rng(0)
        a = r.integers(0, 7, 500)
        prev = np.full(500, -1)
        last = {}
        for j, c in enumerate(a):
            prev[j] = last.get(c, -1)
            last[c] = j
        lo = r.integers(0, 500, 400)
        hi = np.minimum(500, lo + r.integers(0, 80, 400))
        got = _range_distinct(prev, lo, hi)
        ref = [len(set(a[l:h])) for l, h in zip(lo, hi)]
        np.testing.assert_array_equal(got, ref)
        v = r.random(500)
        rm = RangeMax(v)
        ref = [v[l:h].max() if h > l else -9 for l, h in zip(lo, hi)]
        np.testing.assert_allclose(rm.query(lo, hi, -9), ref)


class HistoryWindows(unittest.TestCase):
    def test_exact_window_expiry_and_boundaries(self):
        t0 = 1_000_020
        df = frame([(t0, "wazuh", "h", "C5"), (t0 + 10, "wazuh", "h", "C1")])
        st = stream(df)
        e = st.entities["h"]
        # P exactly t0+HIST: alert at t0 is OUT (left-open), t0+10 is in
        P = np.array([t0 + 10, t0 + HIST - 1, t0 + HIST, t0 + HIST + 10, t0 + HIST + 11])
        X, _ = st.features_batch(e, np.zeros(len(P), int), np.full(len(P), t0), P)
        np.testing.assert_array_equal(X[:, IX["hist_ncat"]], [2, 2, 1, 0, 0])
        np.testing.assert_allclose(X[:, IX["hist_max_risk"]], [0.5, 0.5, 0.1, 0.0, 0.0], rtol=1e-6)
        # v1 'stale' semantics keep expired evidence until the next arrival (documented bug)
        st1 = stream(df, hist_mode="stale")
        X1, _ = st1.features_batch(st1.entities["h"], np.zeros(len(P), int), np.full(len(P), t0), P)
        self.assertEqual(X1[2, IX["hist_ncat"]], 2)

    def test_brute_force_history_and_evidence(self):
        df = rand_frame(3, n=400)
        st = stream(df, mean_delay=200.0, loss=0.1, seed=4)
        r = np.random.default_rng(1)
        for name, e in st.entities.items():
            arr = np.ceil(st.rep.arrival_time.to_numpy()[e.rows] - 1e-9)
            cats = st.rep.category.to_numpy()[e.rows]
            risk = e.risk
            for _ in range(40):
                k = r.integers(len(e.U))
                s, lo = e.U[k], e.Ui[k]
                P = s + r.integers(0, 2500)
                X, aux = st.features_batch(e, [lo], [s], [P])
                hw = (arr > P - HIST) & (arr <= P)
                ev = (arr >= s) & (arr <= P)
                self.assertEqual(X[0, IX["hist_ncat"]], len(set(cats[hw])))
                self.assertAlmostEqual(float(X[0, IX["hist_max_risk"]]), risk[hw].max() if hw.any() else 0.0, places=5)
                self.assertEqual(X[0, IX["ev_ncat"]], len(set(cats[ev])))
                self.assertAlmostEqual(float(X[0, IX["ev_n"]]), np.log1p(ev.sum()), places=5)
                self.assertEqual(aux["hi"][0], int((arr <= P).sum()))

    def test_no_future_evidence(self):
        df = rand_frame(5, n=200, ents=("h1",))
        st = stream(df)
        e = st.entities["h1"]
        P = e.U[:50] + 400
        X, _ = st.features_batch(e, e.Ui[:50], e.U[:50], P)
        fut = frame([(int(P.max()) + 10 + i, "wazuh", "h1", "C3") for i in range(30)])
        fut["alert_id"] = "f" + fut.alert_id
        st2 = Stream(pd.concat([st.rep, replay(fut, 0.0, 0.0, 0)], ignore_index=True))
        st2.set_risk({f"C{k}": 0.1 * k for k in range(6)}, 0.05)
        e2 = st2.entities["h1"]
        X2, _ = st2.features_batch(e2, e2.Ui[:50], e2.U[:50], P)
        cols = [i for i, f in enumerate(ALL_FEATURES) if not f.startswith(("glob_sil", "q_"))]
        np.testing.assert_allclose(X[:, cols], X2[:, cols], rtol=1e-5)


class Lifecycle(unittest.TestCase):
    def run_cc(self, st, scorer, kind, B=900, **kw):
        cc = CandidateCache(st, scorer, B, kw.pop("deadline_mode", "exact"), need_first=True,
                            need_end=(kind == "fixed_wait"),
                            traj_waits=(("w_dafac", "w_pooled", "budget") if kind in ("adaptive", "evidence") else ()),
                            max_high=kw.get("high", 1.01), min_wait_p=0.0)
        return cc.run(kind, **kw)

    def test_negative_then_positive_within_cooldown_is_evaluated(self):
        df = frame([(1_000_000, "wazuh", "h", "C1"), (1_000_100, "wazuh", "h", "C5")])
        st = stream(df)
        sc = lambda X: np.where(X[:, IX["ev_max_risk"]] > 0.4, 0.9, 0.1)  # noqa: E731
        c = self.run_cc(st, sc, "immediate", low=0.5)
        self.assertEqual(list(c["positive"]), [False, True])
        c1 = CandidateCache(st, sc, 0, need_first=True).run("immediate", low=0.5, cooldown_mode="all")
        self.assertEqual(list(c1["positive"]), [False])  # v1 lifecycle hides the second alert

    def test_positive_suppresses_until_exact_expiry(self):
        t = 1_000_000
        df = frame([(t, "wazuh", "h", "C5"), (t + 299, "wazuh", "h", "C5"), (t + 300, "wazuh", "h", "C5"),
                    (t + 300, "aminer", "h", "C5")])
        st = stream(df)
        c = self.run_cc(st, const(0.9), "immediate", low=0.5)
        self.assertEqual(list(c["start"]), [t, t + 300])  # t+299 suppressed; exact expiry eligible
        e = st.entities["h"]
        self.assertEqual(int(c["ev_hi"][1] - c["ev_lo"][1]), 2)  # simultaneous arrivals consumed once
        self.assertEqual(int(c["ev_hi"].max()), len(e.at))

    def test_entities_independent(self):
        t = 1_000_000
        df = frame([(t, "wazuh", "a", "C5"), (t + 10, "wazuh", "b", "C5"), (t + 20, "wazuh", "a", "C5")])
        c = self.run_cc(stream(df), const(0.9), "immediate", low=0.5)
        d = pd.DataFrame(c)
        self.assertEqual(sorted(d[d.entity == "b"].start), [t + 10])
        self.assertEqual(sorted(d[d.entity == "a"].start), [t])

    def test_threshold_changes_trajectory(self):
        df = rand_frame(7, n=300, ents=("h1",), span=3000)
        st = stream(df)
        a = self.run_cc(st, toy_scorer, "immediate", low=0.2)
        b = self.run_cc(st, toy_scorer, "immediate", low=0.9)
        self.assertNotEqual(list(a["start"]), list(b["start"]))

    def test_fast_equals_reference(self):
        for seed in range(4):
            df = rand_frame(10 + seed, n=250)
            st = stream(df, mean_delay={"wazuh": 60.0, "suricata": 200.0, "aminer": 400.0}, loss=0.05, seed=seed)
            cases = [("immediate", {}), ("fixed_wait", {}),
                     ("adaptive", {"high": 0.9, "wait": "w_dafac"}), ("adaptive", {"high": 0.8, "wait": "w_pooled"}),
                     ("adaptive", {"high": 0.9, "wait": "budget"}), ("evidence", {"high": 0.85, "floor": 0.05})]
            for kind, kw in cases:
                for low in (0.3, 0.6):
                    for cm in ("positive", "all"):
                        for dm, B in (("exact", 900), ("exact", 20), ("tick", 900), ("exact", 0)):
                            if kind != "immediate" and B == 0:
                                continue
                            for reopen in (("any", "novel") if cm == "positive" else ("any",)):
                                fast = self.run_cc(st, toy_scorer, kind, B=B, deadline_mode=dm, low=low,
                                                   cooldown_mode=cm, reopen=reopen, **kw)
                                ref = reference_simulate(st, toy_scorer, kind, B, low=low, cooldown_mode=cm,
                                                         deadline_mode=dm, reopen=reopen, **kw)
                                f = pd.DataFrame({k: fast[k] for k in ("entity", "start", "decision_time", "positive",
                                                                       "ev_hi")}).sort_values(["entity", "start"])
                                r = ref.sort_values(["entity", "start"])
                                msg = f"{kind} {kw} low={low} {cm} {dm} B={B} {reopen}"
                                self.assertEqual(f.start.tolist(), r.start.tolist(), msg)
                                self.assertEqual(f.decision_time.tolist(), r.decision_time.tolist(), msg)
                                self.assertEqual(f.positive.tolist(), r.positive.tolist(), msg)
                                self.assertEqual(f.ev_hi.tolist(), r.ev_hi.tolist(), msg)


class Deadline(unittest.TestCase):
    def test_exact_deadline_and_bounds(self):
        t = 1_000_007  # non-aligned
        df = frame([(t, "wazuh", "h", "C1"), (t + 900, "wazuh", "h", "C2"), (t + 901, "wazuh", "h", "C3"),
                    (t + 5000, "wazuh", "h", "C1")])
        st = stream(df)
        cc = CandidateCache(st, const(0.4), 900, "exact", need_first=True, need_end=True)
        c = cc.run("fixed_wait", low=0.5)
        self.assertEqual(int(c["decision_time"][0] - c["start"][0]), 900)
        self.assertEqual(int(c["ev_hi"][0]), 2)  # arrival exactly at deadline included, t+901 excluded
        self.assertEqual(int(c["start"][1]), t + 901)  # next candidate starts strictly after decision
        # last candidate truncated at observation end
        self.assertEqual(int(c["decision_time"][-1]), st.obs_end)
        self.assertEqual(int(c["reason"][-1]), 3)
        # short budget < TIMER and adaptive
        for B in (0, 10, 45, 900):
            cc = CandidateCache(st, const(0.4), B, "exact", need_first=True, need_end=True,
                                traj_waits=("budget",), max_high=0.9)
            for kind in ("fixed_wait", "adaptive"):
                c = cc.run(kind, low=0.3, high=0.9, wait="budget")
                w = c["decision_time"] - c["start"]
                self.assertTrue(((w >= 0) & (w <= B)).all(), (B, kind, w))
                if kind == "fixed_wait":
                    self.assertTrue(((w == B) | (c["reason"] == 3)).all())

    def test_v1_tick_overshoot_reproduced(self):
        t = 1_000_007
        st = stream(frame([(t, "wazuh", "h", "C1")]))
        c = CandidateCache(st, const(0.4), 900, "tick", need_first=True, need_end=True)
        st.obs_end = 10 ** 9
        c = CandidateCache(st, const(0.4), 900, "tick", need_first=True, need_end=True).run("fixed_wait", low=0.5)
        self.assertEqual(int(c["decision_time"][0] - t), 913)  # v1 rounds t+900=1_000_907 up to tick 1_000_920


class LegacyParity(unittest.TestCase):
    def test_v2_legacy_modes_match_v1_engine(self):
        for seed in range(3):
            df = rand_frame(20 + seed, n=250)
            kw = dict(mean_delay={"wazuh": 60.0, "suricata": 200.0, "aminer": 400.0}, loss=0.05, seed=seed)
            s1 = v1.Stream(replay(df, **kw))
            s1.set_risk({f"C{k}": 0.1 * k for k in range(6)}, 0.05)
            s2 = stream(df, hist_mode="stale", **kw)
            s2.obs_end = 10 ** 12  # v1 had no horizon truncation
            for kind, pol, ckw in (("immediate", v1.Policy("i", "immediate", "b", low=0.5), {}),
                                   ("fixed_wait", v1.Policy("f", "fixed_wait", "b", budget=900, low=0.5), {}),
                                   ("adaptive", v1.Policy("d", "adaptive", "b", budget=900, wait="dafac", low=0.3, high=0.9),
                                    {"low": 0.3, "high": 0.9, "wait": "w_dafac"})):
                a = v1.simulate(s1, pol, toy_scorer)
                cc = CandidateCache(s2, toy_scorer, 0 if kind == "immediate" else 900, "tick", need_first=True,
                                    need_end=kind == "fixed_wait", traj_waits=("w_dafac",) if kind == "adaptive" else (),
                                    max_high=0.9)
                b = cc.run(kind, cooldown_mode="all", **({"low": 0.5} if not ckw else ckw))
                fa = pd.DataFrame({"e": a["entity"], "s": a["start"], "t": a["decision_time"], "p": a["positive"]}).sort_values(["e", "s"])
                fb = pd.DataFrame({"e": b["entity"], "s": b["start"], "t": b["decision_time"], "p": b["positive"]}).sort_values(["e", "s"])
                self.assertEqual(fa.values.tolist(), fb.values.tolist(), kind)


if __name__ == "__main__":
    unittest.main()
