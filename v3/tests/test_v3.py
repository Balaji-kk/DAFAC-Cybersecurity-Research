import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from engine2 import ALL_FEATURES, CandidateCache, Stream, reference_simulate  # noqa: E402
from evaluate3 import novel_skip_stats  # noqa: E402
from replay import replay  # noqa: E402

IX = {f: i for i, f in enumerate(ALL_FEATURES)}
WINDOWS = (60, 120, 180, 300)
NEVER = 1.01


def frame(rows):
    df = pd.DataFrame(rows, columns=["event_time", "source", "entity", "category"])
    df["alert_id"] = [f"a{i}" for i in range(len(df))]
    df["scenario"] = "toy"
    df["severity"] = 0.5
    df["event_time"] = df.event_time.astype(float)
    return df


def rand_frame(seed, n=250, ents=("h1", "h2"), span=6000):
    r = np.random.default_rng(seed)
    t = np.sort(r.integers(1_000_003, 1_000_003 + span, n))
    return frame([(int(t[i]), ["wazuh", "suricata", "aminer"][r.integers(3)], ents[r.integers(len(ents))],
                   f"C{r.integers(6)}") for i in range(n)])


def stream(df, **kw):
    kw = {"mean_delay": 0.0, "loss": 0.0, "seed": 0, **kw}
    st = Stream(replay(df, **kw))
    st.set_risk({f"C{k}": 0.1 * k for k in range(6)}, 0.05)
    return st


def toy_scorer(X):
    z = 1.3 * X[:, IX["ev_n"]] + 0.8 * X[:, IX["ev_max_risk"]] + 0.002 * X[:, IX["age"]] - 1.5
    return 1 / (1 + np.exp(-z))


def cache(st, scorer, B=900, windows=WINDOWS, waits=("w_dafac", "w_pooled", "w_pooled_missing")):
    return CandidateCache(st, scorer, B, "exact", need_first=True, need_end=True, traj_waits=waits,
                          max_high=0.9, min_wait_p=0.0, min_waits=[w for w in windows if w <= B])


def frame_of(c):
    return pd.DataFrame({k: c[k] for k in ("entity", "start", "decision_time", "positive", "ev_hi")}).sort_values(
        ["entity", "start"]).reset_index(drop=True)


class V2Parity(unittest.TestCase):
    def test_min_wait_zero_reproduces_v2_evidence(self):
        for seed in range(4):
            st = stream(rand_frame(30 + seed), mean_delay={"wazuh": 60.0, "suricata": 200.0, "aminer": 400.0}, loss=0.05, seed=seed)
            c3 = cache(st, toy_scorer)
            c2 = CandidateCache(st, toy_scorer, 900, "exact", need_first=True, need_end=True,
                                traj_waits=("w_dafac", "w_pooled", "w_pooled_missing"), max_high=0.9, min_wait_p=0.0)
            for low, high, floor in ((0.3, 0.9, 0.0), (0.5, 0.6, 0.25), (NEVER, NEVER, NEVER), (0.2, NEVER, 0.0)):
                for reopen in ("any", "novel"):
                    for mw in (60, 300):  # never-emit / no-release settings must not hit missing trajectories
                        cc_ = c3.run("minwait", low=low, high=high, floor=floor, wait="w_dafac", mw=mw, reopen=reopen)
                        if high > 1:
                            self.assertEqual(int(np.sum(cc_["positive"] & (low > 1))), 0)
                    a = frame_of(c3.run("minwait", low=low, high=high, floor=floor, wait="w_dafac", mw=0, reopen=reopen))
                    b = frame_of(c2.run("evidence", low=low, high=high, floor=floor, wait="w_dafac", reopen=reopen))
                    pd.testing.assert_frame_equal(a, b)
                    # V2 kinds are unaffected by the presence of min-window trajectories in the cache
                    for kind, kw in (("evidence", {"floor": floor}), ("adaptive", {})):
                        a = frame_of(c3.run(kind, low=low, high=high, wait="w_pooled", reopen=reopen, **kw))
                        b = frame_of(c2.run(kind, low=low, high=high, wait="w_pooled", reopen=reopen, **kw))
                        pd.testing.assert_frame_equal(a, b)


class FastVsReference(unittest.TestCase):
    def test_randomized(self):
        for seed in range(5):
            st = stream(rand_frame(50 + seed, n=220), mean_delay={"wazuh": 30.0, "suricata": 150.0, "aminer": 500.0},
                        loss=0.1, seed=seed)
            for B in (900, 300, 120):
                cc = cache(st, toy_scorer, B=B)
                for mw in (0,) + tuple(w for w in WINDOWS if w <= B):
                    for low, high, floor in ((0.3, 0.9, 0.0), (0.6, 0.8, 0.3), (NEVER, NEVER, NEVER), (0.2, NEVER, 0.0)):
                        for wait in ("w_dafac", "w_pooled_missing"):
                            for reopen in ("any", "novel"):
                                f = frame_of(cc.run("minwait", low=low, high=high, floor=floor, wait=wait, mw=mw, reopen=reopen))
                                r = reference_simulate(st, toy_scorer, "minwait", B, low=low, high=high, floor=floor,
                                                       wait=wait, mw=mw, reopen=reopen).sort_values(["entity", "start"]).reset_index(drop=True)
                                msg = f"seed={seed} B={B} mw={mw} {low},{high},{floor} {wait} {reopen}"
                                self.assertEqual(f.start.tolist(), r.start.tolist(), msg)
                                self.assertEqual(f.decision_time.tolist(), r.decision_time.tolist(), msg)
                                self.assertEqual(f.positive.tolist(), r.positive.tolist(), msg)
                                self.assertEqual(f.ev_hi.tolist(), r.ev_hi.tolist(), msg)
                # fixed wait with short budgets, both reopen modes
                for reopen in ("any", "novel"):
                    f = frame_of(cc.run("fixed_wait", low=0.5, reopen=reopen))
                    r = reference_simulate(st, toy_scorer, "fixed_wait", B, low=0.5, reopen=reopen).sort_values(["entity", "start"]).reset_index(drop=True)
                    self.assertEqual(f.decision_time.tolist(), r.decision_time.tolist())


class MinWindow(unittest.TestCase):
    def test_low_score_and_no_missing_source_still_waits(self):
        t = 1_000_007
        df = frame([(t, "wazuh", "h", "C1"), (t + 100, "wazuh", "h", "C5"), (t + 2000, "wazuh", "h", "C1")])
        st = stream(df)
        sc = lambda X: np.where(X[:, IX["ev_max_risk"]] > 0.4, 0.95, 0.05)  # noqa: E731
        cc = cache(st, sc)
        c0 = cc.run("minwait", low=0.5, high=0.9, floor=0.0, mw=0)
        self.assertEqual(int(c0["decision_time"][0]), t)  # V2: dismissed immediately (w=0)
        c1 = cc.run("minwait", low=0.5, high=0.9, floor=0.0, mw=120)
        self.assertEqual(int(c1["decision_time"][0]), t + 100)  # waited, high-score release at arrival
        self.assertTrue(bool(c1["positive"][0]))
        self.assertTrue(bool(c1["waited"][0]))
        c2 = cc.run("minwait", low=0.5, high=0.9, floor=0.0, mw=60)
        self.assertEqual(int(c2["decision_time"][0]), t + 60)  # exact window point (non-aligned), dismissed
        self.assertFalse(bool(c2["positive"][0]))

    def test_immediate_high_release_and_window_arrival_included(self):
        t = 1_000_011
        df = frame([(t, "wazuh", "h", "C5"), (t + 60, "aminer", "h", "C1"), (t + 61, "aminer", "h", "C1")])
        st = stream(df)
        cc = cache(st, lambda X: np.where(X[:, IX["ev_n"]] > np.log1p(1.5), 0.95, 0.2))
        c = cc.run("minwait", low=0.5, high=0.9, mw=60)
        self.assertEqual(int(c["decision_time"][0]), t + 60)
        self.assertEqual(int(c["ev_hi"][0]), 2)  # arrival exactly at s+60 included, s+61 excluded
        hi = cache(st, lambda X: np.full(len(X), 0.95)).run("minwait", low=0.5, high=0.9, mw=300)
        self.assertEqual(int(hi["decision_time"][0]), t)  # high score releases immediately

    def test_never_waits_past_end_and_horizon(self):
        df = rand_frame(9, n=150, ents=("h1",), span=2500)
        st = stream(df, mean_delay=300.0, seed=3)
        for B in (900, 300, 120):
            cc = cache(st, toy_scorer, B=B)
            for mw in [w for w in WINDOWS if w <= B]:
                c = cc.run("minwait", low=0.4, high=0.95, floor=0.0, mw=mw)
                w = c["decision_time"] - c["start"]
                self.assertTrue(((w >= 0) & (w <= B)).all())
                self.assertTrue((c["decision_time"] <= st.obs_end).all())
                # forced window respected unless high release, deadline or horizon
                short = (w < mw) & (c["reason"] != 0)
                self.assertTrue(((c["decision_time"][short] == c["end"][short])).all())

    def test_never_emit(self):
        st = stream(rand_frame(4))
        cc = cache(st, toy_scorer)
        for mw in (0, 60, 300):
            c = cc.run("minwait", low=NEVER, high=NEVER, floor=NEVER, mw=mw)
            self.assertEqual(int(np.sum(c["positive"])), 0)
        self.assertEqual(int(np.sum(cc.run("fixed_wait", low=NEVER)["positive"])), 0)

    def test_invalid_window(self):
        st = stream(rand_frame(5))
        with self.assertRaises(ValueError):
            CandidateCache(st, toy_scorer, 120, "exact", need_first=True, min_waits=(300,))
        cc = cache(st, toy_scorer, windows=(60,))
        with self.assertRaises(ValueError):
            cc.run("minwait", low=0.5, high=0.9, mw=120)

    def test_waited_flag_uses_decision_time(self):
        st = stream(rand_frame(6), mean_delay=200.0, seed=1)
        cc = cache(st, toy_scorer)
        for kind, kw in (("minwait", {"mw": 120}), ("evidence", {}), ("adaptive", {})):
            c = cc.run(kind, low=0.3, high=0.9, **kw)
            np.testing.assert_array_equal(c["waited"], c["decision_time"] > c["start"])


class NovelAudit(unittest.TestCase):
    def test_skip_counts(self):
        t = 1_000_000
        # C1 at t (novel), C1 at t+10 (not novel), C2 at t+20 (novel)
        df = frame([(t, "wazuh", "h", "C1"), (t + 10, "wazuh", "h", "C1"), (t + 20, "wazuh", "h", "C2")])
        st = stream(df)
        lab = pd.DataFrame({"alert_id": df.alert_id, "label_status": ["known_negative", "known_positive", "known_negative"],
                            "event_label": "-", "time_label": "x", "stage_id": [None, "toy:s", None]}).set_index("alert_id")
        st.attach_labels(lab, {"toy:s": 0})
        cc = cache(st, lambda X: np.full(len(X), 0.1))
        c = cc.run("immediate", low=0.5, reopen="novel")
        self.assertEqual(list(c["start"]), [t, t + 20])
        s = novel_skip_stats(st, c, "novel")
        self.assertEqual(s["novel_skipped_arrivals"], 1)
        self.assertEqual(s["novel_skipped_known_positive"], 1)
        self.assertEqual(s["novel_skipped_mapped_positive"], 1)
        c = cc.run("immediate", low=0.5, reopen="any")
        self.assertEqual(novel_skip_stats(st, c, "any")["novel_skipped_arrivals"], 0)


if __name__ == "__main__":
    unittest.main()
