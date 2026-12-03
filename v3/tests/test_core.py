import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from engine import COOLDOWN, TIMER, Policy, Stream, candidate_truth, simulate  # noqa: E402
from evaluate import finalize, score_counts  # noqa: E402
from replay import outage, replay, source_means  # noqa: E402


def toy(n=50, t0=1_000_000, step=7, ent="h1", sources=("wazuh", "suricata", "aminer")):
    rows = []
    for i in range(n):
        rows.append({"alert_id": f"x:{i}", "scenario": "toy", "event_time": float(t0 + i * step),
                     "source": sources[i % len(sources)], "entity": ent, "category": f"C{i % 4}",
                     "severity": 0.5})
    return pd.DataFrame(rows)


def labels_for(df, pos_ids=(), stage="toy:s1"):
    lab = pd.DataFrame({"alert_id": df.alert_id, "label_status": "known_negative", "event_label": "-",
                        "time_label": "x", "stage_id": None})
    m = lab.alert_id.isin(pos_ids)
    lab.loc[m, "label_status"] = "known_positive"
    lab.loc[m, "stage_id"] = stage
    return lab.set_index("alert_id")


def stream(df, **kw):
    st = Stream(replay(df, **kw))
    st.set_risk({}, 0.1)
    return st


class ReplayTests(unittest.TestCase):
    def test_zero_disruption(self):
        df = toy()
        r = replay(df, 0.0, 0.0, 42)
        self.assertEqual(len(r), len(df))
        np.testing.assert_allclose(r.arrival_time, r.event_time)

    def test_loss_one(self):
        r = replay(toy(), 0.0, 1.0, 42)
        self.assertEqual(len(r), 0)

    def test_means_in_seconds_and_order(self):
        self.assertEqual(source_means(15), {"wazuh": 450.0, "suricata": 900.0, "aminer": 1800.0})
        df = toy(n=30000, step=1)
        r = replay(df, source_means(15), 0.0, 1)
        m = r.groupby("source").delay.mean()
        self.assertAlmostEqual(m["wazuh"] / 450, 1, delta=0.05)
        self.assertAlmostEqual(m["aminer"] / 1800, 1, delta=0.05)
        self.assertTrue((np.diff(r.arrival_time.to_numpy()) >= 0).all())

    def test_seed_identical(self):
        a = replay(toy(), 300.0, 0.2, 123)
        b = replay(toy(), 300.0, 0.2, 123)
        pd.testing.assert_frame_equal(a, b)

    def test_labels_rejected(self):
        df = toy()
        df["label_status"] = "x"
        with self.assertRaises(ValueError):
            replay(df, 0, 0, 1)

    def test_outage(self):
        df = toy(n=600, step=10)
        f, t0 = outage(df, "wazuh", 42, {"toy": (1_000_000, 1_001_000)})
        t = t0["toy"]
        m = (df.source == "wazuh") & (df.event_time >= t) & (df.event_time < t + 1800)
        self.assertEqual(len(f), len(df) - m.sum())


class EngineTests(unittest.TestCase):
    def test_causality(self):
        df = toy(n=400, step=3)
        st = stream(df, mean_delay=200.0, loss=0.1, seed=5)
        e = next(iter(st.entities.values()))
        i = int(np.searchsorted(e.at, e.at[10], 'left'))  # candidates open at first arrival of a second
        s = int(e.at[i])
        P = np.unique(np.concatenate([[s], s + np.array([30, 77, 400, 900])]))
        X, aux = st.features(e, i, s, P)
        rep = st.rep.iloc[e.rows]
        arr = np.ceil(rep.arrival_time.to_numpy() - 1e-9)
        for j, t in enumerate(P):
            n_ev = ((arr >= s) & (arr <= t)).sum()
            self.assertAlmostEqual(float(X[j, 1]), np.log1p(n_ev), places=5)
            self.assertEqual(aux["hi"][j], int((arr <= t).sum()))
        # appending FUTURE records must not change features at P
        fut = toy(n=50, t0=int(P[-1]) + 10_000, ent="h1")
        fut["alert_id"] = "f:" + fut.alert_id
        fut = replay(fut, 0.0, 0.0, 0)  # arrivals strictly after P[-1]
        st2 = Stream(pd.concat([st.rep, fut], ignore_index=True))
        st2.set_risk({}, 0.1)
        e2 = st2.entities["h1"]
        X2, _ = st2.features(e2, i, s, P)
        np.testing.assert_allclose(X[:, :20], X2[:, :20], rtol=1e-5)

    def test_empty_history_and_empty_stream(self):
        st = stream(toy(n=1), mean_delay=0.0, loss=0.0, seed=0)
        e = st.entities["h1"]
        X, _ = st.features(e, 0, int(e.at[0]), np.array([int(e.at[0])]))
        self.assertTrue(np.isfinite(X).all())
        empty = stream(toy(n=5), mean_delay=0.0, loss=1.0, seed=0)
        c = simulate(empty, Policy("dafac", "adaptive", "fresh"), lambda X: np.full(len(X), 0.3))
        self.assertEqual(len(c["start"]), 0)

    def test_timer_without_arrivals_and_tie_rule(self):
        # single arrival; adaptive policy with gray score must be closed by TIMER at timeout, no arrivals
        df = toy(n=1, t0=1_000_005)
        st = stream(df, mean_delay=0.0, loss=0.0, seed=0)
        pol = Policy("w", "adaptive", "fresh", budget=120, wait="budget", low=0.2, high=0.9)
        c = simulate(st, pol, lambda X: np.full(len(X), 0.5))
        self.assertEqual(c["decision_time"][0] % TIMER, 0)
        self.assertGreaterEqual(c["decision_time"][0], 1_000_005 + 120)
        self.assertEqual(c["reason"][0], "timeout_or_no_wait")
        # tie: arrival exactly at a tick second is included in that tick's evaluation
        df2 = pd.concat([df, toy(n=1, t0=1_000_020)]).reset_index(drop=True)
        df2.loc[1, "alert_id"] = "x:tie"
        st2 = stream(df2, mean_delay=0.0, loss=0.0, seed=0)
        seen = []
        def scorer(X):
            seen.append(np.expm1(X[:, 1]).round().astype(int).tolist())
            return np.full(len(X), 0.5)
        simulate(st2, Policy("w", "adaptive", "fresh", budget=60, wait="budget", low=0.2, high=0.9), scorer)
        self.assertIn(2, seen[0])  # at t=1_000_020 (arrival+tick coincide) both alerts are evidence

    def test_cooldown(self):
        df = toy(n=200, step=5)
        st = stream(df, mean_delay=0.0, loss=0.0, seed=0)
        c = simulate(st, Policy("i", "immediate", "base"), lambda X: np.zeros(len(X)))
        self.assertTrue((np.diff(c["start"]) >= COOLDOWN).all())

    def test_delay_beyond_deadline(self):
        df = toy(n=1, t0=2_000_000, sources=("aminer",))
        lab = labels_for(df, pos_ids=["x:0"])
        stages = pd.DataFrame({"code": [0], "first_positive_time": [2_000_000.0], "detectable": [True]})
        rep = replay(df, 0.0, 0.0, 0)
        rep["arrival_time"] = rep.event_time + 2000.0  # 33 min late
        st = Stream(rep)
        st.set_risk({}, 0.1)
        st.attach_labels(lab, {"toy:s1": 0})
        c = simulate(st, Policy("i", "immediate", "base"), lambda X: np.ones(len(X)))
        tr = candidate_truth(st, c)
        r = finalize(score_counts(c, tr, c["positive"], stages, hours=1.0))
        self.assertEqual(r["det_15m"], 0)
        self.assertEqual(r["det_30m"], 0)
        self.assertEqual(r["det_inf"], 1)

    def test_undetected_stage_not_counted_at_infinite_deadline(self):
        df = toy(n=1, t0=2_000_000, sources=("aminer",))
        lab = labels_for(df, pos_ids=["x:0"])
        stages = pd.DataFrame({"code": [0, 1], "first_positive_time": [2_000_000.0, 2_000_500.0],
                               "detectable": [True, True]})
        st = Stream(replay(df, 0.0, 0.0, 0))
        st.set_risk({}, 0.1)
        st.attach_labels(lab, {"toy:s1": 0})
        c = simulate(st, Policy("i", "immediate", "base"), lambda X: np.zeros(len(X)))  # all negative
        r = finalize(score_counts(c, candidate_truth(st, c), c["positive"], stages, hours=1.0))
        self.assertEqual(r["det_inf"], 0)
        self.assertEqual(r["recall_det_inf"], 0.0)

    def test_no_forced_positive_at_timeout(self):
        st = stream(toy(n=3), mean_delay=0.0, loss=0.0, seed=0)
        c = simulate(st, Policy("d", "adaptive", "fresh", budget=300, wait="budget", low=0.6, high=0.9),
                     lambda X: np.full(len(X), 0.61 - 0.5 * (X[:, 0] > 200)))
        self.assertFalse(c["positive"][0])


if __name__ == "__main__":
    unittest.main()
