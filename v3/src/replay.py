"""Causal replay with seeded per-source delay, loss and outages.

The official starter package was unavailable; this re-implements the specified interface
`replay(events, mean_delay, loss, seed)`. Means are in SECONDS. Labels must not be passed in.
Randomness is drawn per scenario from np.random.default_rng([seed, crc32(scenario)]) so that every
policy sees identical disruptions and adding/removing scenarios does not shift other streams.
"""
import zlib

import numpy as np
import pandas as pd

SOURCE_ORDER = ["wazuh", "suricata", "aminer"]
FORBIDDEN = {"label_status", "event_label", "time_label", "stage_id"}


def source_means(scale_minutes, ratios=(0.5, 1.0, 2.0)):
    """Prespecified source order wazuh, suricata, aminer -> means (s). m=15 -> 450, 900, 1800."""
    return {s: scale_minutes * 60.0 * r for s, r in zip(SOURCE_ORDER, ratios)}


def _as_map(v):
    if isinstance(v, dict):
        return {s: float(v.get(s, 0.0)) for s in SOURCE_ORDER}
    return {s: float(v) for s in SOURCE_ORDER}


def _rng(seed, scenario, salt=0):
    return np.random.default_rng([int(seed), zlib.crc32(scenario.encode()), int(salt)])


def replay(events, mean_delay=0.0, loss=0.0, seed=0, delay_dist="exponential", burst=None):
    """Return a copy of `events` with arrival_time; lost records removed; sorted by (scenario, arrival_time).

    delay_dist: 'exponential' (iid Exp(mean) per record) or 'burst': per source, 10-minute windows are
    'backlogged' with prob burst['p'] (default 0.1); delays ~ Exp(mean*burst['hi']) inside and
    Exp(mean*lo) outside, lo chosen so the long-run mean equals `mean`.
    """
    if FORBIDDEN & set(events.columns):
        raise ValueError(f"labels must not be passed to replay: {FORBIDDEN & set(events.columns)}")
    md, lp = _as_map(mean_delay), _as_map(loss)
    out = []
    for sc, g in events.groupby("scenario", sort=True):
        g = g.copy()
        rng = _rng(seed, sc)
        u = rng.random(len(g))  # loss draws
        e = rng.standard_exponential(len(g))  # unit delay draws
        src = g["source"].to_numpy()
        mean = np.array([md[s] for s in src])
        lossp = np.array([lp[s] for s in src])
        if delay_dist == "burst":
            b = burst or {}
            p, hi = b.get("p", 0.1), b.get("hi", 4.0)
            lo = max((1 - p * hi) / (1 - p), 0.05)
            win = (g["event_time"].to_numpy() // 600).astype(np.int64)
            brng = _rng(seed, sc, salt=1)
            backlog = np.zeros(len(g), bool)
            for s in SOURCE_ORDER:
                m = src == s
                if not m.any():
                    continue
                w0, w1 = win[m].min(), win[m].max()
                flags = brng.random(w1 - w0 + 1) < p
                backlog[m] = flags[win[m] - w0]
            mean = mean * np.where(backlog, hi, lo)
        g["delay"] = e * mean
        g["arrival_time"] = g["event_time"].to_numpy() + g["delay"].to_numpy()
        g["lost"] = u < lossp
        out.append(g)
    df = pd.concat(out, ignore_index=True)
    kept = df[~df["lost"]].drop(columns=["lost"])
    kept = kept.sort_values(["scenario", "arrival_time", "event_time", "alert_id"], kind="mergesort")
    return kept.reset_index(drop=True)


def outage(events, source, seed, windows, duration=1800.0):
    """Drop `source` records whose ORIGINAL event_time lies in a seeded [t0, t0+duration) interval.

    windows: {scenario: (lo, hi)} range for t0 (we use the main attack chain onset-30min .. chain end
    so the outage can overlap attack activity; documented in README).
    Returns (filtered_events, {scenario: t0}).
    """
    keep, t0s = [], {}
    for sc, g in events.groupby("scenario", sort=True):
        lo, hi = windows[sc]
        t0 = float(_rng(seed, sc, salt=2 + sum(map(ord, source))).uniform(lo, hi))
        t0s[sc] = t0
        m = (g["source"] == source) & (g["event_time"] >= t0) & (g["event_time"] < t0 + duration)
        keep.append(g[~m])
    return pd.concat(keep, ignore_index=True), t0s
