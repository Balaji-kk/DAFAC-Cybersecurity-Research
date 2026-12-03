"""Normalize the AIT Alert Data Set (AIT-ADS) into alerts/labels/stages parquet files.

Sources of truth (all read-only, see data/raw_checksums.sha256):
  data/raw/extracted/<scenario>_{wazuh,aminer}.json   raw alerts (Zenodo record 8263181, ait_ads.zip)
  data/raw/labels.csv                                  attack-phase intervals (Zenodo record 8263181)
  data/raw/authors_csv/alerts_csv/<scenario>_alerts.txt
      Authors' per-alert CSV (github.com/ait-aecid/alert-data-set, alerts_csv.zip, commit in
      data/raw/authors_repo/COMMIT). Produced by analyze.py with event labeling enabled; rows are
      written 1:1 in raw-file order (wazuh lines, skipping lines containing 'The average number',
      then aminer lines). We join on row order and VERIFY timestamp + description equality per row.

Label semantics (no ground truth is invented):
  event_label != '-'                       -> known_positive (author event label)
  event_label == '-' and the alert's log file was covered by the authors' event labeling
                                           -> known_negative
  otherwise                                -> unknown (retained as unknown)
Coverage set mirrors analyze.py (do_event_labeling branch). Suricata alerts are labeled through
AIT-NDS netflows / dnsmasq, so all Suricata alerts are treated as covered.

Usage: python -I src/normalize.py <repo_root>
"""
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import orjson
import pandas as pd
import yaml

SCENARIOS = ["fox", "harrison", "russellmitchell", "santos", "shaw", "wardbeck", "wheeler", "wilson"]
SOURCE_ORDER = ["wazuh", "suricata", "aminer"]  # prespecified logical-source order

LABELED_FILES = {
    ("/var/log/dnsmasq.log", "inet-firewall"),
    ("/var/log/apache2/intranet-access.log", "intranet_server"),
    ("/var/log/apache2/intranet-error.log", "intranet_server"),
    ("/var/log/audit/audit.log", "internal_share"),
    ("/var/log/audit/audit.log", "intranet_server"),
    ("/var/log/auth.log", "intranet_server"),
    ("/var/log/logstash/intranet-server/system.cpu.log", "monitoring"),  # not for wheeler (authors: [])
    ("/var/log/openvpn.log", "vpn"),
}


def covered(scenario, source, location, host):
    if source == "suricata":
        return True
    if location is None:
        return False
    if scenario == "wheeler" and location.endswith("system.cpu.log"):
        return False
    return (location, host) in LABELED_FILES


def process(args):
    root, scenario = args
    root = Path(root)
    raw = root / "data/raw/extracted"
    csv_path = root / f"data/raw/authors_csv/alerts_csv/{scenario}_alerts.txt"
    cfg = yaml.safe_load(open(root / f"data/raw/authors_repo/server_configs/{scenario}.yaml"))
    ips = {v["default_ipv4_address"]: k for k, v in cfg.items()}

    rows = []
    raw_counts = {"wazuh": 0, "suricata": 0, "aminer": 0, "skipped_average_number": 0}
    mism = 0
    seen_hash = {}
    dup_exact = {"wazuh": 0, "suricata": 0, "aminer": 0}
    with open(csv_path, newline="") as cf:
        reader = csv.DictReader(cf)
        # --- wazuh (incl. forwarded suricata) ---
        with open(raw / f"{scenario}_wazuh.json", "rb") as f:
            for lineno, line in enumerate(f):
                if b"The average number" in line:
                    raw_counts["skipped_average_number"] += 1
                    continue
                j = orjson.loads(line)
                r = next(reader)
                desc = j["rule"]["description"]
                source = "suricata" if desc.startswith("Suricata: ") else "wazuh"
                raw_counts[source] += 1
                name = desc if source == "suricata" else "Wazuh: " + desc
                if name != r["name"]:
                    mism += 1
                if source == "suricata":
                    sev = j.get("data", {}).get("alert", {}).get("severity")
                    sev = float(sev) if sev is not None else np.nan
                    sev_norm = (4.0 - sev) / 3.0 if not np.isnan(sev) else np.nan  # 1=high -> 1.0
                else:
                    lvl = j["rule"].get("level")
                    sev = float(lvl) if lvl is not None else np.nan
                    sev_norm = sev / 15.0 if not np.isnan(sev) else np.nan
                location = j.get("location")
                host = r["host"]
                h = hashlib.sha1(line.rstrip(b"\n")).hexdigest()
                is_dup = h in seen_hash
                if is_dup:
                    dup_exact[source] += 1
                seen_hash[h] = 1
                rows.append((scenario, int(r["time"]), source, host, r["ip"], r["short"], desc, sev, sev_norm,
                             f"{scenario}_wazuh.json:{lineno}:id={j.get('id')}", location,
                             r["event_label"], r["time_label"], is_dup))
        # --- aminer ---
        with open(raw / f"{scenario}_aminer.json", "rb") as f:
            for lineno, line in enumerate(f):
                j = orjson.loads(line)
                r = next(reader)
                desc = j["AnalysisComponent"]["AnalysisComponentName"]
                raw_counts["aminer"] += 1
                if desc != r["name"]:
                    mism += 1
                location = j["LogData"]["LogResources"][0] if j["LogData"].get("LogResources") else None
                h = hashlib.sha1(line.rstrip(b"\n")).hexdigest()
                is_dup = h in seen_hash
                if is_dup:
                    dup_exact["aminer"] += 1
                seen_hash[h] = 1
                rows.append((scenario, int(r["time"]), "aminer", r["host"], r["ip"], r["short"], desc, np.nan, np.nan,
                             f"{scenario}_aminer.json:{lineno}", location,
                             r["event_label"], r["time_label"], is_dup))
        leftover = sum(1 for _ in reader)
    df = pd.DataFrame(rows, columns=["scenario", "event_time", "source", "entity", "entity_ip", "category",
                                     "description", "severity_raw", "severity", "provenance_id", "location",
                                     "event_label", "time_label", "exact_duplicate"])
    df["label_covered"] = [covered(scenario, s, loc, h) for s, loc, h in zip(df.source, df.location, df.entity)]
    df["label_status"] = np.where(df.event_label != "-", "known_positive",
                                  np.where(df.label_covered, "known_negative", "unknown"))
    check = {"scenario": scenario, "description_mismatches": mism, "csv_leftover_rows": leftover,
             "raw_counts": raw_counts, "exact_duplicates": dup_exact}
    return df, check


def main(root):
    root = Path(root)
    with ProcessPoolExecutor(max_workers=8) as ex:
        outs = list(ex.map(process, [(str(root), s) for s in SCENARIOS]))
    checks = [c for _, c in outs]
    for c in checks:
        print(json.dumps(c))
        if c["description_mismatches"] or c["csv_leftover_rows"]:
            raise SystemExit(f"STOP: raw/CSV join not reliable for {c['scenario']}")
    df = pd.concat([d for d, _ in outs], ignore_index=True)
    raw_total = df.copy()
    # Dedup rule: drop exact byte-identical raw JSON lines within a scenario (keep first). Logged.
    df = df[~df.exact_duplicate].copy()
    df = df.sort_values(["scenario", "event_time", "provenance_id"], kind="mergesort").reset_index(drop=True)
    df["alert_id"] = df.scenario + ":" + np.arange(len(df)).astype(str)

    # ---- stages ----
    lab = pd.read_csv(root / "data/raw/labels.csv")
    lab["row"] = np.arange(len(lab)) + 2  # 1-based incl. header
    lab["stage_id"] = lab.scenario + ":" + lab.attack
    pos = df[df.label_status == "known_positive"]
    stage_rows = []
    df["stage_id"] = None
    for _, s in lab.iterrows():
        # Stage mapping rule: known-positive alert whose original event_time is inside the labels.csv
        # window. Exception (audited, see README): 'dnsteal' event labels belong to a background DNS
        # exfiltration that runs from dataset start until service_stop, overlapping other windows; they
        # are only mapped to the service_stop / dnsteal stages. Others stay known_positive, stage_id=None.
        m = (df.scenario == s.scenario) & (df.event_time >= s.start) & (df.event_time < s.end) & \
            (df.label_status == "known_positive") & \
            ((df.event_label != "dnsteal") | (s.attack in ("service_stop", "dnsteal")))
        df.loc[m, "stage_id"] = s.stage_id
        sp = df[m]
        stage_rows.append({
            "scenario": s.scenario, "stage_id": s.stage_id, "attack": s.attack,
            "onset": float(s.start), "end": float(s.end),
            "affected_entity": sp.entity.mode().iat[0] if len(sp) else None,
            "affected_entities": ",".join(sorted(sp.entity.unique())) if len(sp) else "",
            "n_positive_alerts": int(len(sp)),
            "first_positive_time": float(sp.event_time.min()) if len(sp) else np.nan,
            "positive_event_labels": ",".join(sorted(sp.event_label.unique())) if len(sp) else "",
            "onset_provenance": f"labels.csv:row{s.row}",
            "detectable_by_event_labels": bool(len(sp)),
        })
    stages = pd.DataFrame(stage_rows)

    alerts = df[["alert_id", "scenario", "event_time", "source", "entity", "category", "severity",
                 "severity_raw", "provenance_id"]].copy()
    alerts["event_time"] = alerts.event_time.astype(np.float64)  # UTC epoch seconds
    labels = df[["alert_id", "scenario", "label_status", "event_label", "time_label", "stage_id"]].copy()

    out = root / "data/normalized"
    alerts.to_parquet(out / "alerts.parquet", index=False)
    labels.to_parquet(out / "labels.parquet", index=False)
    stages.to_parquet(out / "stages.parquet", index=False)

    # ---- audit ----
    audit = []
    for (sc, src), g in df.groupby(["scenario", "source"]):
        rawg = raw_total[(raw_total.scenario == sc) & (raw_total.source == src)]
        lo, hi = g.event_time.min(), g.event_time.max()
        audit.append({
            "scenario": sc, "source": src, "raw_count": len(rawg), "retained_count": len(g),
            "known_positive": int((g.label_status == "known_positive").sum()),
            "known_negative": int((g.label_status == "known_negative").sum()),
            "unknown": int((g.label_status == "unknown").sum()),
            "missing_timestamp": int(g.event_time.isna().sum()),
            "missing_entity": int(g.entity.isna().sum() + (g.entity == "").sum()),
            "missing_severity": int(g.severity.isna().sum()),
            "earliest_utc": pd.to_datetime(lo, unit="s", utc=True).isoformat(),
            "latest_utc": pd.to_datetime(hi, unit="s", utc=True).isoformat(),
            "observation_hours": round((hi - lo) / 3600, 3),
            "duplicates_removed": int(rawg.exact_duplicate.sum()),
            "near_duplicates_same_time_entity_category": int(g.duplicated(["event_time", "entity", "category", "description"]).sum()),
            "stage_count": int(stages[stages.scenario == sc].shape[0]),
            "stages_with_positive_alerts_from_source": int(g.stage_id.dropna().nunique()),
            "positives_outside_stage_windows": int(((g.label_status == "known_positive") & g.stage_id.isna()).sum()),
        })
    audit = pd.DataFrame(audit)
    audit.to_csv(root / "results/dataset_audit.csv", index=False)
    # monitored duration per scenario (all sources, incl. quiet periods)
    dur = df.groupby("scenario").event_time.agg(["min", "max"])
    dur["monitored_hours"] = (dur["max"] - dur["min"]) / 3600
    dur.reset_index().to_csv(root / "results/scenario_durations.csv", index=False)
    json.dump({"checks": checks, "dedup_rule": "drop exact byte-identical raw JSON lines within scenario (keep first)",
               "n_alerts": len(alerts)}, open(root / "results/normalize_log.json", "w"), indent=2)
    # 10 random records per logical source for manual inspection (seed 42)
    samp = pd.concat([g.sample(10, random_state=42) for _, g in df.groupby("source")])
    samp[["alert_id", "scenario", "source", "event_time", "entity", "category", "description", "severity_raw",
          "provenance_id", "location", "label_status", "event_label", "time_label", "stage_id"]].to_csv(
        root / "results/manual_inspection_sample.csv", index=False)
    # stage-mapping check: positives per stage x event_label
    df[df.stage_id.notna()].groupby(["stage_id", "event_label"]).size().rename("n").reset_index().to_csv(
        root / "results/stage_mapping_check.csv", index=False)
    print(audit.to_string())
    print(stages[["stage_id", "n_positive_alerts", "affected_entity", "positive_event_labels"]].to_string())


if __name__ == "__main__":
    main(sys.argv[1])
