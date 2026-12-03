"""Run a shard of V3 jobs (and V3.0 reproduction jobs) inside SageMaker Processing.
  python -I src/remote_shard3.py <root> <repro_root> <shard.json> <workers>
shard.json: {"jobs": [["run3"|"run2", cond_id, fold], ...]}
Data loaded once in the parent before forking; on worker death, unfinished jobs are retried with fewer workers.
"""
import json
import multiprocessing as mp
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run2  # noqa: E402
import run3  # noqa: E402


def mem_logger():
    while True:
        try:
            m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith(("MemTotal", "MemAvailable"))}
            print(f"MEM available={m['MemAvailable'] / 1e6:.1f}GB total={m['MemTotal'] / 1e6:.1f}GB", flush=True)
        except Exception:
            pass
        time.sleep(60)


def _do(a):
    mod, root, cond, k = a
    return (run3 if mod == "run3" else run2).run_job(root, cond, k)


def main():
    root, rroot, shard, workers = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    run2.G(root)
    c3 = {c["id"]: c for c in run3.conditions("all")}
    c2 = {c["id"]: c for c in run2.conditions("E10")}
    jobs = []
    for mod, cid, k in json.load(open(shard))["jobs"]:
        jobs.append((mod, root if mod == "run3" else rroot, (c3 if mod == "run3" else c2)[cid], int(k)))
    threading.Thread(target=mem_logger, daemon=True).start()
    t0 = time.time()
    exists = lambda j: (Path(j[1]) / f"results/jobs/{j[2]['id']}_f{j[3]}.json").exists()  # noqa: E731
    for attempt, w in enumerate([workers, max(1, workers // 2), max(1, workers // 4), 2, 1]):
        todo = [j for j in jobs if not exists(j)]
        if not todo:
            break
        print(f"ATTEMPT {attempt}: {len(todo)} jobs, {w} workers", flush=True)
        done = 0
        try:
            with ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("fork")) as ex:
                futs = {ex.submit(_do, j): j for j in todo}
                for fu in as_completed(futs):
                    j = futs[fu]
                    try:
                        p, s = fu.result()
                        done += 1
                        print(f"[{done}/{len(todo)}] {time.time() - t0:.0f}s {j[0]} {Path(p).name} {s:.0f}s", flush=True)
                    except Exception as e:
                        print(f"FAILED {j[0]} {j[2]['id']} f{j[3]}: {type(e).__name__}: {str(e)[:300]}", flush=True)
        except Exception as e:
            print(f"POOL ERROR attempt {attempt}: {type(e).__name__}: {e}", flush=True)
    left = [j for j in jobs if not exists(j)]
    print(f"DONE total={len(jobs)} missing={len(left)} seconds={time.time() - t0:.0f}", flush=True)
    for j in left:
        print(f"MISSING {j[0]} {j[2]['id']} f{j[3]}", flush=True)


if __name__ == "__main__":
    main()
