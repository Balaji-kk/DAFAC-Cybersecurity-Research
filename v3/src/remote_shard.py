"""Run a shard of v2 jobs (used inside SageMaker Processing). Identical job code path as run2.py run.
  python -I src/remote_shard.py <root> <shard.json> <workers>
shard.json: {"jobs": [[cond_id, fold], ...]}
Data are loaded once in the parent before forking (copy-on-write sharing). If a worker dies (e.g. OOM), the
unfinished jobs are retried in a new pool with fewer workers. Jobs whose result JSON exists are skipped.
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


def mem_logger():
    while True:
        try:
            m = {l.split(":")[0]: int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith(("MemTotal", "MemAvailable"))}
            print(f"MEM available={m['MemAvailable'] / 1e6:.1f}GB total={m['MemTotal'] / 1e6:.1f}GB", flush=True)
        except Exception:
            pass
        time.sleep(60)


def main():
    root, shard, workers = sys.argv[1], sys.argv[2], int(sys.argv[3])
    run2.G(root)  # preload in parent (shared by forked workers)
    conds = {c["id"]: c for c in run2.conditions("all")}
    all_jobs = [(root, conds[cid], int(k)) for cid, k in json.load(open(shard))["jobs"]]
    threading.Thread(target=mem_logger, daemon=True).start()
    t0 = time.time()
    for attempt, w in enumerate([workers, max(1, workers // 3), 8, 2]):
        todo = [j for j in all_jobs if not (Path(root) / f"results/jobs/{j[1]['id']}_f{j[2]}.json").exists()]
        if not todo:
            break
        print(f"ATTEMPT {attempt}: {len(todo)} jobs, {w} workers", flush=True)
        done = 0
        try:
            with ProcessPoolExecutor(max_workers=w, mp_context=mp.get_context("fork")) as ex:
                futs = {ex.submit(run2._job, j): j for j in todo}
                for fu in as_completed(futs):
                    j = futs[fu]
                    try:
                        p, s = fu.result()
                        done += 1
                        print(f"[{done}/{len(todo)}] {time.time() - t0:.0f}s {Path(p).name} {s:.0f}s", flush=True)
                    except Exception as e:
                        print(f"FAILED {j[1]['id']} f{j[2]}: {type(e).__name__}: {str(e)[:200]}", flush=True)
        except Exception as e:
            print(f"POOL ERROR attempt {attempt}: {type(e).__name__}: {e}", flush=True)
    left = [j for j in all_jobs if not (Path(root) / f"results/jobs/{j[1]['id']}_f{j[2]}.json").exists()]
    print(f"DONE total={len(all_jobs)} missing={len(left)} seconds={time.time() - t0:.0f}", flush=True)
    for j in left:
        print(f"MISSING {j[1]['id']} f{j[2]}", flush=True)


if __name__ == "__main__":
    main()
