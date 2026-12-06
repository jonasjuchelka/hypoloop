"""Starts the heavy job on Chalk and saves the results locally (light for your Mac).

Needs: `chalk login`, `chalk volume create chalk://hypoloop-cache`, and pipeline/01_data.py run once.
Run:   python chalk/run_gpu.py start     -> queues the job on Chalk and exits; close the lid
       python chalk/run_gpu.py fetch     -> later: downloads the results from the Chalk volume
       python chalk/run_gpu.py wait      -> runs and waits in this terminal (Mac must stay awake)
       HYPO_GPU=nvidia-a10g ...          (other GPU type; HYPO_GPU=none = Chalk CPU)
Writes: data/score.npy, data/probe.npy, data/emb_rows.npy, runs/acts_seed{0,1,2}.npy
"""
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
sys.path.insert(0, HERE)
from common import DATA, RUNS, Summary  # noqa: E402

M = int(os.environ.get("HYPO_M", 1024))   # HypotheSAEs rule of thumb for about 100K examples
K = int(os.environ.get("HYPO_K", 8))
TAG = f"v1_m{M}_k{K}"


def dense(idx, vals, m):
    """Top-K sparse activations -> dense float16 matrix."""
    out = np.zeros((len(idx), m), np.float16)
    np.put_along_axis(out, idx.astype(np.int64), vals, axis=1)
    return out


def save_results(d, rows, s):
    np.save(os.path.join(DATA, "score.npy"), d["score"][rows])
    np.save(os.path.join(DATA, "probe.npy"), d["probe"][rows])
    np.save(os.path.join(DATA, "emb_rows.npy"), rows)
    for seed in (0, 1, 2):
        np.save(os.path.join(RUNS, f"acts_seed{seed}.npy"), dense(d[f"idx{seed}"], d[f"vals{seed}"], M)[rows])
        s.say(f"SAE seed {seed}: M={M}, K={K}, dead neurons {float(d[f'dead{seed}'][0]):.0%}")


def main():
    from gpu_jobs import pack, pipeline_job, unpack

    s = Summary("run_gpu")
    meta = pd.read_parquet(os.path.join(DATA, "meta.parquet"))
    rows, split = meta["row"].to_numpy(), meta["split"].to_numpy()

    mode = sys.argv[1] if len(sys.argv) > 1 else "wait"
    rows_b64 = pack(train=rows[split == "train"], val=rows[split == "val"],
                    y_train=meta.loc[split == "train", "target"].to_numpy())
    if mode == "start":
        handle = pipeline_job.defer(M, K, rows_b64, TAG)
        print(f"Queued on Chalk ({handle}). You can close the Mac now.")
        print("Later: python chalk/run_gpu.py fetch   (watch progress in the Chalk dashboard: Run > Functions)")
        return
    if mode == "fetch":
        local = os.path.join(DATA, f"{TAG}.txt")
        r = subprocess.run(["chalk", "volume", "cp", f"chalk://hypoloop-cache/results/{TAG}.txt", local])
        if r.returncode != 0 or not os.path.exists(local):
            print("Results not in the volume yet: the job is still running or failed (check the dashboard).")
            return
        text = open(local).read()
    else:
        t0 = time.time()
        text = pipeline_job.remote(M, K, rows_b64, TAG)
        s.say(f"Chalk job finished in {time.time() - t0:.0f}s")
    d = unpack(text)
    s.say(f"ran on: {d['device'][0]}")
    save_results(d, rows, s)
    s.save()


if __name__ == "__main__":
    main()
