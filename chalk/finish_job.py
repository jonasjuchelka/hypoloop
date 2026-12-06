"""Runs stages 4-8 on Chalk as soon as the GPU job's results appear, so nothing needs your Mac.

The function waits (checking the Chalk volume every 2 minutes, with the documented reload hook),
then runs neuron selection, Claude naming, Claude labeling, checks and verdicts inside Chalk,
and saves out/ + logs/ as chalk://hypoloop-cache/final/<tag>.tar.gz.

Start (then close the lid):  python chalk/finish_job.py start
Morning (download + unpack): python chalk/finish_job.py fetch
"""
import base64
import io
import os
import subprocess
import sys
import tarfile
import zipfile

import chalkcompute

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VOLUME = ("hypoloop-cache", "/cache")
IMAGE = chalkcompute.Image.base("python:3.12-slim").run_commands(
    "pip install numpy pandas pyarrow scipy scikit-learn pillow anthropic datasets python-dotenv")
SECRETS = [chalkcompute.Secret.from_chalk_env("ANTHROPIC_API_KEY")]
M, K = int(os.environ.get("HYPO_M", 1024)), int(os.environ.get("HYPO_K", 8))
TAG = f"v1_m{M}_k{K}"
STAGES = ["04_select.py", "05_name.py", "06_annotate.py", "07_checks.py", "08_verdict.py"]


def zip_dir(path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for base, _, files in os.walk(path):
            for f in files:
                if f.endswith(".py"):
                    full = os.path.join(base, f)
                    z.write(full, os.path.relpath(full, os.path.dirname(path)))
    return base64.b64encode(buf.getvalue()).decode()


def results_to_files(text, rows, m, work):
    """Same files chalk/run_gpu.py writes locally: probe, scores, rows, dense SAE activations."""
    import numpy as np

    d = dict(np.load(io.BytesIO(base64.b64decode(text))))
    os.makedirs(f"{work}/data", exist_ok=True), os.makedirs(f"{work}/runs", exist_ok=True)
    np.save(f"{work}/data/score.npy", d["score"][rows])
    np.save(f"{work}/data/probe.npy", d["probe"][rows])
    np.save(f"{work}/data/emb_rows.npy", rows)
    for seed in (0, 1, 2):
        dense = np.zeros((len(d[f"idx{seed}"]), m), np.float16)
        np.put_along_axis(dense, d[f"idx{seed}"].astype(np.int64), d[f"vals{seed}"], axis=1)
        np.save(f"{work}/runs/acts_seed{seed}.npy", dense[rows])
    return {k: float(d[k][0]) for k in d if k.startswith("dead")}, str(d["device"][0])


@chalkcompute.function(image=IMAGE, cpu="4", memory="16Gi", volumes=[VOLUME], secrets=SECRETS, retries=0)
def finish_job(code_b64: str, meta_b64: str, tag: str, m: int) -> str:
    import time

    import pandas as pd

    def hook(name):
        p = f"/cache/.chalk-volume/{name}"
        if os.path.exists(p):
            subprocess.run([p], check=False)

    res, t0 = f"/cache/results/{tag}.txt", time.time()
    while not os.path.exists(res):
        if time.time() - t0 > 8 * 3600:
            return "gave up: GPU results did not appear within 8 hours"
        time.sleep(120)
        hook("reload")
    work = "/tmp/work"
    zipfile.ZipFile(io.BytesIO(base64.b64decode(code_b64))).extractall(work)
    os.makedirs(f"{work}/data", exist_ok=True)
    with open(f"{work}/data/meta.parquet", "wb") as fh:
        fh.write(base64.b64decode(meta_b64))
    rows = pd.read_parquet(f"{work}/data/meta.parquet")["row"].to_numpy()
    dead, device = results_to_files(open(res).read(), rows, m, work)
    os.makedirs(f"{work}/logs", exist_ok=True)
    with open(f"{work}/logs/run_gpu.log", "w") as fh:
        fh.write(f"embedded 112K X-rays + 3 SAEs on Chalk ({device}); dead neurons {dead}\n")
    env = dict(os.environ, HF_HOME="/cache/hf", HYPO_LOCAL="1")
    report = [f"GPU results found after {time.time() - t0:.0f}s"]
    for stage in STAGES:
        p = subprocess.run([sys.executable, f"{work}/pipeline/{stage}"], env=env, cwd=work,
                           capture_output=True, text=True)
        report.append(f"--- {stage} (exit {p.returncode})\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
        if p.returncode != 0:
            break
    with open(f"{work}/logs/finish_job.log", "w") as fh:
        fh.write("\n".join(report))
    os.makedirs("/cache/final", exist_ok=True)
    with tarfile.open(f"/cache/final/{tag}.tar.gz", "w:gz") as tar:
        for d in ("out", "logs"):
            if os.path.isdir(f"{work}/{d}"):
                tar.add(f"{work}/{d}", arcname=d)
    hook("commit")
    return "\n".join(report)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "start"
    if mode == "start":
        meta_b64 = base64.b64encode(open(os.path.join(ROOT, "data", "meta.parquet"), "rb").read()).decode()
        handle = finish_job.defer(zip_dir(os.path.join(ROOT, "pipeline")), meta_b64, TAG, M)
        print(f"Queued stages 4-8 on Chalk ({handle}). It starts as soon as the GPU job is done.")
        print("You can close the Mac. Morning: python chalk/finish_job.py fetch")
    elif mode == "fetch":
        local = os.path.join(ROOT, "final.tar.gz")
        r = subprocess.run(["chalk", "volume", "cp", f"chalk://hypoloop-cache/final/{TAG}.tar.gz", local])
        if r.returncode != 0 or not os.path.exists(local):
            print("Not finished yet (or failed): check Chalk dashboard > Run > Functions > finish_job.")
            return
        with tarfile.open(local) as tar:
            tar.extractall(ROOT)
        print(open(os.path.join(ROOT, "logs", "finish_job.log")).read()[-3000:])
        print("\nNext: streamlit run app/app.py")


if __name__ == "__main__":
    main()
