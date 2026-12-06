"""GazeLoop on Chalk: runs the whole experiment on a Chalk GPU, so your Mac can be closed.

  python chalk/gaze_job.py start    -> queues the job on Chalk and exits (then close the lid)
  python chalk/gaze_job.py status   -> prints the phone alerts so far (no Chalk needed)
  python chalk/gaze_job.py fetch    -> downloads results.tar.gz from the Chalk volume and unpacks it to ./results
  python chalk/gaze_job.py logs     -> downloads log, error and format report (works while running or after a failure)
  python chalk/gaze_job.py alert    -> sends a test alert to the ntfy topic
Options (env): GAZE_N=1000 questions per gaze category (all) · GAZE_GPU=nvidia-h100-80gb (or none)
               GAZE_MODEL=claude-opus-5-5 · GAZE_RUN=opus (results folder name on the volume)
Secrets in Chalk: ANTHROPIC_API_KEY + GMAIL_APP_PASSWORD (from HypoLoop), HF_TOKEN (new).
Emails go to jonas.juchelka@gmail.com: smoke test, results (with explanations), or the error.
"""
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
import urllib.request
import zipfile

import chalkcompute

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MOUNT = "/cache"
VOLUME = ("hypoloop-cache", MOUNT)
TOPIC = os.environ.get("GAZE_TOPIC", "gazeloop-jj-c225e182")
GPU = os.environ.get("GAZE_GPU", "nvidia-h100-80gb")
IMAGE = chalkcompute.Image.base("python:3.12-slim").run_commands(
    "apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* "
    "&& pip install torch torchvision timm scikit-learn pandas ultralytics lap anthropic huggingface_hub "
    "pillow numpy matplotlib")
SECRETS = [chalkcompute.Secret.from_chalk_env(k) for k in ("ANTHROPIC_API_KEY", "HF_TOKEN", "GMAIL_APP_PASSWORD")]
RUN = os.environ.get("GAZE_RUN", "opus")  # separate folder per run: chalk://hypoloop-cache/gaze_<run>/
_res = {"cpu": os.environ.get("GAZE_CPU", "2"), "memory": os.environ.get("GAZE_MEM", "12Gi")}  # GPU does the work
if GPU != "none":
    _res["gpu"] = GPU


def zip_code():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in os.listdir(os.path.join(ROOT, "gaze")):
            if f.endswith(".py"):
                z.write(os.path.join(ROOT, "gaze", f), f"gaze/{f}")
    return base64.b64encode(buf.getvalue()).decode()


@chalkcompute.function(image=IMAGE, volumes=[VOLUME], secrets=SECRETS, retries=1, **_res)
def gaze_job(code_b64: str, cfg_json: str) -> str:
    os.environ.setdefault("HF_HOME", f"{MOUNT}/hf")
    os.environ["TORCH_HOME"] = f"{MOUNT}/torch"
    os.environ["YOLO_CONFIG_DIR"] = "/tmp/yolo"
    hook = f"{MOUNT}/.chalk-volume/reload"
    if os.path.exists(hook):
        subprocess.run([hook], check=False)
    code_dir = "/tmp/gazecode"
    zipfile.ZipFile(io.BytesIO(base64.b64decode(code_b64))).extractall(code_dir)
    sys.path.insert(0, code_dir)
    os.makedirs(f"{MOUNT}/gaze/weights", exist_ok=True)
    os.chdir(f"{MOUNT}/gaze/weights")  # YOLO weights land here and are reused
    from gaze import pipeline

    return pipeline.main(json.loads(cfg_json))


def ntfy(title, msg, prio=3):
    req = urllib.request.Request(f"https://ntfy.sh/{TOPIC}", data=msg.encode(), method="POST",
                                 headers={"Title": title, "Priority": str(prio)})
    urllib.request.urlopen(req, timeout=20)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "status"
    if mode == "start":
        cfg = {"topic": TOPIC, "n_per_cat": int(os.environ.get("GAZE_N", 1000)), "smoke": 3, "workers": 6,
               "model": os.environ.get("GAZE_MODEL", "claude-opus-5-5"), "root": f"{MOUNT}/gaze_{RUN}",
               "mount": MOUNT, "email_to": "jonas.juchelka@gmail.com"}
        import time

        code, cfg_s = zip_code(), json.dumps(cfg)
        for attempt in range(1, 6):  # the queue step sometimes drops the connection ("transport error")
            try:
                handle = gaze_job.defer(code, cfg_s)
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 5:
                    raise
                print(f"Queue step failed ({type(e).__name__}: {str(e)[:80]}). Retrying in 15 s ({attempt}/4)...")
                time.sleep(15)
        print(f"Queued on Chalk ({handle}). Model {cfg['model']}, run folder gaze_{RUN}. You can close the Mac now.")
        print("Emails (smoke test, results or error) go to jonas.juchelka@gmail.com.")
        print(f"Phone alerts: ntfy topic {TOPIC}  ·  later: python chalk/gaze_job.py fetch")
    elif mode == "status":
        url = f"https://ntfy.sh/{TOPIC}/json?poll=1&since=all"
        for line in urllib.request.urlopen(url, timeout=20).read().decode().splitlines():
            m = json.loads(line)
            if m.get("event") == "message":
                print(f"- {m.get('title', '')}: {m.get('message', '')[:300]}")
    elif mode == "alert":
        ntfy("GazeLoop test", "If you see this, alerts work.", 4)
        print("sent")
    elif mode == "logs":
        os.makedirs(os.path.join(ROOT, "results", "out"), exist_ok=True)
        for f in ("log.txt", "error.txt", "format_report.md", "example_raw_frame.jpg"):
            subprocess.run(["chalk", "volume", "cp", f"chalk://hypoloop-cache/gaze_{RUN}/out/{f}",
                            os.path.join(ROOT, "results", "out", f)], capture_output=True)
        for f in ("format_report.md", "error.txt"):
            p = os.path.join(ROOT, "results", "out", f)
            if os.path.exists(p):
                print(f"== {f}\n" + open(p).read()[-3000:])
    elif mode == "fetch":
        os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
        local = os.path.join(ROOT, "results", "results.tar.gz")
        r = subprocess.run(["chalk", "volume", "cp", f"chalk://hypoloop-cache/gaze_{RUN}/results.tar.gz", local])
        if r.returncode != 0 or not os.path.exists(local):
            print("Not ready yet (job still running or failed). Check: python chalk/gaze_job.py status")
            return
        with tarfile.open(local) as t:
            t.extractall(os.path.join(ROOT, "results"))
        print(open(os.path.join(ROOT, "results", "out", "results.md")).read())
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
