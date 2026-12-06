"""Overnight watchdog on Chalk: checks progress every 10 minutes, tests every new piece, alerts your phone.

What it tests, as soon as each piece appears on the Chalk volume:
  1. every embedding chunk: shape, NaN/inf, dead rows, and the model's AUC on held-out (val+test) rows so far
  2. the GPU results: probe AUC on train/val/test, overfitting gap, leak check, SAE dead neurons per seed
  3. the final outputs: verdict sanity, annotation sanity, stage exit codes, the repo's pytest suite
  4. other models re-check Claude's work: Opus re-names every concept (Haiku judges if it matches Sonnet's
     name), Sonnet re-labels 80 X-rays (agreement + Cohen's kappa vs Haiku), Opus reviews the verdicts
If nothing changes for 2 hours, or a stage fails, your phone gets an urgent ntfy alert. If stages 4-8 fail
or never run, the watchdog re-runs them itself once. Report: chalk://hypoloop-cache/monitor/report_v2.md

Start (then close the lid):  python chalk/monitor_job.py start
Morning:                     python chalk/monitor_job.py fetch
"""
import base64
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile

import chalkcompute

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MOUNT = "/cache"
VOLUME = ("hypoloop-cache", MOUNT)
IMAGE = chalkcompute.Image.base("python:3.12-slim").run_commands(
    "pip install numpy pandas pyarrow scipy scikit-learn pillow anthropic datasets python-dotenv pytest")
SECRETS = [chalkcompute.Secret.from_chalk_env("ANTHROPIC_API_KEY")]
M, K = int(os.environ.get("HYPO_M", 1024)), int(os.environ.get("HYPO_K", 8))
TAG = f"v1_m{M}_k{K}"
TOPIC = os.environ.get("HYPO_NTFY", "hypoloop-jj-3233fd2bbd")
RUN = "v2"  # v1 (topic ...320b9a422a) stopped at the old 05_name JSON bug; v2 starts fresh
WEIGHTS = "densenet121-res224-chex"
EMB_CHUNK = 8192
EVERY, STALL_MIN, RESCUE_MIN, HOURS = 600, 120, 150, 14.0
MODELS = {"rename": "claude-opus-5-5", "judge": "claude-haiku-5-5", "relabel": "claude-sonnet-5-5",
          "review": "claude-opus-5-5"}
STAGES = ["04_select.py", "05_name.py", "06_annotate.py", "07_checks.py", "08_verdict.py"]
VERDICTS = {"confirmed", "shortcut", "unstable", "context-dependent", "rejected"}


# ---------- pure helpers (tested in tests/test_monitor.py) ----------

def notify(topic, title, text, priority=3, tags=""):
    """Push to the ntfy phone app. Never raises: an alert must not crash the watchdog."""
    if not topic:
        return False
    req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=text[:3900].encode(), method="POST", headers={
        "Title": title.encode("ascii", "ignore").decode()[:120], "Priority": str(priority), "Tags": tags})
    try:
        urllib.request.urlopen(req, timeout=20)
        return True
    except Exception:  # noqa: BLE001
        return False


def auc(scores, labels):
    import numpy as np
    from scipy.stats import rankdata

    labels = np.asarray(labels, bool)
    pos, neg = labels.sum(), (~labels).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def chunk_files(names):
    """[(start, end, filename)] of finished embedding chunks, in order."""
    out = []
    for n in names:
        m = re.match(rf"{re.escape(WEIGHTS)}_(\d+)_(\d+)\.npz$", n)
        if m:
            out.append((int(m[1]), int(m[2]), n))
    return sorted(out)


def check_chunk(feats, score, n_expected):
    import numpy as np

    p = []
    if feats.ndim != 2 or feats.shape[1] != 1024:
        p.append(f"feature shape {feats.shape}, expected (n, 1024)")
    if feats.shape[0] != n_expected or len(score) != n_expected:
        p.append(f"{feats.shape[0]} rows, expected {n_expected}")
    f = feats.astype(np.float32)
    if not np.isfinite(f).all():
        p.append("NaN/inf in features")
    if not np.isfinite(np.asarray(score, np.float32)).all():
        p.append("NaN/inf in model scores")
    zero = float((np.abs(f).sum(1) == 0).mean()) if f.ndim == 2 else 0.0
    if zero > 0.01:
        p.append(f"{zero:.0%} all-zero rows")
    const = float((f.std(0) == 0).mean()) if f.ndim == 2 else 0.0
    if const > 0.5:
        p.append(f"{const:.0%} constant features")
    return p


def test_results(d, meta, m, k):
    """Tests on the GPU job's output. Returns (numbers, problems)."""
    import numpy as np

    need = ["score", "probe", "device"] + [f"{x}{s}" for x in ("idx", "vals", "dead") for s in range(3)]
    missing = [x for x in need if x not in d]
    if missing:
        return {}, [f"missing arrays {missing}"]
    num, p, n = {"device": str(d["device"][0])}, [], len(d["score"])
    if len(d["probe"]) != n:
        p.append("probe and score lengths differ")
    if int(meta.row.max()) >= n:
        p.append(f"meta has row {int(meta.row.max())} but only {n} embeddings")
    rows = meta[meta.row < n]
    for sp in ("train", "val", "test"):
        r = rows[rows.split == sp]
        num[f"probe_auc_{sp}"] = round(auc(d["probe"][r.row.to_numpy()], r.target), 3)
        num[f"raw_auc_{sp}"] = round(auc(d["score"][r.row.to_numpy()], r.target), 3)
    if not num["probe_auc_val"] > 0.65:
        p.append(f"probe val AUC {num['probe_auc_val']} (expected ~0.75)")
    if num["probe_auc_train"] - num["probe_auc_val"] > 0.1:
        p.append("probe overfits (train - val AUC > 0.1)")
    if num["probe_auc_test"] > 0.95:
        p.append("test AUC suspiciously high (leak?)")
    for s in range(3):
        idx, vals = d[f"idx{s}"], d[f"vals{s}"].astype(np.float32)
        if idx.shape != (n, k):
            p.append(f"seed {s}: idx shape {idx.shape}, expected {(n, k)}")
        if idx.min() < 0 or idx.max() >= m:
            p.append(f"seed {s}: neuron index out of range")
        if not np.isfinite(vals).all() or vals.min() < 0:
            p.append(f"seed {s}: NaN or negative activations")
        num[f"dead_seed{s}"] = round(float(d[f"dead{s}"][0]), 3)
        if num[f"dead_seed{s}"] > 0.5:
            p.append(f"seed {s}: {num[f'dead_seed{s}']:.0%} dead neurons")
        num[f"used_neurons_seed{s}"] = int(len(np.unique(idx[vals > 0])))
    return num, p


def stage_exits(log_text):
    return {s: int(c) for s, c in re.findall(r"--- (\S+) \(exit (-?\d+)\)", log_text)}


def test_outputs(work):
    """Tests on the final out/ files. Returns (numbers, problems)."""
    import pandas as pd

    path = f"{work}/out/verdicts.json"
    if not os.path.exists(path):
        return {}, ["out/verdicts.json missing"]
    v = pd.DataFrame(json.load(open(path)))
    num, p = {"concepts": len(v)}, []
    if not len(v):
        return num, ["no concepts"]
    missing = [c for c in ("name", "verdict", "auc_test", "p_bonferroni", "type") if c not in v]
    if missing:
        return num, [f"verdicts.json lacks {missing}"]
    if set(v.verdict) - VERDICTS:
        p.append(f"unknown verdicts {set(v.verdict) - VERDICTS}")
    num.update({f"n_{k}": int(c) for k, c in v.verdict.value_counts().items()})
    if v.verdict.nunique() == 1:
        p.append(f"every concept got the same verdict ({v.verdict.iloc[0]})")
    if (v.auc_test > 0.98).any():
        p.append("a concept has test AUC > 0.98 (leak?)")
    if v.auc_test.isna().any() or v.p_bonferroni.isna().any():
        p.append("NaN in test AUC or p-values")
    if (v.type == "unclear").mean() > 0.5:
        p.append("over half the concepts are 'unclear'")
    if "shortcut" not in set(v.verdict):
        p.append("no shortcut found (the drain demo needs one)")
    num["drain_like"] = v.loc[v.name.str.contains("drain|tube|catheter", case=False, na=False), "name"].tolist()
    ann = f"{work}/out/annotations.parquet"
    if os.path.exists(ann):
        a = pd.read_parquet(ann)
        num["labeled_xrays"] = len(a)
        if len(a) < 200:
            p.append(f"only {len(a)} X-rays labeled")
        flat = [c for c in a.columns if c.startswith("c") and a[c].nunique() < 2]
        if flat:
            p.append(f"questions answered the same for every X-ray: {flat}")
    else:
        p.append("out/annotations.parquet missing")
    return num, p


def kappa(a, b):
    """Cohen's kappa for two yes/no labelers."""
    import numpy as np

    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if not len(a):
        return float("nan")
    po, pa, pb = (a == b).mean(), a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def results_to_files(text, rows, m, work):
    """Same files chalk/finish_job.py writes (used when the watchdog re-runs stages 4-8 itself)."""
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


def zip_dirs(root, dirs):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for d in dirs:
            for base, _, files in os.walk(os.path.join(root, d)):
                for f in files:
                    if f.endswith(".py"):
                        full = os.path.join(base, f)
                        z.write(full, os.path.relpath(full, root))
    return base64.b64encode(buf.getvalue()).decode()


# ---------- model cross-checks (need the API) ----------

def _text(client, model, prompt, max_tokens=2048):
    msg = client.messages.create(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def rename_check(client, work, cv):
    from PIL import Image

    out = []
    for c in json.load(open(f"{work}/out/concepts.json")):
        g = f"{work}/out/grids/n{c['neuron']}.png"
        if not os.path.exists(g):
            continue
        try:
            o = cv.ask(client, MODELS["rename"], cv.png_b64(Image.open(g), max_side=1568), cv.NAME_PROMPT)
            j = cv.parse_json(_text(client, MODELS["judge"], (
                f'Two descriptions of a feature in chest X-rays. A: "{c.get("name")}". B: "{o.get("name")}". '
                'Do they describe the same visual property? JSON only: {"same": "yes" or "no"}')))
            out.append({"neuron": c["neuron"], "sonnet": c.get("name"), "opus": o.get("name"), "same": cv.yes(j.get("same"))})
        except Exception as e:  # noqa: BLE001
            out.append({"neuron": c.get("neuron"), "sonnet": c.get("name"), "error": type(e).__name__})
    return out


def relabel_check(client, work, cv, ds, n=80):
    import numpy as np
    import pandas as pd
    from concurrent.futures import ThreadPoolExecutor

    concepts = json.load(open(f"{work}/out/concepts.json"))
    qs = [c["question"] for c in concepts]
    a = pd.read_parquet(f"{work}/out/annotations.parquet")
    sample = a.sample(min(n, len(a)), random_state=1)
    prompt = cv.annotate_prompt(qs)

    def one(r):
        try:
            o = cv.ask(client, MODELS["relabel"], cv.png_b64(ds[int(r)]["image"]), prompt)
            return int(r), [cv.yes(o.get(str(i + 1), "no")) for i in range(len(qs))]
        except Exception:  # noqa: BLE001
            return int(r), None

    with ThreadPoolExecutor(8) as ex:
        got = dict(ex.map(one, sample.row))
    ok = sample[[got.get(int(r)) is not None for r in sample.row]]
    rows = []
    for i, c in enumerate(concepts):
        h = ok[f"c{i}"].to_numpy(bool)
        s = np.array([got[int(r)][i] for r in ok.row], bool)
        rows.append({"concept": c.get("name"), "agree": round(float((h == s).mean()), 2) if len(h) else None,
                     "kappa": round(kappa(h, s), 2) if len(h) else None})
    return rows, len(ok)


def review(client, work, cv):
    import pandas as pd

    v = pd.DataFrame(json.load(open(f"{work}/out/verdicts.json")))
    cols = [c for c in ("name", "type", "verdict", "auc_test", "seeds_matched", "p_bonferroni", "auc_with",
                        "auc_without", "reason") if c in v]
    prompt = ("You review an automated audit of a chest X-ray pneumothorax model (NIH ChestX-ray14). Sparse "
              "autoencoder concepts were named by Claude and tested: held-out AUC > 0.6, stable across 3 SAE "
              "seeds, Fisher test on Claude's labels with Bonferroni, same effect sign across view/sex/age/"
              "follow-up groups. Known from the literature: chest drains are a shortcut for pneumothorax here.\n"
              + v[cols].to_csv(index=False) + "\nList up to 5 concrete red flags (results that look wrong, leaky "
              'or over-claimed). JSON only: {"flags": ["..."], "overall": "ok" or "concerns"}')
    return cv.parse_json(_text(client, MODELS["review"], prompt, 8000))


# ---------- the watchdog ----------

def _hook(name):
    p = f"{MOUNT}/.chalk-volume/{name}"
    if os.path.exists(p):
        subprocess.run([p], check=False)


@chalkcompute.function(image=IMAGE, cpu="2", memory=os.environ.get("HYPO_MON_MEM", "6Gi"), volumes=[VOLUME],
                       secrets=SECRETS, retries=1)
def monitor_job(code_b64: str, meta_b64: str, tag: str, m: int, k: int, topic: str, hours: float = HOURS) -> str:
    import numpy as np
    import pandas as pd

    os.environ["HF_HOME"] = f"{MOUNT}/hf"
    mon = f"{MOUNT}/monitor"
    os.makedirs(mon, exist_ok=True)
    state_p = f"{mon}/state_{RUN}.json"
    st = json.load(open(state_p)) if os.path.exists(state_p) else {
        "t0": time.time(), "chunks": {}, "alerted": [], "log": [], "sig": "", "last_change": time.time()}
    code = "/tmp/mon"
    zipfile.ZipFile(io.BytesIO(base64.b64decode(code_b64))).extractall(code)
    os.makedirs(f"{code}/data", exist_ok=True)
    open(f"{code}/data/meta.parquet", "wb").write(base64.b64decode(meta_b64))
    meta = pd.read_parquet(f"{code}/data/meta.parquet")
    held = meta[meta.split.isin(["val", "test"])]
    n_chunks = -(-(int(meta.row.max()) + 1) // EMB_CHUNK)
    ho = {}  # chunk -> (held-out scores, labels), rebuilt from the volume after a restart

    def say(title, text, prio=3, key=None, tags=""):
        if key and key in st["alerted"]:
            return
        if key:
            st["alerted"].append(key)
        st["log"].append(f"{time.strftime('%H:%M', time.gmtime())} UTC [p{prio}] {title}: {text}")
        notify(topic, title, text, prio, tags)

    def save():
        json.dump(st, open(state_p, "w"), indent=1, default=str)
        lines = ["# HypoLoop overnight watchdog", "", "## Timeline", *[f"- {x}" for x in st["log"]], ""]
        for key in ("gpu", "gpu_problems", "outputs", "output_problems", "pytest", "rename", "relabel",
                    "relabel_n", "review"):
            if key in st:
                lines += [f"## {key}", "```", json.dumps(st[key], indent=1, default=str)[:6000], "```", ""]
        open(f"{mon}/report_{RUN}.md", "w").write("\n".join(lines))
        _hook("commit")

    def final_tests(work):
        try:
            _final_tests(work)
        except Exception as e:  # noqa: BLE001
            say("HypoLoop finished, watchdog checks partly failed", f"{type(e).__name__}: {e}"[:500], 4, key="done")
            st["finished"] = True
            save()

    def _final_tests(work):
        sys.path.insert(0, f"{code}/pipeline")
        import claude_vision as cv

        def Anthropic():  # noqa: N802
            from anthropic import Anthropic as A
            return A()

        st["outputs"], st["output_problems"] = test_outputs(work)
        exits = stage_exits(open(f"{work}/logs/finish_job.log").read()) if os.path.exists(
            f"{work}/logs/finish_job.log") else {}
        st["outputs"]["stage_exits"] = exits
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=code, capture_output=True, text=True)
        st["pytest"] = (p.stdout.strip().splitlines() or ["no output"])[-1]
        save()
        try:
            client = Anthropic()
        except Exception as e:  # noqa: BLE001
            client, st["rename"] = None, f"skipped: {type(e).__name__}: {e}"[:300]
        checks = (("rename", lambda: rename_check(client, work, cv)), ("review", lambda: review(client, work, cv)),
                  ("relabel", lambda: relabel_check(client, work, cv, __import__("datasets").load_dataset(
                      "chehablab/NIHChestXR", split="train"))))
        for name, fn in checks if client else ():
            try:
                got = fn()
                if name == "relabel":
                    st["relabel"], st["relabel_n"] = got
                else:
                    st[name] = got
            except Exception as e:  # noqa: BLE001
                st[name] = f"failed: {type(e).__name__}: {e}"[:300]
            save()
        o, rn, rl = st["outputs"], st.get("rename"), st.get("relabel")
        same = f"{sum(x.get('same', False) for x in rn)}/{len(rn)}" if isinstance(rn, list) else "n/a"
        ag = (f"{np.nanmean([x['agree'] for x in rl if x['agree'] is not None]):.0%}" if isinstance(rl, list) else "n/a")
        rv = st.get("review")
        msg = (f"{o.get('concepts')} concepts: " + ", ".join(f"{k[2:]} {v}" for k, v in o.items() if k.startswith("n_"))
               + f". Drain-like: {o.get('drain_like')}. Opus re-named {same} the same as Sonnet. Sonnet vs Haiku "
               f"labels agree {ag}. Opus review: {rv.get('overall') if isinstance(rv, dict) else rv}. "
               f"Tests: {st['pytest']}. Problems: {st['output_problems'] or 'none'}")
        say("HypoLoop finished" + (" (check problems)" if st["output_problems"] else ""), msg, 4, key="done",
            tags="white_check_mark")
        st["finished"] = True
        save()

    def rescue(why):
        st["rescued"] = True
        say("Watchdog re-runs stages 4-8 itself", why, 4, key="rescue")
        save()
        work = "/tmp/rescue"
        zipfile.ZipFile(io.BytesIO(base64.b64decode(code_b64))).extractall(work)
        os.makedirs(f"{work}/data", exist_ok=True)
        open(f"{work}/data/meta.parquet", "wb").write(base64.b64decode(meta_b64))
        results_to_files(open(f"{MOUNT}/results/{tag}.txt").read(), meta["row"].to_numpy(), m, work)
        env, rep = dict(os.environ, HYPO_LOCAL="1"), []
        for stage in STAGES:
            for attempt in (1, 2):
                p = subprocess.run([sys.executable, f"{work}/pipeline/{stage}"], env=env, cwd=work,
                                   capture_output=True, text=True)
                if p.returncode == 0:
                    break
            rep.append(f"--- {stage} (exit {p.returncode})\n{p.stdout[-1500:]}{p.stderr[-1500:]}")
            if p.returncode != 0:
                break
        os.makedirs(f"{work}/logs", exist_ok=True)
        open(f"{work}/logs/finish_job.log", "w").write("\n".join(rep))
        with tarfile.open(f"{MOUNT}/final/{tag}_{RUN}.tar.gz", "w:gz") as tar:
            for d in ("out", "logs"):
                if os.path.isdir(f"{work}/{d}"):
                    tar.add(f"{work}/{d}", arcname=d)
        save()
        if p.returncode != 0:
            say("Re-run failed too", rep[-1][-1500:], 5, key="rescue-fail", tags="rotating_light")
        else:
            final_tests(work)

    say("HypoLoop watchdog started", f"Checking Chalk every {EVERY // 60} min. Urgent alert if something breaks "
        f"or nothing moves for {STALL_MIN // 60} h.", 3, key="start", tags="eyes")
    save()
    last_beat = time.time()
    while time.time() < st["t0"] + hours * 3600 and not st.get("finished"):
        _hook("reload")
        try:
            emb = chunk_files(os.listdir(f"{MOUNT}/emb")) if os.path.isdir(f"{MOUNT}/emb") else []
            for a, b, name in emb:
                if name in ho and name in st["chunks"]:
                    continue
                z = np.load(f"{MOUNT}/emb/{name}")
                h = held[(held.row >= a) & (held.row < b)]
                ho[name] = (z["score"][h.row.to_numpy() - a], h.target.to_numpy(bool))
                if name not in st["chunks"]:
                    probs = check_chunk(z["feats"], z["score"], b - a)
                    st["chunks"][name] = {"rows": b - a, "problems": probs}
                    if probs:
                        say("Embedding chunk problem", f"{name}: {probs}", 5, key=f"chunk-{name}", tags="warning")
            done = len(emb)
            if ho:
                s = np.concatenate([v[0] for v in ho.values()])
                y = np.concatenate([v[1] for v in ho.values()])
                st["heldout_raw_auc"], st["heldout_n"] = round(auc(s, y), 3), int(len(y))
            st["progress"] = f"embedding {done}/{n_chunks} chunks"
            if done == 1:
                say("Embedding started", f"1/{n_chunks} chunks done on the GPU.", 3, key="emb-1")
            if done == n_chunks:
                say("All 112K X-rays embedded", f"Model AUC on {st.get('heldout_n')} held-out X-rays: "
                    f"{st.get('heldout_raw_auc')}. SAE training next.", 3, key="emb-all")
            sae_files = sum(len(f) for _, _, f in os.walk(f"{MOUNT}/sae")) if os.path.isdir(f"{MOUNT}/sae") else 0
            res = f"{MOUNT}/results/{tag}.txt"
            if os.path.exists(res) and "gpu" not in st:
                d = dict(np.load(io.BytesIO(base64.b64decode(open(res).read()))))
                st["gpu"], st["gpu_problems"] = test_results(d, meta, m, k)
                st["results_at"] = time.time()
                g = st["gpu"]
                say("GPU job done" + (" WITH PROBLEMS" if st["gpu_problems"] else ""),
                    f"Probe AUC train/val/test {g.get('probe_auc_train')}/{g.get('probe_auc_val')}/"
                    f"{g.get('probe_auc_test')}; dead neurons {[g.get(f'dead_seed{s}') for s in range(3)]}. "
                    f"Problems: {st['gpu_problems'] or 'none'}", 5 if st["gpu_problems"] else 3, key="gpu")
            fin = f"{MOUNT}/final/{tag}.tar.gz"
            if os.path.exists(fin) and not st.get("final_seen"):
                st["final_seen"] = True
                work = "/tmp/final"
                with tarfile.open(fin) as tar:
                    tar.extractall(work)
                exits = stage_exits(open(f"{work}/logs/finish_job.log").read()) if os.path.exists(
                    f"{work}/logs/finish_job.log") else {}
                bad = [s for s, c in exits.items() if c != 0]
                if bad or len(exits) < len(STAGES):
                    tail = open(f"{work}/logs/finish_job.log").read()[-1200:] if exits else "no log"
                    if os.path.exists(res) and not st.get("rescued"):
                        rescue(f"finish_job failed at {bad or 'a stage'}; re-running with the current code. "
                               f"Error: {tail[-600:]}")
                    else:
                        say("Stage failed on Chalk", f"{bad or 'stages missing'}: {tail}", 5, key="final-fail",
                            tags="rotating_light")
                else:
                    final_tests(work)
            elif ("results_at" in st and not st.get("rescued") and not os.path.exists(fin)
                  and time.time() - st["results_at"] > RESCUE_MIN * 60):
                rescue(f"GPU results are {RESCUE_MIN} min old but finish_job has not delivered.")
            sig = f"{done}|{sae_files}|{os.path.exists(res)}|{os.path.exists(fin)}"
            if sig != st["sig"]:
                st["sig"], st["last_change"] = sig, time.time()
            elif time.time() - st["last_change"] > STALL_MIN * 60:
                say(f"No progress for {STALL_MIN // 60} h", f"Stuck at: {st['progress']}, SAE files {sae_files}, "
                    f"results {os.path.exists(res)}. Check Chalk > Run > Functions.", 5, key=f"stall-{sig}",
                    tags="rotating_light")
            if time.time() - last_beat > 3600 and not st.get("finished"):
                last_beat = time.time()
                say("Still running", f"{st['progress']}; held-out AUC so far {st.get('heldout_raw_auc')}", 2)
        except Exception as e:  # noqa: BLE001
            say("Watchdog error", f"{type(e).__name__}: {e}"[:500], 4, key=f"err-{type(e).__name__}")
        save()
        if not st.get("finished"):
            time.sleep(EVERY)
    if not st.get("finished"):
        say("Watchdog timed out", f"After {hours} h: {st.get('progress')}", 5, key="timeout", tags="rotating_light")
        save()
    return open(f"{mon}/report_{RUN}.md").read()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "start"
    if mode == "start":
        meta_b64 = base64.b64encode(open(os.path.join(ROOT, "data", "meta.parquet"), "rb").read()).decode()
        monitor_job.defer(zip_dirs(ROOT, ["pipeline", "tests", "chalk"]), meta_b64, TAG, M, K, TOPIC)
        notify(TOPIC, "HypoLoop watchdog queued", "If you see this, phone alerts work.", 3, "bell")
        print(f"Watchdog queued on Chalk. In the ntfy app subscribe to:  {TOPIC}")
        print("You can close the Mac. Morning: python chalk/monitor_job.py fetch")
    elif mode == "fetch":
        local = os.path.join(ROOT, "logs", "monitor_report.md")
        os.makedirs(os.path.dirname(local), exist_ok=True)
        subprocess.run(["chalk", "volume", "cp", f"chalk://hypoloop-cache/monitor/report_{RUN}.md", local])
        print(open(local).read()[-3000:] if os.path.exists(local) else "No report yet.")
        tar_local = os.path.join(ROOT, f"final_{RUN}.tar.gz")
        r = subprocess.run(["chalk", "volume", "cp", f"chalk://hypoloop-cache/final/{TAG}_{RUN}.tar.gz", tar_local])
        if r.returncode == 0 and os.path.exists(tar_local):
            with tarfile.open(tar_local) as tar:
                tar.extractall(ROOT)
            print(f"Unpacked the watchdog's own run of stages 4-8 into out/ and logs/.")


if __name__ == "__main__":
    main()
