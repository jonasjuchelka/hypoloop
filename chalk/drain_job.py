"""Hypothesis-driven drain test on Chalk: does the audited model use chest drains as a shortcut?

The automatic search (stages 4-8) rejected all 15 concepts, so this tests the one shortcut the literature already
knows (Oakden-Rayner et al. 2020: AUC 0.94 on pneumothorax cases with a drain vs 0.77 without), directly:
  1. Claude (Opus) answers "is a chest drain visible?" on test X-rays (positives and negatives); Fable (or Opus) re-labels
     a random subset, and we report agreement and Cohen's kappa (how far to trust the labels).
  2. Model AUC on pneumothorax cases WITH a drain vs WITHOUT (each vs all negatives), with bootstrap 95% CIs.
  3. SAE link: which neurons of the GPU job's SAE (seed 0) predict "drain", and how well they predict pneumothorax.
Results: chalk://hypoloop-cache/drain/results.json and the plot night/6_drain.png (the mailer emails it).

Start:  python chalk/drain_job.py start
"""
import base64
import io
import json
import os
import subprocess
import sys
import time
import urllib.request

import chalkcompute

MOUNT = "/cache"
VOLUME = ("hypoloop-cache", MOUNT)
IMAGE = chalkcompute.Image.base("python:3.12-slim").run_commands(
    "pip install numpy pandas pyarrow scipy scikit-learn pillow anthropic datasets matplotlib")
SECRETS = [chalkcompute.Secret.from_chalk_env("ANTHROPIC_API_KEY")]
TOPIC = os.environ.get("HYPO_NTFY", "hypoloop-jj-3233fd2bbd")
M, K = int(os.environ.get("HYPO_M", 1024)), int(os.environ.get("HYPO_K", 8))
TAG = f"v1_m{M}_k{K}"
# Jonas: use Opus for all API calls (2026-12-06). Check model: Fable (stronger, independent); Opus if no Fable access.
LABEL_MODEL = os.environ.get("HYPO_DRAIN_MODEL", "claude-opus-5-5")
CHECK_MODELS = ["claude-fable-5-2", "claude-opus-5-5"]
N_POS, N_NEG, N_CHECK = int(os.environ.get("HYPO_DRAIN_POS", 400)), int(os.environ.get("HYPO_DRAIN_NEG", 400)), 100
PROMPT = ("This is a frontal chest X-ray (224x224 pixels). Is a chest drain (chest tube / intercostal catheter: a "
          "tube entering through the side of the chest wall into the chest) visible? Wires from ECG electrodes, "
          "central lines and feeding tubes do NOT count. JSON only: {\"drain\": \"yes\" | \"no\" | \"unsure\"}")


# ---------- pure helpers (tested in tests/test_drain.py) ----------

def sample_rows(meta, n_pos, n_neg, seed=7):
    """Test-split rows: n_pos pneumothorax cases and n_neg others (fixed seed)."""
    import numpy as np

    te = meta[meta.split == "test"]
    rng = np.random.default_rng(seed)
    pos, neg = te[te.target].row.to_numpy(), te[~te.target].row.to_numpy()
    return np.concatenate([rng.choice(pos, min(n_pos, len(pos)), replace=False),
                           rng.choice(neg, min(n_neg, len(neg)), replace=False)])


def auc(scores, labels):
    import numpy as np
    from scipy.stats import rankdata

    labels = np.asarray(labels, bool)
    pos, neg = labels.sum(), (~labels).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def auc_ci(scores, labels, n=500, seed=0):
    import numpy as np

    s, y, rng = np.asarray(scores), np.asarray(labels, bool), np.random.default_rng(seed)
    vals = [auc(s[i], y[i]) for i in (rng.integers(0, len(s), len(s)) for _ in range(n))]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return round(auc(s, y), 3), round(float(lo), 3), round(float(hi), 3)


def kappa(a, b):
    import numpy as np

    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po, pa, pb = (a == b).mean(), a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else float((po - pe) / (1 - pe))


def analyze(df, all_neg_scores, neuron_acts=None):
    """df: one row per labeled X-ray with columns target (bool), drain ("yes"/"no"/"unsure"), score.
    all_neg_scores: model scores of ALL test negatives (the comparison group, as in Oakden-Rayner et al.).
    neuron_acts: optional (len(df), M) SAE activations for the same rows."""
    import numpy as np
    from scipy.stats import fisher_exact

    sure = df[df.drain.isin(["yes", "no"])]
    d = sure.drain == "yes"
    pos = sure[sure.target]
    out = {"n_labeled": int(len(df)), "n_unsure": int((df.drain == "unsure").sum()),
           "drain_rate_pos": round(float((pos.drain == "yes").mean()), 3) if len(pos) else None,
           "drain_rate_neg": round(float((sure[~sure.target].drain == "yes").mean()), 3) if (~sure.target).any() else None}
    tab = [[int((d & sure.target).sum()), int((~d & sure.target).sum())],
           [int((d & ~sure.target).sum()), int((~d & ~sure.target).sum())]]
    out["fisher_or"], out["fisher_p"] = [float(x) for x in fisher_exact(tab)]
    for name, grp in (("with_drain", pos[pos.drain == "yes"]), ("without_drain", pos[pos.drain == "no"])):
        if len(grp) >= 10:
            s = np.concatenate([grp.score.to_numpy(), all_neg_scores])
            y = np.concatenate([np.ones(len(grp), bool), np.zeros(len(all_neg_scores), bool)])
            out[f"auc_{name}"], out[f"ci_{name}"] = auc_ci(s, y)[0], list(auc_ci(s, y)[1:])
            out[f"n_{name}"] = int(len(grp))
    if neuron_acts is not None and d.any() and (~d).any():
        a = neuron_acts[df.drain.isin(["yes", "no"]).to_numpy()]
        drain_auc = np.array([auc(a[:, j], d.to_numpy()) if (a[:, j] > 0).any() else 0.5 for j in range(a.shape[1])])
        top = np.argsort(-drain_auc)[:3]
        out["drain_neurons"] = [{"neuron": int(j), "drain_auc": round(float(drain_auc[j]), 3),
                                 "pneumothorax_auc": round(auc(neuron_acts[:, j], df.target.to_numpy()), 3)}
                                for j in top]
    return out


def plot(res, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    labels, vals, errs, colors = [], [], [], []
    for key, lab, c in (("with_drain", "our model:\nwith drain", "#dc2626"), ("without_drain", "our model:\nwithout drain", "#2563eb")):
        if f"auc_{key}" in res:
            labels.append(f"{lab}\n(n={res[f'n_{key}']})")
            vals.append(res[f"auc_{key}"])
            lo, hi = res[f"ci_{key}"]
            errs.append([res[f"auc_{key}"] - lo, hi - res[f"auc_{key}"]])
            colors.append(c)
    labels += ["paper:\nwith drain", "paper:\nwithout drain"]
    vals += [0.94, 0.77]
    errs += [[0, 0], [0, 0]]
    colors += ["#fca5a5", "#93c5fd"]
    axes[0].bar(labels, vals, color=colors, yerr=list(zip(*errs)) if errs else None, capsize=4)
    axes[0].set_ylim(0.5, 1), axes[0].set_ylabel("pneumothorax AUC")
    axes[0].set_title("Does the model rely on chest drains?")
    dn = res.get("drain_neurons", [])
    if dn:
        names = [f"n{x['neuron']}" for x in dn]
        x = range(len(dn))
        axes[1].bar([i - 0.2 for i in x], [v["drain_auc"] for v in dn], 0.4, color="#9333ea", label="predicts drain")
        axes[1].bar([i + 0.2 for i in x], [v["pneumothorax_auc"] for v in dn], 0.4, color="#16a34a", label="predicts pneumothorax")
        axes[1].set_xticks(list(x), names), axes[1].set_ylim(0.4, 1), axes[1].legend(fontsize=8)
        axes[1].set_title("SAE neurons that track drains")
    fig.tight_layout(), fig.savefig(path, dpi=140), plt.close(fig)


# ---------- the Chalk job ----------

def _hook(name):
    p = f"{MOUNT}/.chalk-volume/{name}"
    if os.path.exists(p):
        subprocess.run([p], check=False)


def _notify(topic, title, text, prio=3, path=None):
    hdr = {"Title": title, "Priority": str(prio)}
    if path:
        hdr.update({"Filename": os.path.basename(path), "Message": text.replace("\n", " ")[:900]})
    req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=open(path, "rb").read() if path else text.encode(),
                                 method="PUT" if path else "POST", headers=hdr)
    try:
        urllib.request.urlopen(req, timeout=30)
    except Exception:  # noqa: BLE001
        pass


@chalkcompute.function(image=IMAGE, cpu="2", memory="6Gi", volumes=[VOLUME], secrets=SECRETS, retries=1)
def drain_job(meta_b64: str, tag: str, topic: str) -> str:
    import re
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import pandas as pd
    from anthropic import Anthropic

    os.environ["HF_HOME"] = f"{MOUNT}/hf"
    from datasets import load_dataset

    out = f"{MOUNT}/drain"
    os.makedirs(out, exist_ok=True)
    lab_p = f"{out}/labels.json"
    labels = json.load(open(lab_p)) if os.path.exists(lab_p) else {}
    meta = pd.read_parquet(io.BytesIO(base64.b64decode(meta_b64)))
    d = dict(np.load(io.BytesIO(base64.b64decode(open(f"{MOUNT}/results/{tag}.txt").read()))))
    probe = d["probe"]
    rows = sample_rows(meta, N_POS, N_NEG)
    ds = load_dataset("chehablab/NIHChestXR", split="train")
    client = Anthropic()
    _notify(topic, "Drain test started", f"Claude labels chest drains on {len(rows)} test X-rays.", 3)

    def b64(r):
        from PIL import Image

        img = ds[int(r)]["image"].convert("L").resize((224, 224), Image.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    def ask(model, r):
        for max_tokens in (1024, 4096):
            try:
                msg = client.messages.create(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64(r)}},
                    {"type": "text", "text": PROMPT}]}])
                text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
                m = re.search(r"\{.*\}", text, re.S)
                if m:
                    v = str(json.loads(m.group(0)).get("drain", "unsure")).lower()
                    return v if v in ("yes", "no") else "unsure"
            except Exception:  # noqa: BLE001
                time.sleep(2)
        return "error"

    todo = [int(r) for r in rows if str(int(r)) not in labels]
    with ThreadPoolExecutor(8) as ex:
        for r, v in zip(todo, ex.map(lambda r: ask(LABEL_MODEL, r), todo)):
            labels[str(r)] = v
    json.dump(labels, open(lab_p, "w"))
    _hook("commit")

    df = meta.set_index("row").loc[rows, ["target"]].reset_index()
    df["drain"] = [labels[str(int(r))] for r in df.row]
    df = df[df.drain != "error"]
    df["score"] = probe[df.row.to_numpy()]
    neg_all = meta[(meta.split == "test") & ~meta.target].row.to_numpy()
    acts = np.zeros((len(df), M), np.float32)
    np.put_along_axis(acts, d["idx0"][df.row.to_numpy()].astype(np.int64),
                      d["vals0"][df.row.to_numpy()].astype(np.float32), axis=1)
    res = analyze(df, probe[neg_all], acts)

    check = df.sample(min(N_CHECK, len(df)), random_state=1)
    for check_model in CHECK_MODELS:
        with ThreadPoolExecutor(8) as ex:
            second = list(ex.map(lambda r: ask(check_model, r), check.row))
        ok = [(a, b) for a, b in zip(check.drain, second) if a in ("yes", "no") and b in ("yes", "no")]
        if len(ok) >= 20:
            a, b = np.array([x == "yes" for x, _ in ok]), np.array([y == "yes" for _, y in ok])
            res["check"] = {"model": check_model, "n": len(ok), "agree": round(float((a == b).mean()), 3),
                            "kappa": round(kappa(a, b), 3)}
            break
    json.dump(res, open(f"{out}/results.json", "w"), indent=1)
    os.makedirs(f"{MOUNT}/night", exist_ok=True)
    plot(res, f"{MOUNT}/night/6_drain.png")
    _hook("commit")
    msg = (f"Drains in {res.get('drain_rate_pos')} of pneumothorax vs {res.get('drain_rate_neg')} of other X-rays. "
           f"Model AUC with drain {res.get('auc_with_drain')} {res.get('ci_with_drain')}, without "
           f"{res.get('auc_without_drain')} {res.get('ci_without_drain')}. Label check: {res.get('check')}.")
    _notify(topic, "Drain test done", msg, 4, path=f"{MOUNT}/night/6_drain.png")
    return json.dumps(res)


def main():
    if (sys.argv[1] if len(sys.argv) > 1 else "start") == "start":
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        meta_b64 = base64.b64encode(open(os.path.join(root, "data", "meta.parquet"), "rb").read()).decode()
        drain_job.defer(meta_b64, TAG, TOPIC)
        print(f"Drain test queued on Chalk ({N_POS}+{N_NEG} test X-rays). Result arrives on ntfy and by email.")


if __name__ == "__main__":
    main()
