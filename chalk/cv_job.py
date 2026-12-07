"""5-fold cross-validation on Chalk, split by patient (no patient is ever in train and test of the same fold).

Two questions, both on all X-rays and the embeddings already on the Chalk volume:
  1. Probe: how stable is the audited model's AUC? Train on 4 folds, test on the 5th, five times (mean +- std).
  2. Concepts: the first run picked its 15 SAE neurons on one training set and 14 failed on new patients.
     Here the neurons are picked on 4 folds and scored on the held-out fold, five times. Neurons that are picked
     in at least 4 of 5 folds AND keep AUC > 0.60 on held-out patients are the robust candidates for naming.
Results: chalk://hypoloop-cache/cv/results.json and the plot night/7_cross_validation.png.

Start:  python chalk/cv_job.py start        (HYPO_FOLDS=10 for 10 folds)
Fetch:  python chalk/cv_job.py fetch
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
    "pip install numpy pandas pyarrow scipy scikit-learn matplotlib")
TOPIC = os.environ.get("HYPO_NTFY", "hypoloop-jj-3233fd2bbd")
M, K = int(os.environ.get("HYPO_M", 1024)), int(os.environ.get("HYPO_K", 8))
TAG = f"v1_m{M}_k{K}"
FOLDS = int(os.environ.get("HYPO_FOLDS", 5))
WEIGHTS = "densenet121-res224-chex"
TOP, KEEP_AUC, BUDGET_MIN = 15, 0.60, 55.0


# ---------- pure helpers (tested in tests/test_cv.py) ----------

def auc(scores, labels):
    import numpy as np
    from scipy.stats import rankdata

    labels = np.asarray(labels, bool)
    pos, neg = labels.sum(), (~labels).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def make_folds(y, groups, k=5, seed=0):
    """[(train_idx, test_idx)]: stratified by label, grouped by patient."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold

    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in cv.split(np.zeros(len(y)), y, groups)]


def probe_fold(x, y, tr, te, c=0.05):
    from sklearn.linear_model import LogisticRegression

    mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
    p = LogisticRegression(max_iter=2000, C=c).fit((x[tr] - mu) / sd, y[tr])
    return round(auc(p.decision_function((x[te] - mu) / sd), y[te]), 4)


def neuron_aucs(acts, y):
    import numpy as np

    out = np.full(acts.shape[1], 0.5)
    for j in np.flatnonzero((acts > 0).any(0)):
        out[j] = auc(acts[:, j], y)
    return out


def neuron_fold(acts, y, tr, te, top=TOP):
    """Pick the top neurons on the training folds, score the same neurons on the held-out fold."""
    import numpy as np

    a_tr = neuron_aucs(acts[tr], y[tr])
    pick = np.argsort(-a_tr)[:top]
    return {"neurons": pick.tolist(), "train_auc": a_tr[pick].round(4).tolist(),
            "heldout_auc": [round(auc(acts[te][:, j], y[te]), 4) for j in pick]}


def enrich_fold(acts, y, te, min_fire=30):
    """For every neuron that fires on >= min_fire held-out X-rays: is pneumothorax more (or less) common when it
    fires? AUC is a poor score for sparse neurons (one that fires on 1% of images cannot move AUC far from 0.5),
    so this uses the log odds ratio and a Fisher test instead. Returns {neuron: [log_or, p, fire_rate, rate_on]}."""
    import numpy as np
    from scipy.stats import fisher_exact

    yt, fire = np.asarray(y[te], bool), acts[te] > 0
    out = {}
    for j in np.flatnonzero(fire.sum(0) >= min_fire):
        f = fire[:, j]
        a, b, c, d = int((yt & f).sum()), int((~yt & f).sum()), int((yt & ~f).sum()), int((~yt & ~f).sum())
        log_or = float(np.log(((a + 0.5) * (d + 0.5)) / ((b + 0.5) * (c + 0.5))))
        out[int(j)] = [round(log_or, 4), float(fisher_exact([[a, b], [c, d]])[1]), round(float(f.mean()), 4),
                       round(a / max(a + b, 1), 4)]
    return out


def summarize_enrich(folds, m, alpha=0.05):
    """Neurons whose effect has the same sign in every fold and is Bonferroni-significant in all but one."""
    import numpy as np

    k, out = len(folds), []
    for j in set.intersection(*[set(map(int, f)) for f in folds]) if folds else []:
        v = np.array([f[j] if j in f else f[str(j)] for f in folds])
        sig = int((v[:, 1] * m < alpha).sum())
        if (np.sign(v[:, 0]) == np.sign(v[0, 0])).all() and sig >= max(2, k - 1):
            out.append({"neuron": int(j), "odds_ratio": round(float(np.exp(v[:, 0].mean())), 2), "folds_significant": sig,
                        "fires_on": round(float(v[:, 2].mean()), 4), "pneumothorax_when_on": round(float(v[:, 3].mean()), 4)})
    return sorted(out, key=lambda r: -abs(np.log(r["odds_ratio"])))


def summarize(probe, neuron, keep=KEEP_AUC):
    import numpy as np

    out = {}
    if probe:
        out["probe_mean"], out["probe_std"] = round(float(np.mean(probe)), 4), round(float(np.std(probe)), 4)
    if neuron:
        tr = np.concatenate([f["train_auc"] for f in neuron])
        ho = np.concatenate([f["heldout_auc"] for f in neuron])
        out["selected_train_auc"], out["selected_heldout_auc"] = round(float(tr.mean()), 4), round(float(ho.mean()), 4)
        out["share_heldout_above_keep"] = round(float((ho > keep).mean()), 3)
        seen = {}
        for f in neuron:
            for j, h in zip(f["neurons"], f["heldout_auc"]):
                seen.setdefault(j, []).append(h)
        need = max(2, len(neuron) - 1)
        out["robust_neurons"] = sorted(
            [{"neuron": int(j), "folds": len(v), "heldout_auc": round(float(np.mean(v)), 4)}
             for j, v in seen.items() if len(v) >= need and min(v) > keep], key=lambda r: -r["heldout_auc"])
    return out


def plot(res, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    p = res.get("probe", [])
    if p:
        axes[0].bar([f"fold {i + 1}" for i in range(len(p))], p, color="#111827")
        axes[0].axhline(np.mean(p), color="#C8102E", lw=2, label=f"mean {np.mean(p):.3f} +- {np.std(p):.3f}")
        axes[0].set_ylim(0.6, 0.85), axes[0].set_ylabel("pneumothorax AUC, held-out fold"), axes[0].legend(fontsize=9)
    axes[0].set_title("Probe: patient-level cross-validation")
    n = res.get("neuron", [])
    if n:
        tr = np.concatenate([f["train_auc"] for f in n])
        ho = np.concatenate([f["heldout_auc"] for f in n])
        axes[1].scatter(tr, ho, s=22, color="#C8102E", alpha=0.7)
        lo, hi = min(tr.min(), ho.min()) - 0.02, max(tr.max(), ho.max()) + 0.02
        axes[1].plot([lo, hi], [lo, hi], color="#9CA3AF", ls="--", lw=1)
        axes[1].axhline(KEEP_AUC, color="#111827", lw=1, ls=":")
        axes[1].set_xlabel("AUC on the folds used to pick the neuron"), axes[1].set_ylabel("AUC on the held-out fold")
    axes[1].set_title(f"Top-{TOP} SAE neurons: picked vs held-out")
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


@chalkcompute.function(image=IMAGE, cpu="2", memory="6Gi", volumes=[VOLUME], retries=1)
def cv_job(meta_b64: str, tag: str, topic: str, k: int = 5) -> str:
    import re

    import numpy as np
    import pandas as pd

    t0 = time.time()
    out = f"{MOUNT}/cv"
    os.makedirs(out, exist_ok=True), os.makedirs(f"{MOUNT}/night", exist_ok=True)
    res_p = f"{out}/results_k{k}.json"
    res = json.load(open(res_p)) if os.path.exists(res_p) else {"k": k, "probe": [], "neuron": []}
    meta = pd.read_parquet(io.BytesIO(base64.b64decode(meta_b64))).sort_values("row")
    names = sorted(f for f in os.listdir(f"{MOUNT}/emb") if re.match(rf"{re.escape(WEIGHTS)}_\d+_\d+\.npz$", f))
    x = np.concatenate([np.load(f"{MOUNT}/emb/{f}")["feats"] for f in names]).astype(np.float32)
    d = dict(np.load(io.BytesIO(base64.b64decode(open(f"{MOUNT}/results/{tag}.txt").read()))))
    meta = meta[meta.row < len(x)]
    rows, y, groups = meta.row.to_numpy(), meta.target.to_numpy(bool), meta.patient_id.to_numpy()
    x = x[rows]
    acts = np.zeros((len(rows), M), np.float32)
    np.put_along_axis(acts, d["idx0"][rows].astype(np.int64), d["vals0"][rows].astype(np.float32), axis=1)
    folds = make_folds(y, groups, k)
    _notify(topic, "Cross-validation started", f"{k} folds, {len(rows)} X-rays, {len(set(groups))} patients.", 3)

    def save():
        res["summary"] = summarize(res["probe"], res["neuron"])
        json.dump(res, open(res_p, "w"), indent=1)
        plot(res, f"{MOUNT}/night/7_cross_validation.png")
        _hook("commit")

    for i, (tr, te) in enumerate(folds):
        if (time.time() - t0) / 60 > BUDGET_MIN:
            save()
            _notify(topic, "Cross-validation paused (Chalk time limit)", f"{len(res['probe'])}/{k} folds done; start again.", 3)
            return "paused"
        if len(res["neuron"]) <= i:
            res["neuron"].append(neuron_fold(acts, y, tr, te))
        if len(res["probe"]) <= i:
            res["probe"].append(probe_fold(x, y, tr, te))
            save()
            _notify(topic, f"CV fold {i + 1}/{k}", f"probe AUC {res['probe'][-1]}; top-{TOP} neurons: train "
                    f"{np.mean(res['neuron'][i]['train_auc']):.3f} -> held-out {np.mean(res['neuron'][i]['heldout_auc']):.3f}", 2)
    res.setdefault("enrich", [])
    for i, (tr, te) in enumerate(folds):
        if len(res["enrich"]) <= i:
            res["enrich"].append(enrich_fold(acts, y, te))
    save()
    res["base_rate"] = round(float(y.mean()), 4)
    res["enriched"] = summarize_enrich(res["enrich"], M)
    json.dump(res, open(res_p, "w"), indent=1)
    _hook("commit")
    up = [r for r in res["enriched"] if r["odds_ratio"] > 1][:8]
    down = [r for r in res["enriched"] if r["odds_ratio"] < 1][:4]
    _notify(topic, "Enrichment test done", f"{len(res['enriched'])} of {M} neurons replicate in all {k} patient folds "
            f"(base rate {res['base_rate']:.1%}). More pneumothorax when on: "
            f"{[(r['neuron'], r['odds_ratio'], r['pneumothorax_when_on']) for r in up]}. Less: "
            f"{[(r['neuron'], r['odds_ratio']) for r in down]}. (neuron, odds ratio, rate when on)", 4)
    s = res["summary"]
    _notify(topic, "Cross-validation done", f"Probe AUC {s.get('probe_mean')} +- {s.get('probe_std')} over {k} folds. "
            f"Top-{TOP} neurons: {s.get('selected_train_auc')} where picked -> {s.get('selected_heldout_auc')} held-out; "
            f"{s.get('share_heldout_above_keep'):.0%} stay above {KEEP_AUC}. Robust neurons: "
            f"{[(r['neuron'], r['heldout_auc']) for r in s.get('robust_neurons', [])][:8]}", 4,
            path=f"{MOUNT}/night/7_cross_validation.png")
    return json.dumps(s)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "start"
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if mode == "start":
        meta_b64 = base64.b64encode(open(os.path.join(root, "data", "meta.parquet"), "rb").read()).decode()
        cv_job.defer(meta_b64, TAG, TOPIC, FOLDS)
        print(f"{FOLDS}-fold cross-validation queued on Chalk. Progress and the plot go to ntfy topic {TOPIC}.")
    elif mode == "fetch":
        os.makedirs(os.path.join(root, "out"), exist_ok=True)
        local = os.path.join(root, "out", f"cv_results_k{FOLDS}.json")
        subprocess.run(["chalk", "volume", "cp", f"chalk://hypoloop-cache/cv/results_k{FOLDS}.json", local])
        print(json.dumps(json.load(open(local)).get("summary"), indent=1) if os.path.exists(local) else "No results yet.")


if __name__ == "__main__":
    main()
