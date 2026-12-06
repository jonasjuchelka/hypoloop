"""Night experiments on Chalk: keeps working after the main run and sends every finished curve to your phone.

Runs on the embeddings already on the Chalk volume (CPU, PyTorch + scikit-learn):
  1. ROC curves of the audited model on test X-rays: all, first scan vs follow-up, AP vs PA (+ bootstrap 95% CI)
  2. Probe learning curve: validation/test AUC vs number of training X-rays
  3. SAE sweep in PyTorch: TopK SAEs (M, K) = (1024, 4/8/16/32), (512, 8), (2048, 8): validation loss,
     dead neurons and best single-neuron pneumothorax AUC, per epoch
  0. Each call stops itself before Chalk's ~75-min limit and resumes from results.json on the next start.
  4. Sanity checks (arXiv 2602.14111): trained SAE vs a random-direction SAE, and a label-permutation null
     for the best neuron's AUC (could the best concept be chance?)
  5. Seed stability, until the deadline or 40 seeds: retrain the SAE with new seeds and count how often the
     5 most predictive neurons of seed 0 come back (correlation > 0.5), the paper's stability check at scale
Each finished plot goes to the ntfy app as an image (and by email if HYPO_EMAIL=1 and the Chalk secret
GMAIL_APP_PASSWORD exists). Everything is saved to chalk://hypoloop-cache/night/night.tar.gz.

Start (then close the lid):  python chalk/night_job.py start
Morning:                     python chalk/night_job.py fetch   (unpacks into night/)
"""
import base64
import io
import json
import os
import subprocess
import sys
import tarfile
import time
import urllib.request

import chalkcompute

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MOUNT = "/cache"
VOLUME = ("hypoloop-cache", MOUNT)
IMAGE = chalkcompute.Image.base("python:3.12-slim").run_commands(
    "pip install numpy pandas pyarrow scipy scikit-learn matplotlib && "
    "pip install torch --index-url https://download.pytorch.org/whl/cpu")
EMAIL = os.environ.get("HYPO_EMAIL") == "1"
SECRETS = [chalkcompute.Secret.from_chalk_env("GMAIL_APP_PASSWORD")] if EMAIL else []
CPU = os.environ.get("HYPO_NIGHT_CPU", "2")  # Chalk needs >= 2Gi memory per CPU
TOPIC = os.environ.get("HYPO_NTFY", "hypoloop-jj-3233fd2bbd")
TO = "jonas.juchelka@gmail.com"
M, K = int(os.environ.get("HYPO_M", 1024)), int(os.environ.get("HYPO_K", 8))
TAG = f"v1_m{M}_k{K}"
WEIGHTS = "densenet121-res224-chex"
SWEEP = [(1024, 4), (1024, 8), (1024, 16), (1024, 32), (512, 8), (2048, 8)]
EPOCHS, TOP_REF, MATCH = 20, 5, 0.5
MAX_SEEDS = int(os.environ.get("HYPO_MAX_SEEDS", 20))
SEED_EPOCHS = int(os.environ.get("HYPO_SEED_EPOCHS", 8))  # shorter retrains so stability fits the time
# Chalk stopped each call after ~75 min (23:36 and ~00:50 on 2026-12-06), so every call works in a time budget
# and pauses cleanly; `start` again resumes from night/results.json.
BUDGET_MIN = float(os.environ.get("HYPO_NIGHT_BUDGET_MIN", 55))
EST_MIN = {"ref": 12, "sweep": 30, "seed": 10}
SIZES = [1000, 2000, 5000, 10000, 20000, 40000]
COLORS = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c", "#0891b2", "#4b5563"]


# ---------- pure helpers (tested in tests/test_night.py) ----------

def _ascii(s, n):
    return s.replace("\n", " ").encode("ascii", "ignore").decode()[:n]


def notify(topic, title, text, priority=3, path=None):
    """ntfy push; with path, the PNG is attached and shown on the phone. Never raises."""
    if not topic:
        return False
    if path:
        req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=open(path, "rb").read(), method="PUT", headers={
            "Filename": os.path.basename(path), "Title": _ascii(title, 120), "Message": _ascii(text, 900),
            "Priority": str(priority)})
    else:
        req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=text[:3900].encode(), method="POST",
                                     headers={"Title": _ascii(title, 120), "Priority": str(priority)})
    try:
        urllib.request.urlopen(req, timeout=30)
        return True
    except Exception:  # noqa: BLE001
        return False


def send_email(subject, text, pngs, password):
    """Gmail SMTP to Jonas himself (only with an app password). Never raises."""
    if not password:
        return False
    import smtplib
    from email.message import EmailMessage

    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = TO, TO, subject
    msg.set_content(text)
    for p in pngs:
        msg.add_attachment(open(p, "rb").read(), maintype="image", subtype="png", filename=os.path.basename(p))
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as s:
            s.login(TO, password)
            s.send_message(msg)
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


def boot_ci(scores, labels, n=500, seed=0):
    import numpy as np

    rng, s, y = np.random.default_rng(seed), np.asarray(scores), np.asarray(labels, bool)
    vals = [auc(s[i], y[i]) for i in (rng.integers(0, len(s), len(s)) for _ in range(n))]
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return round(float(lo), 3), round(float(hi), 3)


def neuron_aucs(acts, y):
    """AUC of every neuron's activation for the label (inactive neurons get 0.5)."""
    import numpy as np

    out = np.full(acts.shape[1], 0.5)
    for j in np.flatnonzero((acts > 0).any(0)):
        out[j] = auc(acts[:, j], y)
    return out


def match_rate(ref, new, thr=MATCH):
    """For each reference neuron (columns of ref), does some neuron in new correlate > thr with it?"""
    import numpy as np

    def z(a):
        a = a.astype(np.float32)
        sd = a.std(0)
        return (a - a.mean(0)) / np.where(sd > 0, sd, 1)

    c = z(ref).T @ z(new) / len(ref)
    return (np.nanmax(c, axis=1) > thr).tolist(), np.round(np.nanmax(c, axis=1), 3).tolist()


def random_sae_acts(x, m, k, seed=0):
    """Random-baseline SAE: random unit encoder directions + TopK, no training (sanity check, arXiv 2602.14111)."""
    import numpy as np

    w = np.random.default_rng(seed).normal(size=(x.shape[1], m)).astype(np.float32)
    w /= np.linalg.norm(w, axis=0, keepdims=True)
    z = (x - x.mean(0)) @ w
    idx = np.argpartition(-z, k - 1, axis=1)[:, :k]
    acts = np.zeros_like(z)
    np.put_along_axis(acts, idx, np.maximum(np.take_along_axis(z, idx, 1), 0), 1)
    return acts


def permutation_null(acts, y, n=200, seed=0):
    """Best-neuron AUC when the labels are shuffled: how good the 'best concept' looks by pure chance."""
    import numpy as np
    from scipy.stats import rankdata

    live = (acts > 0).any(0)
    r = rankdata(acts[:, live], axis=0).astype(np.float32)
    y = np.asarray(y, bool)
    pos, neg = y.sum(), (~y).sum()
    rng = np.random.default_rng(seed)
    yp = np.stack([rng.permutation(y) for _ in range(n)], 1).astype(np.float32)
    return ((r.T @ yp - pos * (pos + 1) / 2) / (pos * neg)).max(0)


def learning_curve(x, y, split, sizes, seed=0):
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    tr = np.flatnonzero(split == "train")
    va, te = split == "val", split == "test"
    rng, out = np.random.default_rng(seed), []
    for n in [s for s in sizes if s < len(tr)] + [len(tr)]:
        idx = rng.choice(tr, n, replace=False)
        mu, sd = x[idx].mean(0), x[idx].std(0) + 1e-6
        p = LogisticRegression(max_iter=2000, C=0.05).fit((x[idx] - mu) / sd, y[idx])
        s = p.decision_function((x - mu) / sd)
        out.append({"n": int(n), "val": round(auc(s[va], y[va]), 4), "test": round(auc(s[te], y[te]), 4)})
    return out


def train_sae(x_tr, x_va, y_va, m, k, epochs=EPOCHS, seed=0, batch=1024, lr=5e-4, log=None, eval_every=4):
    """TopK sparse autoencoder in PyTorch. Returns (per-epoch history, validation activations)."""
    import numpy as np
    import torch

    torch.manual_seed(seed)
    d = x_tr.shape[1]
    enc, dec = torch.nn.Linear(d, m), torch.nn.Linear(m, d, bias=False)
    b_pre = torch.nn.Parameter(torch.tensor(x_tr.mean(0), dtype=torch.float32))
    with torch.no_grad():
        dec.weight.copy_(enc.weight.T / enc.weight.T.norm(dim=0, keepdim=True))
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()) + [b_pre], lr=lr)
    xt, xv = torch.tensor(x_tr, dtype=torch.float32), torch.tensor(x_va, dtype=torch.float32)
    var = float(((xv - xv.mean(0)) ** 2).sum(1).mean())

    def encode(x):
        z = enc(x - b_pre)
        v, i = z.topk(k, dim=1)
        return torch.zeros_like(z).scatter(1, i, torch.relu(v))

    hist, g = [], torch.Generator().manual_seed(seed)
    for ep in range(1, epochs + 1):
        perm, tot = torch.randperm(len(xt), generator=g), 0.0
        for s in range(0, len(xt), batch):
            xb = xt[perm[s:s + batch]]
            loss = ((dec(encode(xb)) + b_pre - xb) ** 2).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                dec.weight /= dec.weight.norm(dim=0, keepdim=True)
            tot += float(loss.detach()) * len(xb)
        with torch.no_grad():
            av = encode(xv)
            val = float(((dec(av) + b_pre - xv) ** 2).sum(1).mean()) / var
        acts = av.numpy()
        best = float("nan")
        if ep % eval_every == 0 or ep == epochs:  # per-neuron AUCs are the slow part, so not every epoch
            best = round(float(neuron_aucs(acts, y_va).max()), 4)
        hist.append({"epoch": ep, "train_loss": round(tot / len(xt) / var, 4), "val_loss": round(val, 4),
                     "dead": round(float((~(acts > 0).any(0)).mean()), 4), "best_auc": best})
        if log:
            log(hist[-1])
    return hist, acts


# ---------- plots ----------

def _fig(n=1, w=5.2):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, n, figsize=(w * n, 4.2))
    return plt, fig, ([ax] if n == 1 else list(ax))


def plot_roc(curves, path):
    plt, fig, axes = _fig(2)
    for ax, group in zip(axes, (["all", "first scan", "follow-up"], ["all", "AP", "PA"])):
        for c, name in zip(COLORS, group):
            if name in curves:
                r = curves[name]
                ax.plot(r["fpr"], r["tpr"], color=c, lw=2, label=f"{name}: AUC {r['auc']:.2f} [{r['ci'][0]:.2f}-{r['ci'][1]:.2f}]")
        ax.plot([0, 1], [0, 1], color="#9ca3af", ls="--", lw=1)
        ax.set_xlabel("false positive rate"), ax.set_ylabel("true positive rate"), ax.legend(loc="lower right", fontsize=8)
    axes[0].set_title("Audited model on test X-rays: first vs follow-up")
    axes[1].set_title("AP (bedside) vs PA (standing)")
    fig.tight_layout(), fig.savefig(path, dpi=140), plt.close(fig)


def plot_learning(lc, path):
    plt, fig, (ax,) = _fig(1)
    n = [r["n"] for r in lc]
    ax.plot(n, [r["val"] for r in lc], "o-", color=COLORS[0], lw=2, label="validation")
    ax.plot(n, [r["test"] for r in lc], "s-", color=COLORS[1], lw=2, label="test")
    ax.set_xscale("log"), ax.set_xlabel("training X-rays"), ax.set_ylabel("pneumothorax AUC")
    ax.set_title("Probe learning curve"), ax.legend()
    fig.tight_layout(), fig.savefig(path, dpi=140), plt.close(fig)


def plot_sweep(sweep, path):
    plt, fig, axes = _fig(3, 4.6)
    for c, (name, h) in zip(COLORS, sweep.items()):
        ep = [r["epoch"] for r in h]
        for ax, key in zip(axes, ("val_loss", "dead", "best_auc")):
            pts = [(e, r[key]) for e, r in zip(ep, h) if r[key] == r[key]]  # skip NaN (epochs without AUC eval)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", ms=3, color=c, lw=2, label=name)
    for ax, t in zip(axes, ("validation loss (share of variance)", "dead neurons (share)", "best single-neuron AUC")):
        ax.set_title(t), ax.set_xlabel("epoch")
    axes[0].legend(fontsize=8)
    fig.suptitle("SAE sweep in PyTorch (TopK, M neurons, K active)")
    fig.tight_layout(), fig.savefig(path, dpi=140), plt.close(fig)


def plot_seeds(seeds, path):
    import numpy as np

    plt, fig, axes = _fig(2)
    rates = np.mean([s["matched"] for s in seeds], axis=0)
    axes[0].bar([f"#{i + 1}" for i in range(len(rates))], rates, color=COLORS[0])
    axes[0].set_ylim(0, 1), axes[0].set_ylabel("share of retrains where it comes back")
    axes[0].set_title(f"Top-{len(rates)} neurons of seed 0 across {len(seeds)} retrains")
    axes[1].plot([s["seed"] for s in seeds], [s["best_auc"] for s in seeds], "o-", color=COLORS[1], lw=1.5)
    axes[1].set_xlabel("seed"), axes[1].set_ylabel("best single-neuron AUC"), axes[1].set_title("Best neuron per retrain")
    fig.tight_layout(), fig.savefig(path, dpi=140), plt.close(fig)


def plot_baselines(b, path):
    import numpy as np

    plt, fig, axes = _fig(2)
    r = np.arange(1, len(b["trained_top"]) + 1)
    axes[0].plot(r, b["trained_top"], "o-", ms=3, color=COLORS[0], lw=2, label="trained SAE")
    axes[0].plot(r, b["random_top"], "s-", ms=3, color=COLORS[4], lw=2, label="random SAE (no training)")
    axes[0].axhline(np.percentile(b["null_best"], 95), color="#6b7280", ls="--", lw=1.5, label="shuffled labels, 95th pct")
    axes[0].set_xlabel("neuron rank"), axes[0].set_ylabel("pneumothorax AUC"), axes[0].legend(fontsize=8)
    axes[0].set_title("Top 50 neurons: trained vs random")
    axes[1].hist(b["null_best"], bins=30, color="#d1d5db", label="best neuron, shuffled labels")
    axes[1].axvline(b["trained_best"], color=COLORS[0], lw=2.5, label=f"trained SAE {b['trained_best']:.3f}")
    axes[1].axvline(b["random_best"], color=COLORS[4], lw=2.5, label=f"random SAE {b['random_best']:.3f}")
    axes[1].set_xlabel("best single-neuron AUC"), axes[1].legend(fontsize=8)
    axes[1].set_title(f"Could the best concept be chance? p = {b['p_best']:.3f}")
    fig.tight_layout(), fig.savefig(path, dpi=140), plt.close(fig)


# ---------- the night job ----------

def _hook(name):
    p = f"{MOUNT}/.chalk-volume/{name}"
    if os.path.exists(p):
        subprocess.run([p], check=False)


@chalkcompute.function(image=IMAGE, cpu=CPU, memory="6Gi", volumes=[VOLUME], secrets=SECRETS, retries=1)
def night_job(meta_b64: str, tag: str, topic: str, hours: float = 8.0, email: bool = False) -> str:
    import re

    import numpy as np
    import pandas as pd
    import torch

    torch.set_num_threads(max(1, os.cpu_count() or 1))
    out = f"{MOUNT}/night"
    os.makedirs(out, exist_ok=True)
    res_p = f"{out}/results.json"
    res = json.load(open(res_p)) if os.path.exists(res_p) else {"t0": time.time()}
    t_call = time.time()
    t_end = t_call + hours * 3600
    pw = os.environ.get("GMAIL_APP_PASSWORD") if email else None
    meta = pd.read_parquet(io.BytesIO(base64.b64decode(meta_b64)))

    def save():
        json.dump(res, open(res_p, "w"), default=str)
        with tarfile.open(f"{MOUNT}/night.tar.gz.tmp", "w:gz") as tar:
            tar.add(out, arcname="night")
        os.replace(f"{MOUNT}/night.tar.gz.tmp", f"{out}.tar.gz")
        _hook("commit")

    def share(title, text, png, prio=3):
        notify(topic, title, text, prio, path=png)
        if pw:
            send_email(f"HypoLoop night: {title}", text, [png], pw)
        res.setdefault("shared", []).append(f"{time.strftime('%H:%M', time.gmtime())} UTC {title}: {text}")
        save()

    # wait for the GPU job's embeddings and results (they are usually there already)
    res_file = f"{MOUNT}/results/{tag}.txt"
    while not os.path.exists(res_file) and time.time() < t_end:
        time.sleep(300)
        _hook("reload")
    names = sorted(f for f in os.listdir(f"{MOUNT}/emb") if re.match(rf"{re.escape(WEIGHTS)}_\d+_\d+\.npz$", f))
    x = np.concatenate([np.load(f"{MOUNT}/emb/{f}")["feats"] for f in names]).astype(np.float32)
    d = dict(np.load(io.BytesIO(base64.b64decode(open(res_file).read()))))
    meta = meta[meta.row < len(x)].sort_values("row")
    rows, y, split = meta.row.to_numpy(), meta.target.to_numpy(bool), meta.split.to_numpy()
    x, probe = x[rows], d["probe"][rows]
    notify(topic, "Night experiments started", f"{len(x)} X-rays loaded. Curves will arrive as images.", 3)

    if "roc" not in res:
        from sklearn.metrics import roc_curve

        te = split == "test"
        groups = {"all": te, "first scan": te & meta.first_scan.to_numpy(bool),
                  "follow-up": te & ~meta.first_scan.to_numpy(bool), "AP": te & (meta.view == "AP").to_numpy(),
                  "PA": te & (meta.view == "PA").to_numpy()}
        curves = {}
        for name, g in groups.items():
            if y[g].sum() >= 30:
                fpr, tpr, _ = roc_curve(y[g], probe[g])
                keep = np.linspace(0, len(fpr) - 1, min(len(fpr), 300)).astype(int)
                curves[name] = {"fpr": fpr[keep].round(4).tolist(), "tpr": tpr[keep].round(4).tolist(),
                                "auc": round(auc(probe[g], y[g]), 3), "ci": boot_ci(probe[g], y[g]), "n": int(g.sum())}
        res["roc"] = curves
        plot_roc(curves, f"{out}/1_roc.png")
        share("ROC curves", "Test AUC by group (95% CI): " + "; ".join(
            f"{k} {v['auc']} [{v['ci'][0]}-{v['ci'][1]}]" for k, v in curves.items()), f"{out}/1_roc.png")

    if "learning" not in res:
        res["learning"] = learning_curve(x, y, split, SIZES)
        plot_learning(res["learning"], f"{out}/2_learning_curve.png")
        lc = res["learning"]
        share("Probe learning curve", f"Val AUC {lc[0]['val']} with {lc[0]['n']} X-rays -> {lc[-1]['val']} with "
              f"{lc[-1]['n']}.", f"{out}/2_learning_curve.png")

    tr, va = split == "train", split == "val"
    scale = float(np.linalg.norm(x[tr], axis=1).mean())
    xs = x / scale

    def pause(where):
        if (time.time() - t_call) / 60 + EST_MIN[where] <= BUDGET_MIN and time.time() < t_end:
            return False
        res["paused_at"] = where
        notify(topic, "Night job paused (Chalk time limit)", f"Paused before {where}; start again to continue.", 2)
        save()
        return True

    ref_p = f"{out}/ref.npz"
    if not os.path.exists(ref_p):
        if pause("ref"):
            return "paused"
        _, acts0 = train_sae(xs[tr], xs[va], y[va], M, K, epochs=SEED_EPOCHS, seed=1000, eval_every=SEED_EPOCHS)
        a0 = neuron_aucs(acts0, y[va])
        np.savez(ref_p, ref=acts0[:, np.argsort(-a0)[:TOP_REF]], a0=a0)
        rand = neuron_aucs(random_sae_acts(xs[va], M, K), y[va])
        null = permutation_null(acts0, y[va])
        b = {"trained_top": np.sort(a0)[::-1][:50].round(4).tolist(), "random_top": np.sort(rand)[::-1][:50].round(4).tolist(),
             "null_best": null.round(4).tolist(), "trained_best": round(float(a0.max()), 4),
             "random_best": round(float(rand.max()), 4), "p_best": round(float((null >= a0.max()).mean()), 4)}
        res["baselines"] = b
        res["seeds"] = [{"seed": 0, "best_auc": round(float(a0.max()), 4), "matched": [True] * TOP_REF,
                         "corr": [1.0] * TOP_REF}]
        plot_baselines(b, f"{out}/5_baselines.png")
        share("Sanity check: SAE vs random baselines", f"Best concept AUC: trained SAE {b['trained_best']}, random SAE "
              f"{b['random_best']}, shuffled labels 95th pct {np.percentile(null, 95):.3f} (p = {b['p_best']}).",
              f"{out}/5_baselines.png")
        del acts0
    z = np.load(ref_p)
    ref = z["ref"]

    res.setdefault("sweep", {})
    for i, (m, k) in enumerate(SWEEP):
        name = f"M{m} K{k}"
        if name in res["sweep"]:
            continue
        if pause("sweep"):
            return "paused"
        res["sweep"][name], _ = train_sae(xs[tr], xs[va], y[va], m, k)
        plot_sweep(res["sweep"], f"{out}/3_sae_sweep.png")
        h = res["sweep"][name][-1]
        share(f"SAE {name} trained ({i + 1}/{len(SWEEP)})", f"val loss {h['val_loss']}, dead {h['dead']:.0%}, best "
              f"neuron AUC {h['best_auc']}", f"{out}/3_sae_sweep.png", 3 if i == len(SWEEP) - 1 else 2)

    res.setdefault("seeds", [])
    while len(res["seeds"]) < MAX_SEEDS:
        if pause("seed"):
            break
        seed = len(res["seeds"])
        _, acts = train_sae(xs[tr], xs[va], y[va], M, K, epochs=SEED_EPOCHS, seed=1000 + seed, eval_every=SEED_EPOCHS)
        matched, corr = match_rate(ref, acts)
        res["seeds"].append({"seed": seed, "best_auc": round(float(neuron_aucs(acts, y[va]).max()), 4),
                             "matched": matched, "corr": corr})
        save()
    if len(res["seeds"]) > 1:
        plot_seeds(res["seeds"], f"{out}/4_seed_stability.png")
        rate = np.mean([s["matched"] for s in res["seeds"][1:]], axis=0)
        share(f"Seed stability ({len(res['seeds'])} retrains)", "Top neurons come back in "
              + ", ".join(f"{r:.0%}" for r in rate) + " of retrains.", f"{out}/4_seed_stability.png",
              3 if len(res["seeds"]) >= MAX_SEEDS else 2)
    if len(res["seeds"]) < MAX_SEEDS:
        return "paused"
    notify(topic, "Night experiments done", "All curves are saved on Chalk (night/). I email them at 7:00.", 3)
    res["done"] = True
    save()
    return json.dumps({k: res[k] for k in ("learning",) if k in res})


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "start"
    if mode == "start":
        meta_b64 = base64.b64encode(open(os.path.join(ROOT, "data", "meta.parquet"), "rb").read()).decode()
        night_job.defer(meta_b64, TAG, TOPIC, 8.0, EMAIL)
        print(f"Night experiments queued on Chalk ({CPU} CPUs). Curves go to ntfy topic {TOPIC}"
              + (" and by email." if EMAIL else "."))
    elif mode == "fetch":
        local = os.path.join(ROOT, "night.tar.gz")
        r = subprocess.run(["chalk", "volume", "cp", "chalk://hypoloop-cache/night.tar.gz", local])
        if r.returncode == 0 and os.path.exists(local):
            with tarfile.open(local) as tar:
                tar.extractall(ROOT)
            print("Unpacked into night/:", ", ".join(sorted(os.listdir(os.path.join(ROOT, "night")))))
        else:
            print("No night results yet.")


if __name__ == "__main__":
    main()
