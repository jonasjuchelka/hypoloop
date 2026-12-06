"""03_feasibility.py - mini end-to-end test: is this data + model enough for HypoLoop?

On 6,000 X-rays (official NIH split, by patient):
  1. embeds them with the CheXpert model (cached to feasibility_emb.npz),
  2. checks the CheXpert model's own pneumothorax AUC on the test part,
  3. trains a simple pneumothorax probe on the features (NIH labels) and checks its AUC,
     overall and on first scans vs follow-ups, AP vs PA (a shortcut shows up as a gap),
  4. trains a small Top-K sparse autoencoder and lists the 5 neurons that best predict
     pneumothorax, with how much their top images are follow-ups or AP scans,
  5. saves feasibility_neurons.png: top 8 X-rays for each of the 3 best neurons (one row each).

Run:  python 03_feasibility.py     (about 5-10 min on the Apple GPU)
Writes: feasibility_report.txt, feasibility_neurons.png (send both to Claude)
"""
import importlib
import os
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from common import HERE, Report, find_csv, load_hf

N_TRAIN_EACH, N_TEST_EACH = 2500, 500      # pneumothorax / other, per split
M, K, EPOCHS = 256, 8, 60                  # SAE width, active neurons per image, passes
BATCH = 64
tm = importlib.import_module("02_test_model")  # reuse prep() and features_of()


def auc(scores, labels):
    """Tie-aware AUC (sparse activations have many zeros)."""
    from scipy.stats import rankdata

    labels = np.asarray(labels, bool)
    ranks = rankdata(scores)
    pos, neg = labels.sum(), (~labels).sum()
    return (ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * neg)


def embed(ds, rows, r):
    import torch
    import torchxrayvision as xrv

    cache = os.path.join(HERE, "feasibility_emb.npz")
    if os.path.exists(cache):
        c = np.load(cache)
        if len(c["rows"]) == len(rows) and (c["rows"] == rows).all():
            r.say("embeddings: loaded from cache")
            return c["feats"], c["score"]
    model = xrv.models.DenseNet(weights="densenet121-res224-chex")
    k = list(model.pathologies).index("Pneumothorax")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()
    feats, score, t0 = [], [], time.time()
    with torch.no_grad():
        for s in range(0, len(rows), BATCH):
            imgs = ds[[int(i) for i in rows[s:s + BATCH]]]["image"]
            x = torch.from_numpy(np.stack([tm.prep(im, xrv) for im in imgs])).to(device)
            try:
                out, f = model(x), tm.features_of(model, x, torch)
            except RuntimeError:
                device = "cpu"
                model, x = model.to(device), x.to(device)
                out, f = model(x), tm.features_of(model, x, torch)
            feats.append(f.cpu().numpy())
            score.append(out[:, k].cpu().numpy())
            if (s // BATCH) % 20 == 0:
                print(f"  embedded {s + len(imgs)}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
    feats, score = np.concatenate(feats), np.concatenate(score)
    np.savez(cache, rows=rows, feats=feats, score=score)
    r.say(f"embeddings: {len(rows)} X-rays in {time.time() - t0:.0f}s on {device}")
    return feats, score


def train_sae(x_train, seed=0):
    """Small Top-K sparse autoencoder (same idea as HypotheSAEs, kept tiny for this test)."""
    import torch

    torch.manual_seed(seed)
    x = torch.tensor(x_train, dtype=torch.float32)
    d = x.shape[1]
    b_pre = x.mean(0)
    enc, dec = torch.nn.Linear(d, M), torch.nn.Linear(M, d, bias=False)
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)

    def encode(v):
        z = enc(v - b_pre)
        vals, idx = z.topk(K, dim=1)
        return torch.zeros_like(z).scatter(1, idx, torch.relu(vals))

    for _ in range(EPOCHS):
        for b in torch.randperm(len(x)).split(256):
            a = encode(x[b])
            loss = ((dec(a) + b_pre - x[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        a = encode(x)
        r2 = 1 - ((dec(a) + b_pre - x) ** 2).mean() / ((x - b_pre) ** 2).mean()
    return (lambda v: encode(torch.tensor(v, dtype=torch.float32)).detach().numpy()), float(r2)


def main():
    from sklearn.linear_model import LogisticRegression

    r = Report("feasibility_report.txt")
    ds, meta = load_hf()
    nih = pd.read_csv(find_csv())[["Image Index", "View Position"]]
    meta = meta.merge(nih, left_on="image_index", right_on="Image Index", how="left")  # keeps row order
    test = set(open(os.path.join(HERE, "test_list.txt")).read().split())
    meta["is_test"] = meta["image_index"].isin(test)
    ok_age = pd.to_numeric(meta["age"], errors="coerce") <= 100

    rng = np.random.default_rng(0)

    def pick(mask, n):
        idx = meta.index[mask & ok_age]
        return rng.choice(idx, min(n, len(idx)), replace=False)

    tr = np.r_[pick(~meta.is_test & meta.ptx, N_TRAIN_EACH), pick(~meta.is_test & ~meta.ptx, N_TRAIN_EACH)]
    te = np.r_[pick(meta.is_test & meta.ptx, N_TEST_EACH), pick(meta.is_test & ~meta.ptx, N_TEST_EACH)]
    rows = np.r_[tr, te]
    sub = meta.loc[rows].reset_index(drop=True)
    y = sub["ptx"].to_numpy()
    is_tr = np.r_[np.ones(len(tr), bool), np.zeros(len(te), bool)]
    fu = (sub["followup"] > 0).to_numpy()
    ap = (sub["View Position"] == "AP").to_numpy()
    r.say(f"sample: {is_tr.sum()} train + {(~is_tr).sum()} test X-rays, half pneumothorax; "
          f"no patient overlap: {not (set(sub.patient_id[is_tr]) & set(sub.patient_id[~is_tr]))}")

    feats, score = embed(ds, rows, r)

    r.say("\n=== A. Pneumothorax AUC on the test part ===")
    r.say(f"CheXpert model as is: {auc(score[~is_tr], y[~is_tr]):.3f}")
    mu, sd = feats[is_tr].mean(0), feats[is_tr].std(0) + 1e-6
    z = (feats - mu) / sd
    probe = LogisticRegression(max_iter=3000, C=0.05).fit(z[is_tr], y[is_tr])
    p = probe.predict_proba(z)[:, 1]
    r.say(f"probe trained on NIH labels: {auc(p[~is_tr], y[~is_tr]):.3f}")
    for name, mask in [("first scans", ~fu), ("follow-ups", fu), ("AP", ap), ("PA", ~ap)]:
        m = ~is_tr & mask
        if y[m].sum() >= 10 and (~y[m]).sum() >= 10:
            r.say(f"  probe on {name:<11}: AUC {auc(p[m], y[m]):.3f}  (n={m.sum()}, pneumothorax={y[m].sum()})")
    r.say("(a large drop on first scans would mean the probe leans on follow-up cues, e.g. drains)")

    r.say("\n=== B. Sparse autoencoder ===")
    scale = np.linalg.norm(feats[is_tr], axis=1).mean()
    encode, r2 = train_sae(feats[is_tr] / scale)
    acts = encode(feats / scale)
    dead = (acts[is_tr].max(0) == 0).mean()
    r.say(f"M={M}, K={K}: reconstruction R2 {r2:.2f}, dead neurons {dead:.0%}")
    auc_tr = np.array([auc(acts[is_tr, j], y[is_tr]) if acts[is_tr, j].any() else 0.5 for j in range(M)])
    top = np.argsort(-auc_tr)[:5]
    r.say(f"base rates in sample: follow-up {fu.mean():.0%}, AP {ap.mean():.0%}, pneumothorax {y.mean():.0%}")
    for j in top:
        order = np.argsort(-acts[:, j])[:100]
        r.say(f"  neuron {j:>3}: AUC train {auc_tr[j]:.3f}, test {auc(acts[~is_tr, j], y[~is_tr]):.3f} | "
              f"top-100 images: pneumothorax {y[order].mean():.0%}, follow-up {fu[order].mean():.0%}, "
              f"AP {ap[order].mean():.0%} | predicts follow-up: AUC {auc(acts[:, j], fu):.2f}")

    tile = 224
    grid = Image.new("L", (8 * tile, 3 * tile), 0)
    draw = ImageDraw.Draw(grid)
    for row, j in enumerate(top[:3]):
        for col, i in enumerate(np.argsort(-acts[:, j])[:8]):
            im = ds[int(rows[i])]["image"].convert("L").resize((tile, tile))
            grid.paste(im, (col * tile, row * tile))
        draw.rectangle([0, row * tile, 110, row * tile + 22], fill=0)
        draw.text((4, row * tile + 4), f"neuron {j}", fill=255)
    grid.save(os.path.join(HERE, "feasibility_neurons.png"))
    r.say("\nsaved feasibility_neurons.png: one row per top neuron, its 8 strongest X-rays")
    r.save()


if __name__ == "__main__":
    main()
