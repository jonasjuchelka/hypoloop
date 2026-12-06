"""Stage 2: embed the subset with the audited model (CheXpert DenseNet), resumable.

Writes data/emb.npy (float16, one 1,024-number row per subset image), data/score.npy (model's
pneumothorax output) and data/emb_rows.npy (dataset row of each embedding).
Run:  python pipeline/02_embed.py          (HYPO_SMOKE=1 -> first 500 subset images)
"""
import os
import time

import numpy as np
import pandas as pd

from common import DATA, SMOKE, TARGET, Summary, auc, load_images

WEIGHTS = "densenet121-res224-chex"
BATCH, CHUNK = 64, 2048
PARTS = os.path.join(DATA, "emb_parts")


def embed_rows(rows, embed_batch, parts_dir=PARTS, chunk=CHUNK, log=print):
    """Embeds rows chunk by chunk; finished chunks are saved and skipped on rerun (resumable)."""
    os.makedirs(parts_dir, exist_ok=True)
    feats, scores = [], []
    for c, start in enumerate(range(0, len(rows), chunk)):
        part = os.path.join(parts_dir, f"part_{c:04d}.npz")
        todo = rows[start:start + chunk]
        if os.path.exists(part):
            z = np.load(part)
            if len(z["rows"]) == len(todo) and (z["rows"] == todo).all():
                feats.append(z["feats"]), scores.append(z["score"])
                continue
        f, sc = embed_batch(todo)
        np.savez(part, rows=todo, feats=f.astype(np.float16), score=sc.astype(np.float32))
        feats.append(f.astype(np.float16)), scores.append(sc.astype(np.float32))
        log(f"  chunk {c + 1}/{-(-len(rows) // chunk)} done")
    return np.concatenate(feats), np.concatenate(scores)


def make_embedder():
    import torch
    import torchxrayvision as xrv
    from PIL import Image

    ds = load_images()
    model = xrv.models.DenseNet(weights=WEIGHTS)
    k = list(model.pathologies).index(TARGET)
    state = {"device": "mps" if torch.backends.mps.is_available() else "cpu"}
    model = model.to(state["device"]).eval()

    def prep(img):
        img = img.convert("L")
        if img.size != (224, 224):
            img = img.resize((224, 224), Image.BILINEAR)
        return xrv.datasets.normalize(np.asarray(img, dtype=np.float32), 255)[None, ...]

    def features(x):
        f = model.features(x)
        return torch.nn.functional.adaptive_avg_pool2d(torch.relu(f), 1).flatten(1) if f.dim() == 4 else f

    def embed_batch(rows):
        nonlocal model
        out_f, out_s = [], []
        with torch.no_grad():
            for s in range(0, len(rows), BATCH):
                imgs = ds[[int(i) for i in rows[s:s + BATCH]]]["image"]
                x = torch.from_numpy(np.stack([prep(im) for im in imgs])).to(state["device"])
                try:
                    o, f = model(x), features(x)
                except RuntimeError:
                    state["device"] = "cpu"
                    model, x = model.to("cpu"), x.to("cpu")
                    o, f = model(x), features(x)
                out_f.append(f.cpu().numpy()), out_s.append(o[:, k].cpu().numpy())
        return np.concatenate(out_f), np.concatenate(out_s)

    return embed_batch, state


def main():
    s = Summary("02_embed")
    m = pd.read_parquet(os.path.join(DATA, "meta.parquet"))
    sub = m[m.in_subset]
    rows = sub["row"].to_numpy()[:500] if SMOKE else sub["row"].to_numpy()
    embed_batch, state = make_embedder()
    t0 = time.time()
    feats, score = embed_rows(rows, embed_batch, parts_dir=PARTS + ("_smoke" if SMOKE else ""))
    np.save(os.path.join(DATA, "emb.npy"), feats)
    np.save(os.path.join(DATA, "score.npy"), score)
    np.save(os.path.join(DATA, "emb_rows.npy"), rows)

    meta = m.set_index("row").loc[rows]
    test = (meta["split"] == "test").to_numpy()
    y = meta["target"].to_numpy()
    s.say(f"embedded {len(rows)} X-rays, {feats.shape[1]} features each, {time.time() - t0:.0f}s, "
          f"device {state['device']}")
    s.say(f"missing values: {int(np.isnan(feats.astype(np.float32)).sum())}")
    s.say(f"model {TARGET} AUC on test part: {auc(score[test], y[test]):.3f} "
          f"(n={test.sum()}, positives={int(y[test].sum())})")
    s.save()


if __name__ == "__main__":
    main()
