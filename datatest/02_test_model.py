"""02_test_model.py - can we run the X-ray model we want to audit, and how fast?

Loads the TorchXRayVision DenseNet trained on CheXpert (it never saw these NIH images),
runs it on 256 X-rays (128 with pneumothorax, 128 without) and reports:
  - which diseases the model outputs (is Pneumothorax one of them?)
  - the size of its internal feature vector (what the sparse autoencoder will read)
  - how well it spots pneumothorax on this sample (AUC; 0.5 = guessing, 1.0 = perfect)
  - images per second on your Mac, and the time for 30K and all 112K images

Run:  python 02_test_model.py     (needs 01 to have downloaded the data)
Writes: model_report.txt (paste it to Claude)
"""
import time

import numpy as np

from common import Report, load_hf

WEIGHTS = ["densenet121-res224-chex", "densenet121-res224-all"]  # second = fallback
N_EACH = 128
BATCH = 32


def auc(scores, labels):
    """Area under the ROC curve via the rank formula (no sklearn needed)."""
    scores, labels = np.asarray(scores, float), np.asarray(labels, bool)
    ranks = scores.argsort().argsort() + 1.0
    pos, neg = labels.sum(), (~labels).sum()
    return (ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * neg)


def prep(pil_img, xrv):
    """PIL X-ray -> float array in TorchXRayVision's expected range, 1 x 224 x 224."""
    from PIL import Image

    img = pil_img.convert("L")
    if img.size != (224, 224):
        img = img.resize((224, 224), Image.BILINEAR)
    arr = xrv.datasets.normalize(np.asarray(img, dtype=np.float32), 255)
    return arr[None, ...]


def features_of(model, x, torch):
    """The pooled internal feature vector per image (input to the SAE later)."""
    if hasattr(model, "features2"):
        return model.features2(x)
    f = model.features(x)
    if f.dim() == 4:
        f = torch.nn.functional.adaptive_avg_pool2d(torch.relu(f), 1).flatten(1)
    return f


def main():
    import torch
    import torchxrayvision as xrv

    r = Report("model_report.txt")
    ds, meta = load_hf()
    rng = np.random.default_rng(0)
    pos = rng.choice(meta.index[meta["ptx"]], N_EACH, replace=False)
    neg = rng.choice(meta.index[~meta["ptx"]], N_EACH, replace=False)
    idx = np.concatenate([pos, neg])
    labels = np.r_[np.ones(N_EACH, bool), np.zeros(N_EACH, bool)]

    model, used = None, None
    for w in WEIGHTS:
        m = xrv.models.DenseNet(weights=w)
        if "Pneumothorax" in list(m.pathologies):
            model, used = m, w
            break
        r.say(f"{w}: no Pneumothorax output, trying the next weights")
        model, used = m, w
    r.say("model weights:", used)
    r.say("model outputs:", [p for p in model.pathologies if p])
    k = list(model.pathologies).index("Pneumothorax") if "Pneumothorax" in list(model.pathologies) else None

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device).eval()
    scores, feats, t_model = [], [], 0.0
    with torch.no_grad():
        for s in range(0, len(idx), BATCH):
            batch = np.stack([prep(ds[int(i)]["image"], xrv) for i in idx[s:s + BATCH]])
            x = torch.from_numpy(batch).to(device)
            t0 = time.time()
            try:
                out, f = model(x), features_of(model, x, torch)
            except RuntimeError as e:  # an op not supported on the Apple GPU: fall back to CPU
                r.say(f"{device} failed ({e.__class__.__name__}), switching to cpu")
                device = "cpu"
                model, x = model.to(device), x.to(device)
                out, f = model(x), features_of(model, x, torch)
            if device == "mps":
                torch.mps.synchronize()
            t_model += time.time() - t0
            feats.append(f.cpu().numpy())
            if k is not None:
                scores.append(out[:, k].cpu().numpy())

    feats = np.concatenate(feats)
    speed = len(idx) / t_model
    r.say("device:", device)
    r.say("feature vector per image:", feats.shape[1], "numbers",
          f"| share of zeros: {(feats == 0).mean():.1%}")
    if k is not None:
        r.say(f"pneumothorax AUC on this sample of {len(idx)}: {auc(np.concatenate(scores), labels):.3f}")
    r.say(f"speed (model only): {speed:.0f} images/s -> 30K images ~{30000 / speed / 60:.0f} min, "
          f"all 112K ~{112120 / speed / 60:.0f} min (plus image loading time)")
    r.save()


if __name__ == "__main__":
    main()
