"""Heavy compute on Chalk: embeddings for all 112K X-rays, the probe and the 3 SAEs, in ONE call.

One call on one machine, because Chalk volumes do not share uncommitted writes between
running instances (docs: compute/volumes). Progress is checkpointed to the volume, so a retry
resumes. Results go back as the return value and are also saved to the volume
(chalk://hypoloop-cache/results/...) for download with `chalk volume cp`.
GPU: set HYPO_GPU to a type your cluster offers (docs list e.g. nvidia-l4, nvidia-a10g,
nvidia-tesla-t4); HYPO_GPU=none runs on CPU.
"""
import base64
import io
import os
import subprocess

import chalkcompute

GPU = os.environ.get("HYPO_GPU", "nvidia-l4:1")
MOUNT = "/cache"
VOLUME = ("hypoloop-cache", MOUNT)
IMAGE = chalkcompute.Image.base("python:3.12-slim").run_commands(
    "pip install torch torchxrayvision datasets pillow numpy scikit-learn scipy hypothesaes"
)
WEIGHTS = "densenet121-res224-chex"
EMB_CHUNK = 8192
_resources = dict(cpu="8", memory="32Gi") if GPU == "none" else dict(gpu=GPU, cpu="8", memory="32Gi")


def pack(**arrays):
    """numpy arrays -> base64 text (results travel as a plain string)."""
    import numpy as np

    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return base64.b64encode(buf.getvalue()).decode()


def unpack(text):
    import numpy as np

    return dict(np.load(io.BytesIO(base64.b64decode(text))))


def chunks(n, size):
    return [(s, min(s + size, n)) for s in range(0, n, size)]


def _commit():
    """Persist volume writes now (docs: run <mount>/.chalk-volume/commit before termination)."""
    hook = os.path.join(MOUNT, ".chalk-volume", "commit")
    if os.path.exists(hook):
        subprocess.run([hook], check=False)


def _topk(acts, k):
    import numpy as np

    idx = np.argsort(-acts, axis=1)[:, :k]
    return idx.astype(np.int16), np.take_along_axis(acts, idx, axis=1).astype(np.float16)


@chalkcompute.function(image=IMAGE, volumes=[VOLUME], retries=1, **_resources)
def pipeline_job(m: int, k: int, rows_b64: str, tag: str) -> str:
    """Embeds every X-ray, trains the probe and 3 SAEs; returns compact results."""
    os.environ["HF_HOME"] = f"{MOUNT}/hf"
    import numpy as np
    import torch
    import torchxrayvision as xrv
    from datasets import load_dataset
    from hypothesaes.quickstart import train_sae
    from PIL import Image
    from sklearn.linear_model import LogisticRegression

    rows = unpack(rows_b64)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = load_dataset("chehablab/NIHChestXR", split="train")
    _commit()
    model = xrv.models.DenseNet(weights=WEIGHTS).to(dev).eval()
    kp = list(model.pathologies).index("Pneumothorax")

    feats, score = [], []
    os.makedirs(f"{MOUNT}/emb", exist_ok=True)
    for a, b in chunks(len(ds), EMB_CHUNK):
        part = f"{MOUNT}/emb/{WEIGHTS}_{a:06d}_{b:06d}.npz"
        if os.path.exists(part):
            z = np.load(part)
            feats.append(z["feats"]), score.append(z["score"])
            continue
        f_chunk, s_chunk = [], []
        sub = ds.select(range(a, b))
        with torch.no_grad():
            for s in range(0, len(sub), 256):
                imgs = sub[s:s + 256]["image"]
                arr = np.stack([xrv.datasets.normalize(np.asarray(
                    im.convert("L").resize((224, 224), Image.BILINEAR), dtype=np.float32), 255)[None]
                    for im in imgs])
                x = torch.from_numpy(arr).to(dev)
                f = model.features(x)
                f = torch.nn.functional.adaptive_avg_pool2d(torch.relu(f), 1).flatten(1) if f.dim() == 4 else f
                f_chunk.append(f.cpu().numpy().astype(np.float16))
                s_chunk.append(model(x)[:, kp].cpu().numpy().astype(np.float32))
        np.savez(part, feats=np.concatenate(f_chunk), score=np.concatenate(s_chunk))
        _commit()
        feats.append(np.concatenate(f_chunk)), score.append(np.concatenate(s_chunk))
    x_all = np.concatenate(feats).astype(np.float32)
    score = np.concatenate(score)

    tr, va = rows["train"], rows["val"]
    mu, sd = x_all[tr].mean(0), x_all[tr].std(0) + 1e-6
    probe = LogisticRegression(max_iter=3000, C=0.05).fit((x_all[tr] - mu) / sd, rows["y_train"])
    probe_score = probe.predict_proba((x_all - mu) / sd)[:, 1].astype(np.float32)

    x_sae = x_all / np.linalg.norm(x_all[tr], axis=1).mean()
    out = dict(score=score, probe=probe_score, device=np.array([dev]))
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        np.random.seed(seed)
        sae = train_sae(embeddings=x_sae[tr], M=m, K=k, checkpoint_dir=f"{MOUNT}/sae/{tag}_seed{seed}",
                        val_embeddings=x_sae[va], show_progress=False)
        acts = np.asarray(sae.get_activations(torch.tensor(x_sae, dtype=torch.float)), dtype=np.float32)
        out[f"idx{seed}"], out[f"vals{seed}"] = _topk(acts, k)
        out[f"dead{seed}"] = np.array([float((acts[tr].max(0) == 0).mean())])
        _commit()
    text = pack(**out)
    os.makedirs(f"{MOUNT}/results", exist_ok=True)
    with open(f"{MOUNT}/results/{tag}.txt", "w") as fh:
        fh.write(text)
    _commit()
    return text
