"""Stage 3: train the sparse autoencoder 3 times (seeds 0, 1, 2) with Emma's lab's HypotheSAEs.

Writes runs/sae_seed{s}/ (HypotheSAEs checkpoint) and runs/acts_seed{s}.npy (activations for
every embedded X-ray, same order as data/emb_rows.npy).
Run:  python pipeline/03_sae.py      (HYPO_M / HYPO_K override the size; defaults 512 / 8)
"""
import os

import numpy as np
import pandas as pd

from common import DATA, RUNS, Summary

M = int(os.environ.get("HYPO_M", 512))
K = int(os.environ.get("HYPO_K", 8))
SEEDS = (0, 1, 2)


def load_inputs():
    emb = np.load(os.path.join(DATA, "emb.npy")).astype(np.float32)
    rows = np.load(os.path.join(DATA, "emb_rows.npy"))
    meta = pd.read_parquet(os.path.join(DATA, "meta.parquet")).set_index("row").loc[rows]
    split = meta["split"].to_numpy()
    scale = np.linalg.norm(emb[split == "train"], axis=1).mean()  # unit-ish scale for training
    return emb / scale, split


def sparsity_stats(acts, k):
    active = (acts > 0).sum(1)
    return {"dead_share": float((acts.max(0) == 0).mean()),
            "mean_active": float(active.mean()),
            "rows_over_k": int((active > k).sum())}


def main():
    import torch
    from hypothesaes.quickstart import train_sae

    s = Summary("03_sae")
    x, split = load_inputs()
    s.say(f"train {int((split == 'train').sum())}, val {int((split == 'val').sum())} X-rays; M={M}, K={K}")
    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        sae = train_sae(embeddings=x[split == "train"], M=M, K=K,
                        checkpoint_dir=os.path.join(RUNS, f"sae_seed{seed}"),
                        val_embeddings=x[split == "val"], show_progress=False)
        acts = np.asarray(sae.get_activations(torch.tensor(x, dtype=torch.float)), dtype=np.float32)
        np.save(os.path.join(RUNS, f"acts_seed{seed}.npy"), acts.astype(np.float16))
        st = sparsity_stats(acts[split == "train"], K)
        s.say(f"seed {seed}: dead neurons {st['dead_share']:.0%}, active per X-ray {st['mean_active']:.1f}, "
              f"rows with more than K active {st['rows_over_k']}")
    s.save()


if __name__ == "__main__":
    main()
