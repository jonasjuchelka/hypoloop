"""Stage 4: pick the 15 neurons (seed 0) that best predict pneumothorax on the train split.

Method: AUC of each neuron's activation against the label (same idea as HypotheSAEs'
correlation selection), computed on train only; val/test AUCs are reported, not used to pick.
Writes out/neurons.csv.
Run:  python pipeline/04_select.py
"""
import os

import numpy as np
import pandas as pd

from common import DATA, OUT, RUNS, TARGET, Summary, auc

N_SELECT = 15


def neuron_table(acts, y, split, followup_first, ap, n_select=N_SELECT):
    """One row per selected neuron with its AUCs and how its top images look (context)."""
    tr = split == "train"
    scores = np.array([auc(acts[tr, j], y[tr]) if acts[tr, j].any() else 0.5 for j in range(acts.shape[1])])
    top = np.argsort(-scores)[:n_select]
    rows = []
    for j in top:
        order = np.argsort(-acts[:, j])[:100]
        rows.append({
            "neuron": int(j),
            "auc_train": scores[j],
            "auc_val": auc(acts[split == "val", j], y[split == "val"]),
            "auc_test": auc(acts[split == "test", j], y[split == "test"]),
            "active_share": float((acts[tr, j] > 0).mean()),
            "top100_target": float(y[order].mean()),
            "top100_followup": float((~followup_first[order]).mean()),
            "top100_ap": float(ap[order].mean()),
        })
    return pd.DataFrame(rows)


def main():
    s = Summary("04_select")
    rows = np.load(os.path.join(DATA, "emb_rows.npy"))
    meta = pd.read_parquet(os.path.join(DATA, "meta.parquet")).set_index("row").loc[rows]
    acts = np.load(os.path.join(RUNS, "acts_seed0.npy")).astype(np.float32)
    y, split = meta["target"].to_numpy(), meta["split"].to_numpy()
    first, ap = meta["first_scan"].to_numpy(), (meta["view"] == "AP").to_numpy()
    tab = neuron_table(acts, y, split, first, ap)
    tab.to_csv(os.path.join(OUT, "neurons.csv"), index=False)
    s.say(f"base rates: {TARGET.lower()} {y.mean():.0%}, follow-up {(~first).mean():.0%}, AP {ap.mean():.0%}")
    s.say(f"selected {len(tab)} neurons; train AUC {tab.auc_train.min():.2f}-{tab.auc_train.max():.2f}, "
          f"test AUC {tab.auc_test.min():.2f}-{tab.auc_test.max():.2f}")
    for r in tab.head(5).itertuples():
        s.say(f"  neuron {r.neuron:>4}: test AUC {r.auc_test:.2f}, top-100 follow-up {r.top100_followup:.0%}, "
              f"AP {r.top100_ap:.0%}")
    s.say("full table: out/neurons.csv")
    s.save()


if __name__ == "__main__":
    main()
