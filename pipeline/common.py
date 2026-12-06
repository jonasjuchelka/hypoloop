"""Shared paths and helpers for the HypoLoop pipeline."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RUNS, OUT, CACHE, LOGS = (os.path.join(ROOT, d) for d in ("data", "runs", "out", "cache", "logs"))
DATATEST = os.path.join(ROOT, "datatest")
for _d in (DATA, RUNS, OUT, CACHE, LOGS):
    os.makedirs(_d, exist_ok=True)

SMOKE = os.environ.get("HYPO_SMOKE") == "1"
SEED = 0

# Label index -> name, from the chehablab/NIHChestXR dataset card.
LABELS = ["No Finding", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
          "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
          "Fibrosis", "Pleural Thickening", "Hernia"]
TARGET = "Pneumothorax"


class Summary:
    """Short console summary (max 15 lines) that is also saved to logs/<name>.log."""

    def __init__(self, name):
        self.name, self.lines = name, []

    def say(self, *parts):
        text = " ".join(str(p) for p in parts)
        self.lines.append(text)
        print(text, flush=True)

    def save(self):
        if len(self.lines) > 15:
            print(f"[warning] summary has {len(self.lines)} lines; keep it at 15 or fewer", file=sys.stderr)
        with open(os.path.join(LOGS, f"{self.name}.log"), "w") as f:
            f.write("\n".join(self.lines) + "\n")


def auc(scores, labels):
    """Tie-aware ROC AUC (sparse activations have many ties)."""
    from scipy.stats import rankdata

    labels = np.asarray(labels, bool)
    pos, neg = labels.sum(), (~labels).sum()
    if pos == 0 or neg == 0:
        return float("nan")
    ranks = rankdata(scores)
    return float((ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def load_images():
    """The Hugging Face dataset (images decoded on access). Cached locally after the data test."""
    from datasets import load_dataset

    return load_dataset("chehablab/NIHChestXR", split="train")
