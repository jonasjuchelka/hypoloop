"""Shared helpers for the HypoLoop data test (imported by 00, 01 and 02)."""
import glob
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
HF_DATASET = "chehablab/NIHChestXR"

# Label index -> name, from the chehablab/NIHChestXR dataset card ("Labels / Classes" table).
LABELS = ["No Finding", "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass",
          "Nodule", "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema",
          "Fibrosis", "Pleural Thickening", "Hernia"]

# Official NIH metadata + official patient-wise split lists, mirrored on Hugging Face (no login).
META_REPO = "alkzar90/NIH-Chest-X-ray-dataset"
META_FILES = ["data/Data_Entry_2017_v2020.csv", "data/train_val_list.txt", "data/test_list.txt"]


class Report:
    """Prints lines and saves them to a text file you can paste to Claude."""

    def __init__(self, name):
        self.path = os.path.join(HERE, name)
        self.lines = []

    def say(self, *parts):
        text = " ".join(str(p) for p in parts)
        print(text, flush=True)
        self.lines.append(text)

    def save(self):
        with open(self.path, "w") as f:
            f.write("\n".join(self.lines) + "\n")
        print(f"\nSaved {self.path}")


def to_names(v):
    """One labels cell -> list of disease names (handles numbers, names, or 'A|B' text)."""
    if v is None:
        return []
    v = v.split("|") if isinstance(v, str) else list(v)
    return [LABELS[int(x)] if str(x).isdigit() else str(x) for x in v]


def add_columns(meta):
    """Adds names, ptx, followup and image_index (NIH file name, e.g. 00000003_007.png)."""
    meta = meta.copy()
    meta["names"] = meta["labels"].map(to_names)
    meta["ptx"] = meta["names"].map(lambda v: "Pneumothorax" in v)
    meta["followup"] = pd.to_numeric(meta["scan_id"], errors="coerce")
    pid = pd.to_numeric(meta["patient_id"], errors="coerce")
    meta["image_index"] = [f"{int(p):08d}_{int(s):03d}.png" if pd.notna(p) and pd.notna(s) else None
                           for p, s in zip(pid, meta["followup"])]
    return meta


def find_csv():
    """The official NIH metadata CSV if it is in this folder (2017 or v2020 name)."""
    hits = sorted(glob.glob(os.path.join(HERE, "Data_Entry_2017*.csv")))
    return hits[0] if hits else None


def get_meta_files():
    """Downloads the NIH CSV and split lists into this folder; returns a list of status lines."""
    from huggingface_hub import hf_hub_download

    out = []
    for f in META_FILES:
        target = os.path.join(HERE, os.path.basename(f))
        if os.path.exists(target):
            out.append(f"already here: {os.path.basename(f)}")
            continue
        try:
            path = hf_hub_download(META_REPO, f, repo_type="dataset", local_dir=HERE)
            os.replace(path, target)
            out.append(f"downloaded {os.path.basename(f)} ({os.path.getsize(target) / 1e6:.1f} MB)")
        except Exception as e:  # noqa: BLE001
            out.append(f"FAILED {f}: {type(e).__name__}: {e}")
    leftover = os.path.join(HERE, "data")
    if os.path.isdir(leftover) and not os.listdir(leftover):
        os.rmdir(leftover)
    return out


def load_hf():
    """Downloads (first time, about 2.5 GB) and returns the dataset plus its metadata table."""
    from datasets import load_dataset

    ds = load_dataset(HF_DATASET, split="train")
    meta = ds.remove_columns("image").to_pandas()
    return ds, add_columns(meta)
