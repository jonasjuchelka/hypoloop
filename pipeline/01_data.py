"""Stage 1: build data/meta.parquet (one row per X-ray, with context, split and subset flag).

Run:  python pipeline/01_data.py            (HYPO_N=30000 sets the subset size; HYPO_SMOKE=1 -> 500)
"""
import os

import numpy as np
import pandas as pd

from common import DATA, DATATEST, LABELS, SEED, SMOKE, TARGET, Summary, load_images

N_SUBSET = 500 if SMOKE else int(os.environ.get("HYPO_N", 30000))
VAL_FRAC = 0.15


def to_names(v):
    v = v.split("|") if isinstance(v, str) else list(v)
    return [LABELS[int(x)] if str(x).isdigit() else str(x) for x in v]


def build_meta(hf, nih, test_images):
    """hf: patient_id, scan_id, age, sex, labels (one row per HF dataset row, in order)."""
    m = pd.DataFrame({
        "row": np.arange(len(hf)),
        "patient_id": pd.to_numeric(hf["patient_id"]).astype(int).to_numpy(),
        "followup": pd.to_numeric(hf["scan_id"]).astype(int).to_numpy(),
        "age": pd.to_numeric(hf["age"], errors="coerce").to_numpy(),
        "sex": hf["sex"].to_numpy(),
    })
    names = hf["labels"].map(to_names)
    m["labels"] = names.map("|".join).to_numpy()
    m["target"] = names.map(lambda v: TARGET in v).to_numpy()
    m["image_index"] = [f"{p:08d}_{s:03d}.png" for p, s in zip(m.patient_id, m.followup)]
    view = nih.set_index("Image Index")["View Position"]
    m["view"] = m["image_index"].map(view)
    m["first_scan"] = m["followup"] == 0
    m["split"] = assign_splits(m, test_images)
    return m


def assign_splits(m, test_images, val_frac=VAL_FRAC, seed=SEED):
    """Official NIH test list -> test; the remaining patients split train/val by patient."""
    split = np.where(m["image_index"].isin(test_images), "test", "train").astype(object)
    rest = np.unique(m.loc[split == "train", "patient_id"])
    rng = np.random.default_rng(seed)
    val_pat = set(rng.choice(rest, int(round(len(rest) * val_frac)), replace=False))
    split[(split == "train") & m["patient_id"].isin(val_pat).to_numpy()] = "val"
    return split


def choose_subset(m, n_total, seed=SEED):
    """Every target-positive image (up to n_total/2), plus random negatives, same split mix."""
    rng = np.random.default_rng(seed)
    keep = np.zeros(len(m), bool)
    pos = np.flatnonzero(m["target"].to_numpy())
    if len(pos) > n_total // 2:
        pos = rng.choice(pos, n_total // 2, replace=False)
    keep[pos] = True
    neg_pool = m.index[~m["target"]].to_numpy()
    n_neg = n_total - keep.sum()
    share = m.loc[neg_pool, "split"].value_counts(normalize=True)
    for s, frac in share.items():
        pool = neg_pool[m.loc[neg_pool, "split"].to_numpy() == s]
        keep[rng.choice(pool, min(len(pool), int(round(n_neg * frac))), replace=False)] = True
    return keep


def leaks(m):
    """Number of patients that appear in more than one split (must be 0)."""
    return int((m.groupby("patient_id")["split"].nunique() > 1).sum())


def main():
    s = Summary("01_data")
    hf = load_images().remove_columns("image").to_pandas()
    nih = pd.read_csv(os.path.join(DATATEST, "Data_Entry_2017_v2020.csv"))
    test_images = set(open(os.path.join(DATATEST, "test_list.txt")).read().split())
    m = build_meta(hf, nih, test_images)
    dropped = int((m["age"] > 100).sum())
    m = m[m["age"] <= 100].reset_index(drop=True)
    m["in_subset"] = choose_subset(m, N_SUBSET)
    m.to_parquet(os.path.join(DATA, "meta.parquet"))

    s.say(f"rows {len(m)} (dropped {dropped} with age > 100), patients {m.patient_id.nunique()}, "
          f"view known {m.view.notna().mean():.1%}")
    for sp in ("train", "val", "test"):
        part = m[m.split == sp]
        s.say(f"{sp:<5}: {len(part):>6} images, {part.patient_id.nunique():>5} patients, "
              f"{int(part.target.sum()):>4} {TARGET.lower()}")
    sub = m[m.in_subset]
    s.say(f"subset: {len(sub)} images ({int(sub.target.sum())} {TARGET.lower()}), "
          f"by split {sub.split.value_counts().to_dict()}")
    s.say(f"patients in more than one split: {leaks(m)}")
    s.save()


if __name__ == "__main__":
    main()
