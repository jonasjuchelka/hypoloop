"""01_check_data.py - how good is the NIH ChestX-ray14 data for HypoLoop?

Run:  python 01_check_data.py      (first run downloads about 2.5 GB, cached afterwards)
Writes: data_report.txt and grid_pneumothorax.png (send both to Claude)
"""
import os

import pandas as pd
from PIL import Image

from common import HERE, Report, find_csv, load_hf


def analyse(meta, get_image, csv_path, r):
    n = len(meta)
    r.say("=== 1. Size ===")
    r.say("images:", n, "| patients:", meta["patient_id"].nunique())
    per = meta.groupby("patient_id").size()
    r.say(f"images per patient: median {per.median():.0f}, max {per.max()}")
    r.say("example rows:", meta[["patient_id", "scan_id", "image_index"]].head(3).to_dict("records"))

    r.say("\n=== 2. Labels ===")
    counts = meta["names"].explode().value_counts()
    for name, c in counts.items():
        r.say(f"  {name:<20} {c:>7}  ({c / n:.1%})")
    r.say(f"images with 2+ labels: {(meta['names'].map(len) > 1).mean():.1%}")
    r.say("pneumothorax images:", int(meta["ptx"].sum()),
          "| patients with one:", meta.loc[meta["ptx"], "patient_id"].nunique())

    r.say("\n=== 3. Age and sex ===")
    age = pd.to_numeric(meta["age"], errors="coerce")
    r.say(f"age: median {age.median():.0f}, over 100 (likely errors): {(age > 100).sum()}")
    r.say("sex:", meta["sex"].value_counts().to_dict())
    r.say("pneumothorax share by sex:", meta.groupby("sex")["ptx"].mean().round(4).to_dict())

    r.say("\n=== 4. First scan vs follow-up ===")
    first = meta["followup"] == 0
    r.say(f"first scans: {first.sum()}, follow-ups: {(~first).sum()}")
    r.say(f"pneumothorax share on first scans: {meta.loc[first, 'ptx'].mean():.2%}, "
          f"on follow-ups: {meta.loc[~first, 'ptx'].mean():.2%}")
    r.say("(much higher on follow-ups would hint at treated cases, e.g. drains)")

    r.say("\n=== 5. Official NIH CSV (view position) + official split ===")
    if csv_path:
        nih = pd.read_csv(csv_path)
        r.say("file:", os.path.basename(csv_path), "| columns:", list(nih.columns))
        m = meta.merge(nih, left_on="image_index", right_on="Image Index", how="left")
        matched = int(m["Image Index"].notna().sum())
        r.say("rows matched to the CSV:", matched, "of", n)
        if matched:
            same_label = (m["Finding Labels"].str.contains("Pneumothorax", na=False) == m["ptx"]).mean()
            r.say(f"pneumothorax label agrees with CSV: {same_label:.2%}")
            r.say("view position:", m["View Position"].value_counts().to_dict())
            r.say("pneumothorax share by view:", m.groupby("View Position")["ptx"].mean().round(4).to_dict())
            tab = m.groupby([m["followup"] == 0, "View Position"])["ptx"].agg(["mean", "size"]).round(4)
            r.say("pneumothorax share by (first scan?, view):\n" + tab.to_string())
        test_list = os.path.join(HERE, "test_list.txt")
        if os.path.exists(test_list):
            test = set(open(test_list).read().split())
            in_test = meta["image_index"].isin(test)
            leak = set(meta.loc[in_test, "patient_id"]) & set(meta.loc[~in_test, "patient_id"])
            r.say(f"official test split: {in_test.sum()} images; patients in both splits: {len(leak)}")
    else:
        r.say("no Data_Entry_2017*.csv in this folder (run 00 first)")

    r.say("\n=== 6. Images ===")
    first_img = get_image(0)
    r.say("example image:", first_img.size, first_img.mode)
    ptx_idx = list(meta.index[meta["ptx"]][:16])
    neg_idx = list(meta.index[meta["names"].map(lambda v: v == ["No Finding"])][:16])
    tile = 224
    grid = Image.new("L", (8 * tile, 4 * tile), 0)
    for k, i in enumerate(ptx_idx + neg_idx):
        im = get_image(int(i)).convert("L").resize((tile, tile))
        grid.paste(im, ((k % 8) * tile, (k // 8) * tile))
    grid.save(os.path.join(HERE, "grid_pneumothorax.png"))
    r.say(f"saved grid_pneumothorax.png: top 2 rows = {len(ptx_idx)} pneumothorax, "
          f"bottom 2 rows = {len(neg_idx)} no finding")


if __name__ == "__main__":
    rep = Report("data_report.txt")
    ds, meta = load_hf()
    analyse(meta, lambda i: ds[i]["image"], find_csv(), rep)
    rep.save()
