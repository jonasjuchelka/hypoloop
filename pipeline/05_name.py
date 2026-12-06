"""Stage 5: Claude names each selected neuron from a picture of its top vs bottom X-rays.

Writes out/grids/n<neuron>.png and out/concepts.json. Light: 15 API calls, cached.
Needs ANTHROPIC_API_KEY in .env. Run:  python pipeline/05_name.py
"""
import json
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from claude_vision import NAME_MODEL, NAME_PROMPT, TYPES, ask, png_b64
from common import CACHE, DATA, OUT, ROOT, RUNS, SEED, Summary, load_images

TILE, SIDE = 224, 4  # 4 x 4 X-rays per panel


def panel(ds, rows, label):
    p = Image.new("L", (SIDE * TILE, SIDE * TILE + 40), 255)
    for k, r in enumerate(rows[:SIDE * SIDE]):
        p.paste(ds[int(r)]["image"].convert("L").resize((TILE, TILE)), ((k % SIDE) * TILE, 40 + (k // SIDE) * TILE))
    ImageDraw.Draw(p).text((8, 10), label, fill=0)
    return p


def make_grid(ds, high_rows, low_rows):
    a, b = panel(ds, high_rows, "A: feature ON"), panel(ds, low_rows, "B: feature OFF")
    g = Image.new("L", (a.width * 2 + 24, a.height), 255)
    g.paste(a, (0, 0)), g.paste(b, (a.width + 24, 0))
    return g


def pick_rows(acts_j, rows, split, rng, n=SIDE * SIDE):
    tr = split == "train"
    order = np.argsort(-np.where(tr, acts_j, -np.inf))
    high = rows[order[:n]]
    off = np.flatnonzero(tr & (acts_j == 0))
    low = rows[rng.choice(off, min(n, len(off)), replace=False)]
    return high, low


def main():
    from anthropic import Anthropic
    from dotenv import load_dotenv

    load_dotenv(os.path.join(ROOT, ".env"))
    s = Summary("05_name")
    rows = np.load(os.path.join(DATA, "emb_rows.npy"))
    meta = pd.read_parquet(os.path.join(DATA, "meta.parquet")).set_index("row").loc[rows]
    acts = np.load(os.path.join(RUNS, "acts_seed0.npy"))
    neurons = pd.read_csv(os.path.join(OUT, "neurons.csv"))
    ds, client, rng = load_images(), Anthropic(), np.random.default_rng(SEED)
    os.makedirs(os.path.join(OUT, "grids"), exist_ok=True)
    concepts = []
    for j in neurons["neuron"]:
        high, low = pick_rows(acts[:, j].astype(np.float32), rows, meta["split"].to_numpy(), rng)
        grid = make_grid(ds, high, low)
        grid.save(os.path.join(OUT, "grids", f"n{j}.png"))
        try:
            ans = ask(client, NAME_MODEL, png_b64(grid, max_side=1568), NAME_PROMPT, max_tokens=4096,
                      cache_dir=os.path.join(CACHE, "name"), key=f"n{j}-{list(high)}")
        except Exception as e:  # noqa: BLE001  one bad reply must not stop the run: skip this neuron
            s.say(f"  n{j:>4}: skipped ({type(e).__name__}: {str(e)[:80]})")
            continue
        if not ans.get("question"):
            s.say(f"  n{j:>4}: skipped (no question in reply)")
            continue
        ans["type"] = ans.get("type") if ans.get("type") in TYPES else "unclear"
        concepts.append({"neuron": int(j), **ans, "high_rows": [int(r) for r in high]})
        s.say(f"  n{j:>4}: {ans.get('name')}  [{ans['type']}]")
    json.dump(concepts, open(os.path.join(OUT, "concepts.json"), "w"), indent=1)
    s.say(f"named {len(concepts)} neurons with {NAME_MODEL}; grids in out/grids/")
    s.save()


if __name__ == "__main__":
    main()
