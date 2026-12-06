"""Hand-label 50 held-out X-rays (chest drain: yes / no / unsure) -> out/gold.csv. About 10 minutes.

Run:  streamlit run app/label_gold.py
The gold labels feed the Chalk evaluation that scores Claude as an annotator.
"""
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
from common import DATA, OUT, SEED, load_images  # noqa: E402

QUESTION = "Is a chest drain (chest tube) visible?"
N = 50
PATH = os.path.join(OUT, "gold.csv")


@st.cache_resource
def setup():
    meta = pd.read_parquet(os.path.join(DATA, "meta.parquet"))
    test = meta[meta.split == "test"]
    rng = np.random.default_rng(SEED + 7)
    rows = np.r_[rng.choice(test.loc[test.target, "row"], N // 2, replace=False),
                 rng.choice(test.loc[~test.target, "row"], N // 2, replace=False)]
    rng.shuffle(rows)
    return [int(r) for r in rows], load_images()


rows, ds = setup()
done = pd.read_csv(PATH) if os.path.exists(PATH) else pd.DataFrame(columns=["row", "question", "expected"])
todo = [r for r in rows if r not in set(done["row"])]
st.title("Gold labels for the annotator check")
st.progress(1 - len(todo) / N, text=f"{N - len(todo)} of {N} labeled")
if not todo:
    st.success(f"Done. Saved {len(done)} labels to out/gold.csv")
    st.stop()
r = todo[0]
st.subheader(QUESTION)
st.image(ds[r]["image"].convert("L").resize((512, 512)), caption=f"row {r}")


def save(answer):
    global done
    if answer != "unsure":
        done = pd.concat([done, pd.DataFrame([{"row": r, "question": QUESTION, "expected": answer}])])
    else:
        done = pd.concat([done, pd.DataFrame([{"row": r, "question": QUESTION, "expected": "unsure"}])])
    done.to_csv(PATH, index=False)


c1, c2, c3 = st.columns(3)
if c1.button("Yes, drain visible", use_container_width=True):
    save("yes"), st.rerun()
if c2.button("No drain", use_container_width=True):
    save("no"), st.rerun()
if c3.button("Unsure (skip)", use_container_width=True):
    save("unsure"), st.rerun()
