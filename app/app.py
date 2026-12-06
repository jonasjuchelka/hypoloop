"""HypoLoop demo app: what does the chest X-ray model look at, and should we trust it?

Reads only cached files in out/ (no API calls), so the demo cannot fail on Wi-Fi.
Run:  streamlit run app/app.py
"""
import json
import os

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, LOGS = os.path.join(ROOT, "out"), os.path.join(ROOT, "logs")
COLORS = {"confirmed": "green", "shortcut": "red", "unstable": "orange", "context-dependent": "violet",
          "rejected": "gray"}

st.set_page_config(page_title="HypoLoop", layout="wide")


@st.cache_data
def load():
    v = pd.DataFrame(json.load(open(os.path.join(OUT, "verdicts.json"))))
    for col in ("effects", "seed_corr"):
        v[col] = v[col].map(lambda s: json.loads(s) if isinstance(s, str) else s)
    return v


if not os.path.exists(os.path.join(OUT, "verdicts.json")):
    st.error("No results yet: run the pipeline up to pipeline/08_verdict.py first.")
    st.stop()
v = load()

st.title("HypoLoop")
st.caption("What does a chest X-ray model use to predict pneumothorax, and which of it is real medicine?")
looks_real = int(((v.auc_test > 0.6) & (v.p_bonferroni < 0.05)).sum())
c1, c2, c3, c4 = st.columns(4)
c1.metric("Concepts found by the SAE", len(v))
c2.metric("Look real without context", looks_real)
c3.metric("Survive the context checks", int((v.verdict == "confirmed").sum()))
c4.metric("Flagged as shortcuts", int((v.verdict == "shortcut").sum()))

tab1, tab2, tab3 = st.tabs(["Concepts", "Concept detail", "Does it matter?"])

with tab1:
    show = v[["name", "type", "verdict", "auc_test", "seeds_matched", "p_bonferroni", "reason"]].rename(columns={
        "name": "Concept", "type": "Type", "verdict": "Verdict", "auc_test": "Test AUC",
        "seeds_matched": "Seeds matched (of 2)", "p_bonferroni": "p (Bonferroni)", "reason": "Why"})
    st.dataframe(show.style.format({"Test AUC": "{:.2f}", "p (Bonferroni)": "{:.2g}"}),
                 use_container_width=True, hide_index=True)

names = v["name"].tolist()
default = int(v.index[v.verdict == "shortcut"][0]) if (v.verdict == "shortcut").any() else 0
pick = st.sidebar.selectbox("Concept", names, index=default)
r = v[v.name == pick].iloc[0]

with tab2:
    st.subheader(r["name"])
    st.markdown(f"**Verdict:** :{COLORS.get(r['verdict'], 'gray')}[{r['verdict'].upper()}] — {r['reason']}")
    st.write(r["explanation"])
    left, right = st.columns([3, 2])
    grid = os.path.join(OUT, "grids", f"n{int(r['neuron'])}.png")
    if os.path.exists(grid):
        left.image(grid, caption="A: X-rays where the concept is on · B: where it is off")
    checks = [
        ("1. Predicts on unseen patients", r["auc_test"] > 0.6, f"test AUC {r['auc_test']:.2f}"),
        ("2. Comes back in retrained SAEs", r["seeds_matched"] >= 2, f"{r['seeds_matched']} of 2 seeds"),
        ("3. Claude's labels confirm it", r["p_bonferroni"] < 0.05, f"p = {r['p_bonferroni']:.2g}"),
        ("4. Same direction in every context", bool(r["sign_consistent"]), "AP/PA, first/follow-up, sex, age"),
        ("5. Is it disease or anatomy?", r["type"] == "disease or anatomy", r["type"]),
    ]
    for label, ok, detail in checks:
        right.markdown(f"{'✅' if ok else '❌'} **{label}** — {detail}")
    eff = pd.Series(r["effects"], dtype=float).rename("effect (log odds)")
    if len(eff):
        right.caption("Effect of the concept inside each patient group")
        right.bar_chart(eff)

with tab3:
    st.subheader("Is the model right for the right reason?")
    a, b = st.columns(2)
    a.metric(f"Model AUC on cases WITH '{r['name']}'", f"{r['auc_with']:.2f}")
    b.metric(f"Model AUC on cases WITHOUT it", f"{r['auc_without']:.2f}",
             delta=f"{r['auc_without'] - r['auc_with']:+.2f}")
    st.caption("Reference from the literature: on ChestX-ray14 a pneumothorax model scored AUC 0.94 with a "
               "chest drain and 0.77 without (Oakden-Rayner et al. 2020). One demo run; not a clinical claim.")

with st.sidebar:
    st.markdown("### What Chalk did")
    for name in ("run_gpu", "06_annotate", "chalk_eval"):
        path = os.path.join(LOGS, f"{name}.log")
        if os.path.exists(path):
            st.caption(open(path).read().strip().splitlines()[0])
