"""Stage 6: Claude labels held-out X-rays for every concept question (Emma p. 6: annotate directly).

Runs as a Chalk function by default (chalk/claude_jobs.py); HYPO_LOCAL=1 runs the same idea locally.
Sample: test split, all hand-labeled gold rows + 150 pneumothorax + 150 other (HYPO_N_ANN per class).
Writes out/annotations.parquet (one row per X-ray, one yes/no column per concept).
Run:  python pipeline/06_annotate.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from claude_vision import ANNOTATE_MODEL, annotate_prompt, ask, png_b64, yes
from common import CACHE, DATA, OUT, ROOT, SEED, Summary

N_EACH = int(os.environ.get("HYPO_N_ANN", 150))


def sample_rows(meta, gold_rows, n_each=N_EACH, seed=SEED):
    rng = np.random.default_rng(seed)
    test = meta[meta.split == "test"]
    pos = rng.choice(test.loc[test.target, "row"].to_numpy(), n_each, replace=False)
    neg = rng.choice(test.loc[~test.target, "row"].to_numpy(), n_each, replace=False)
    return sorted(set(map(int, gold_rows)) | set(map(int, pos)) | set(map(int, neg)))


def to_table(answers, questions):
    recs = []
    for r, a in answers.items():
        if isinstance(a, list):
            recs.append({"row": int(r), **{f"c{i}": a[i] == "yes" for i in range(len(questions))}})
    return pd.DataFrame(recs)


def run_local(rows, questions):
    from anthropic import Anthropic
    from dotenv import load_dotenv

    from common import load_images

    load_dotenv(os.path.join(ROOT, ".env"))
    client, ds, out = Anthropic(), load_images(), {}
    prompt = annotate_prompt(questions)
    for r in rows:
        try:
            a = ask(client, ANNOTATE_MODEL, png_b64(ds[r]["image"]), prompt, cache_dir=os.path.join(CACHE, "ann"),
                    key=f"row{r}")
            out[str(r)] = ["yes" if yes(a.get(str(i + 1), "no")) else "no" for i in range(len(questions))]
        except Exception as e:  # noqa: BLE001
            out[str(r)] = f"error: {type(e).__name__}"
    return out


def main():
    s = Summary("06_annotate")
    meta = pd.read_parquet(os.path.join(DATA, "meta.parquet"))
    concepts = json.load(open(os.path.join(OUT, "concepts.json")))
    questions = [c["question"] for c in concepts]
    gold_path = os.path.join(OUT, "gold.csv")
    gold = pd.read_csv(gold_path)["row"].tolist() if os.path.exists(gold_path) else []
    rows = sample_rows(meta, gold)
    if os.environ.get("HYPO_LOCAL") == "1":
        answers, where = run_local(rows, questions), "locally"
    else:
        sys.path.insert(0, os.path.join(ROOT, "chalk"))
        from claude_jobs import annotate_rows

        answers = json.loads(annotate_rows.remote(json.dumps(rows), json.dumps(questions), ANNOTATE_MODEL))
        where = "on Chalk"
    tab = to_table(answers, questions)
    tab.to_parquet(os.path.join(OUT, "annotations.parquet"))
    errors = sum(1 for a in answers.values() if not isinstance(a, list))
    s.say(f"labeled {len(tab)} X-rays x {len(questions)} concepts {where} with {ANNOTATE_MODEL} "
          f"({errors} failed calls)")
    for i, c in enumerate(concepts[:5]):
        s.say(f"  '{c['name']}': yes on {tab[f'c{i}'].mean():.0%} of sampled X-rays")
    s.save()


if __name__ == "__main__":
    main()
