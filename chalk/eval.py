"""Chalk evaluation: how often does Claude agree with your hand labels (out/gold.csv)?

Uses the documented SDK: DatasetClient().upload, Evaluation.create(..., scorers=[...]), run().wait().
Run:  python chalk/eval.py          (HYPO_ANNOTATE_MODEL=claude-sonnet-5-5 to compare a stronger model)
Prints the accuracy; the run with per-row traces is in the Chalk dashboard (Evaluations).
"""
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "pipeline"))
sys.path.insert(0, HERE)
from common import OUT, Summary  # noqa: E402


def main():
    import chalkcompute
    from claude_jobs import annotate_one

    s = Summary("chalk_eval")
    gold = pd.read_csv(os.path.join(OUT, "gold.csv"))
    gold = gold[gold.expected.isin(["yes", "no"])]
    rows = [{"row": int(r.row), "question": r.question, "expected": r.expected} for r in gold.itertuples()]
    model = os.environ.get("HYPO_ANNOTATE_MODEL", "claude-haiku-5-5")
    name = f"drain-gold-{int(time.time())}"
    dataset = chalkcompute.DatasetClient().upload(name, rows)
    evaluation = chalkcompute.Evaluation.create(name, dataset=dataset, task=annotate_one,
                                                scorers=[chalkcompute.scorers.exact_match(name="agrees")])
    run = evaluation.run(metadata={"model": model}).wait()
    res = chalkcompute.DatasetClient().read(run.result_dataset)
    df = res.to_pandas() if hasattr(res, "to_pandas") else pd.DataFrame(res)
    col = next((c for c in df.columns if c.startswith("agrees") and not c.endswith("error")), None)
    acc = float(df[col].mean()) if col else float("nan")
    s.say(f"Chalk evaluation '{name}': {len(rows)} hand labels, annotator {model}, agreement {acc:.0%}")
    s.say(f"run status: {getattr(run, 'status', 'see dashboard')}")
    s.save()


if __name__ == "__main__":
    main()
