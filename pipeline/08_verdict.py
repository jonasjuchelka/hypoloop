"""Stage 8: rule-based verdict per concept + a short explanation written by Claude.

The rules decide; Claude only explains (never overrides). Writes out/verdicts.json.
Run:  python pipeline/08_verdict.py        (HYPO_NO_LLM=1 uses template explanations)
"""
import json
import os

import pandas as pd

from common import OUT, ROOT, Summary

SHORTCUT_TYPES = {"device or treatment", "image artifact or positioning"}
VERDICTS = ["rejected", "unstable", "shortcut", "context-dependent", "confirmed"]


def verdict(r):
    """Rules from SPEC.md, applied in order; returns (verdict, reason)."""
    if not (r["auc_test"] > 0.6):
        return "rejected", f"does not predict on unseen patients (test AUC {r['auc_test']:.2f})"
    if not (r["p_bonferroni"] < 0.05):
        return "rejected", f"Claude's labels for it do not predict the outcome (p={r['p_bonferroni']:.2g})"
    if r["seeds_matched"] < 2:
        return "unstable", f"comes back in only {r['seeds_matched']} of 2 retrained SAEs"
    if r["type"] in SHORTCUT_TYPES:
        return "shortcut", f"it is a {r['type']}, not a sign of disease"
    if r["shortcut_ratio"] == r["shortcut_ratio"] and r["shortcut_ratio"] > 3:
        return "shortcut", f"its effect is {r['shortcut_ratio']:.1f}x larger on follow-up or AP scans"
    if not r["sign_consistent"]:
        return "context-dependent", "its effect flips direction in some patient groups"
    return "confirmed", "passes every check"


def explain(client, r, v, reason):
    prompt = ("In 2-3 plain sentences for a hackathon demo, explain this audit verdict for a visual concept a "
              "chest X-ray model uses to predict pneumothorax. Do not change the verdict.\n"
              f"Concept: {r['name']}\nVerdict: {v} ({reason})\nEvidence: {json.dumps(r, default=str)}")
    msg = client.messages.create(model="claude-sonnet-5-5", max_tokens=200,
                                 messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


def main():
    s = Summary("08_verdict")
    tab = pd.read_csv(os.path.join(OUT, "checks.csv"))
    client = None
    if os.environ.get("HYPO_NO_LLM") != "1":
        from anthropic import Anthropic
        from dotenv import load_dotenv

        load_dotenv(os.path.join(ROOT, ".env"))
        client = Anthropic()
    out = []
    for r in tab.to_dict("records"):
        v, reason = verdict(r)
        text = explain(client, r, v, reason) if client else f"Verdict: {v}, because {reason}."
        out.append({**r, "verdict": v, "reason": reason, "explanation": text})
    json.dump(out, open(os.path.join(OUT, "verdicts.json"), "w"), indent=1, default=str)
    counts = pd.Series([o["verdict"] for o in out]).value_counts().to_dict()
    s.say(f"verdicts: {counts}")
    for o in out:
        if o["verdict"] == "shortcut":
            s.say(f"  shortcut: {o['name']} ({o['reason']})")
    s.save()


if __name__ == "__main__":
    main()
