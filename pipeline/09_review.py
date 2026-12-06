"""Stage 9: independent expert review of all results by Fable and Opus (light: a few API calls, fine on the Mac).

Code computes the evidence; AI only critiques it. Every reviewer gets the same evidence pack (numbers + key plots)
and a rubric from the literature, answers on its own, and the disagreements are listed for Jonas to judge.
Models: HYPO_REVIEW_MODELS (default claude-fable-5-2,claude-opus-5-5). A model this API key cannot use is skipped
and noted in the report. Writes out/review.json and out/review.md.
"""
import base64
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, ROOT, Summary  # noqa: E402

MODELS = os.environ.get("HYPO_REVIEW_MODELS", "claude-fable-5-2,claude-opus-5-5").split(",")
VERDICTS = ["supported", "weak", "not supported", "no evidence"]
RUBRIC = [
    "Held-out evaluation: are the claims measured on unseen patients (patient-level split), with confidence intervals?",
    "Baselines: does the trained SAE beat a random-direction SAE and the shuffled-label null (Sanity Checks for SAEs, "
    "arXiv 2602.14111)?",
    "Stability: do the key concepts come back when the SAE is retrained with other seeds?",
    "Shortcuts and hidden stratification: are effects consistent across AP/PA, first scan/follow-up, sex and age "
    "(Oakden-Rayner et al. 2020)?",
    "Labels: do independent models agree on the concept labels well enough to trust the Fisher tests?",
    "Multiple testing: is anything claimed that fails the Bonferroni correction?",
    "Effect size: is the model's AUC with vs without each flagged concept different enough to matter?",
    "Over-claiming: what would a skeptical reviewer (for example Emma Pierson) say is not supported by this evidence?",
]
FILES = ["out/verdicts.json", "out/checks.csv", "out/neurons.csv", "logs/monitor_report.md", "night/results.json"]
IMAGES = ["night/5_baselines.png", "night/4_seed_stability.png", "night/1_roc.png", "night/3_sae_sweep.png"]


def evidence(root=None, max_chars=6000):
    """Text of every result file that exists (trimmed) and the paths of the key plots."""
    root, parts = root or ROOT, []
    for f in FILES:
        p = os.path.join(root, f)
        if os.path.exists(p):
            txt = open(p).read()
            if f == "night/results.json":  # drop long curve arrays, keep the numbers
                d = json.loads(txt)
                for c in d.get("roc", {}).values():
                    c.pop("fpr", None), c.pop("tpr", None)
                d.get("baselines", {}).pop("null_best", None)
                txt = json.dumps(d)
            parts.append(f"### {f}\n{txt[:max_chars]}")
    imgs = [os.path.join(root, f) for f in IMAGES if os.path.exists(os.path.join(root, f))]
    return "\n\n".join(parts), imgs


def prompt(text):
    items = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(RUBRIC))
    return ("You are an independent, skeptical reviewer of a machine-learning audit. A chest X-ray model predicts "
            "pneumothorax on NIH ChestX-ray14; a sparse autoencoder (SAE) found concepts in its features; Claude named "
            "and labeled them; code ran statistical checks. Judge ONLY from the evidence below and the plots. Do not "
            "trust any claim that the numbers do not show. Cite numbers in every reason.\n\nRubric:\n" + items +
            "\n\nEvidence:\n" + text + "\n\nAnswer with JSON only: {\"rubric\": [{\"item\": 1, \"verdict\": \"one of: "
            + "; ".join(VERDICTS) + "\", \"reason\": \"...\"}, ...], \"red_flags\": [\"...\"], \"safe_claims\": "
            "[\"claims fine for a pitch\"], \"avoid_claims\": [\"...\"], \"next_checks\": [\"...\"], \"overall\": "
            "\"trustworthy | partly trustworthy | not trustworthy\"}")


def png_b64(path, max_side=1568):
    from PIL import Image

    img = Image.open(path).convert("RGB")
    if max(img.size) > max_side:
        s = max_side / max(img.size)
        img = img.resize((int(img.width * s), int(img.height * s)))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def review_one(client, model, text, imgs):
    from claude_vision import parse_json

    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png_b64(p)}}
               for p in imgs] + [{"type": "text", "text": prompt(text)}]
    msg = client.messages.create(model=model, max_tokens=8000, messages=[{"role": "user", "content": content}])
    return parse_json("".join(b.text for b in msg.content if getattr(b, "type", "") == "text"))


def compare(reviews):
    """Per rubric item: each model's verdict and whether they agree."""
    ok = {m: r for m, r in reviews.items() if isinstance(r, dict)}
    rows = []
    for i, q in enumerate(RUBRIC, 1):
        v = {m: next((x.get("verdict") for x in r.get("rubric", []) if x.get("item") == i), None) for m, r in ok.items()}
        rows.append({"item": i, "question": q, "verdicts": v, "agree": len(set(v.values())) <= 1})
    return rows


def to_markdown(reviews, rows):
    ok = {m: r for m, r in reviews.items() if isinstance(r, dict)}
    md = ["# HypoLoop: independent review", "", "Code computed the evidence; the models only critique it.", ""]
    md += [f"- **{m}**: {r if not isinstance(r, dict) else r.get('overall')}" for m, r in reviews.items()]
    md += ["", "| # | Question | " + " | ".join(ok) + " | Agree |", "|---|---|" + "---|" * len(ok) + "---|"]
    for r in rows:
        md.append(f"| {r['item']} | {r['question'][:70]} | " + " | ".join(str(r['verdicts'].get(m)) for m in ok)
                  + f" | {'yes' if r['agree'] else '**NO**'} |")
    for m, r in ok.items():
        md += ["", f"## {m}"]
        for key in ("red_flags", "safe_claims", "avoid_claims", "next_checks"):
            md += [f"**{key.replace('_', ' ')}**"] + [f"- {x}" for x in r.get(key, [])]
    return "\n".join(md)


def main(client=None):
    s = Summary("09_review")
    text, imgs = evidence()
    if client is None:
        from anthropic import Anthropic
        from dotenv import load_dotenv

        load_dotenv(os.path.join(ROOT, ".env"))
        client = Anthropic()
    reviews = {}
    for m in MODELS:
        try:
            reviews[m] = review_one(client, m, text, imgs)
        except Exception as e:  # noqa: BLE001  e.g. the key has no access to this model
            reviews[m] = f"skipped: {type(e).__name__}: {str(e)[:150]}"
    rows = compare(reviews)
    json.dump({"reviews": reviews, "comparison": rows}, open(os.path.join(OUT, "review.json"), "w"), indent=1)
    open(os.path.join(OUT, "review.md"), "w").write(to_markdown(reviews, rows))
    s.say(f"review by {', '.join(MODELS)}: " + "; ".join(
        f"{m}: {r.get('overall') if isinstance(r, dict) else r[:60]}" for m, r in reviews.items())
        + f"; models disagree on {sum(not r['agree'] for r in rows)} of {len(rows)} questions -> out/review.md")


if __name__ == "__main__":
    main()
