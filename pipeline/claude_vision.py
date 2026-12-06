"""Claude vision helpers: image encoding, JSON answers, prompts and a disk cache.

Used locally (stage 5, verdict text) and inside the Chalk annotation function (stage 6).
"""
import base64
import hashlib
import io
import json
import os
import re

NAME_MODEL = os.environ.get("HYPO_NAME_MODEL", "claude-sonnet-5-5")
ANNOTATE_MODEL = os.environ.get("HYPO_ANNOTATE_MODEL", "claude-haiku-5-5")
TYPES = ["disease or anatomy", "device or treatment", "image artifact or positioning", "demographic", "unclear"]

NAME_PROMPT = (
    "You are helping audit a chest X-ray model. Left panel A: 16 chest X-rays that strongly activate one "
    "internal feature of the model. Right panel B: 16 X-rays where it is off. Describe the single visual "
    "property that is present in A but not in B. Be concrete (e.g. a tube, a wire, a body position, a "
    "lung finding, text markers, image exposure). Answer with JSON only: "
    '{"name": "<at most 6 words>", "question": "<a yes/no question answerable from ONE X-ray>", '
    '"type": "<one of: ' + "; ".join(TYPES) + '>", "confidence": <0 to 1>}'
)


def annotate_prompt(questions):
    lines = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
    return ("Look at this chest X-ray and answer each question with yes or no. If you cannot tell, answer no.\n"
            f"{lines}\nAnswer with JSON only, mapping each number to \"yes\" or \"no\", e.g. "
            '{"1": "no", "2": "yes"}')


def png_b64(img, max_side=None):
    img = img.convert("L")
    if max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((int(img.width * scale), int(img.height * scale)))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def parse_json(text):
    """First JSON object in the model's reply (tolerates code fences or extra words)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"no JSON in reply: {text[:120]!r}")
    return json.loads(m.group(0))


def _call(client, model, image_b64, prompt, max_tokens):
    msg = client.messages.create(model=model, max_tokens=max_tokens, messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image_b64}},
        {"type": "text", "text": prompt}]}])
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def ask(client, model, image_b64, prompt, max_tokens=2048, cache_dir=None, key=None):
    """One image + one prompt -> parsed JSON; cached on disk under a hash of model, prompt and key.

    Large max_tokens because newer models may spend tokens before the answer (a 300-token cap cut a reply
    mid-JSON on 2026-12-05). If the reply still has no complete JSON, ask once more, stricter and longer.
    """
    path = None
    if cache_dir:
        h = hashlib.sha256(f"{model}|{prompt}|{key}".encode()).hexdigest()[:24]
        path = os.path.join(cache_dir, f"{h}.json")
        if os.path.exists(path):
            return json.load(open(path))
    try:
        out = parse_json(_call(client, model, image_b64, prompt, max_tokens))
    except ValueError:
        out = parse_json(_call(client, model, image_b64, prompt + "\nReply with the JSON object only, nothing else.",
                               max_tokens * 4))
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        json.dump(out, open(path, "w"))
    return out


def yes(answer):
    return str(answer).strip().lower().startswith("y")
