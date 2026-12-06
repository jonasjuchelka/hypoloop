"""Claude labeling as Chalk functions (Chalk's 'Function' job + the task for the Chalk evaluation).

Self-contained bodies (no imports from this repo) so they run inside Chalk's container.
Needs the Chalk secret ANTHROPIC_API_KEY (set it yourself in the dev environment).
The X-rays are read from the same Chalk volume the GPU job filled.
"""
import chalkcompute

VOLUME = ("hypoloop-cache", "/cache")
IMAGE = chalkcompute.Image.base("python:3.12-slim").run_commands("pip install anthropic datasets pillow")
SECRETS = [chalkcompute.Secret.from_chalk_env("ANTHROPIC_API_KEY")]


def _setup():
    import os

    os.environ["HF_HOME"] = "/cache/hf"
    from anthropic import Anthropic
    from datasets import load_dataset

    return Anthropic(), load_dataset("chehablab/NIHChestXR", split="train")


def _ask(client, model, img, questions):
    import base64
    import io
    import json
    import re

    buf = io.BytesIO()
    img.convert("L").save(buf, format="PNG")
    lines = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions))
    prompt = ("Look at this chest X-ray and answer each question with yes or no. If you cannot tell, answer no.\n"
              f"{lines}\nAnswer with JSON only, mapping each number to \"yes\" or \"no\".")
    msg = client.messages.create(model=model, max_tokens=2048, messages=[{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                     "data": base64.b64encode(buf.getvalue()).decode()}},
        {"type": "text", "text": prompt}]}])
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    ans = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    return ["yes" if str(ans.get(str(i + 1), "no")).lower().startswith("y") else "no" for i in range(len(questions))]


@chalkcompute.function(image=IMAGE, cpu="2", memory="8Gi", volumes=[VOLUME], secrets=SECRETS, retries=1)
def annotate_rows(rows_json: str, questions_json: str, model: str) -> str:
    """Labels many X-rays (dataset row ids) for every concept question; returns JSON {row: [yes/no...]}."""
    import json
    from concurrent.futures import ThreadPoolExecutor

    client, ds = _setup()
    rows, questions = json.loads(rows_json), json.loads(questions_json)

    def one(r):
        try:
            return str(r), _ask(client, model, ds[int(r)]["image"], questions)
        except Exception as e:  # noqa: BLE001 - one bad reply must not kill the batch
            return str(r), f"error: {type(e).__name__}"

    with ThreadPoolExecutor(8) as pool:
        return json.dumps(dict(pool.map(one, rows)))


@chalkcompute.function(image=IMAGE, cpu="1", memory="4Gi", volumes=[VOLUME], secrets=SECRETS, retries=1)
def annotate_one(row: int, question: str) -> str:
    """Evaluation task: one X-ray, one question -> 'yes' or 'no' (scored against hand labels)."""
    import os

    client, ds = _setup()
    model = os.environ.get("HYPO_ANNOTATE_MODEL", "claude-haiku-5-5")
    return _ask(client, model, ds[int(row)]["image"], [question])[0]
