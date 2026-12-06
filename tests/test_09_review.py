"""Stage 9 review: evidence pack, model fallback and disagreement table (fake client, no API)."""
import importlib.util
import json
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
spec = importlib.util.spec_from_file_location("review", os.path.join(os.path.dirname(__file__), "..", "pipeline", "09_review.py"))
rv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rv)


def _client(answers):
    class Msgs:
        def create(self, model, **kw):
            if model not in answers:
                raise RuntimeError("not_found_error: model not available")
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=json.dumps(answers[model]))])
    return types.SimpleNamespace(messages=Msgs())


def test_review_compares_models_and_skips_missing(tmp_path, monkeypatch):
    os.makedirs(tmp_path / "out"), os.makedirs(tmp_path / "night"), os.makedirs(tmp_path / "logs")
    json.dump([{"name": "chest tube", "verdict": "shortcut"}], open(tmp_path / "out" / "verdicts.json", "w"))
    json.dump({"roc": {"all": {"fpr": [0, 1], "tpr": [0, 1], "auc": 0.75}}, "baselines": {"null_best": [0.5] * 9, "p_best": 0.0}},
              open(tmp_path / "night" / "results.json", "w"))
    text, imgs = rv.evidence(str(tmp_path))
    assert "chest tube" in text and "fpr" not in text and "null_best" not in text and imgs == []
    a = {"rubric": [{"item": 1, "verdict": "supported"}, {"item": 2, "verdict": "weak"}], "overall": "partly trustworthy",
         "red_flags": ["x"], "safe_claims": [], "avoid_claims": [], "next_checks": []}
    b = {"rubric": [{"item": 1, "verdict": "supported"}, {"item": 2, "verdict": "not supported"}], "overall": "partly trustworthy"}
    monkeypatch.setattr(rv, "MODELS", ["A", "B", "fable"])
    monkeypatch.setattr(rv, "OUT", str(tmp_path / "out"))
    monkeypatch.setattr(rv, "ROOT", str(tmp_path))
    rv.main(client=_client({"A": a, "B": b}))
    out = json.load(open(tmp_path / "out" / "review.json"))
    assert out["reviews"]["fable"].startswith("skipped") and out["comparison"][0]["agree"] and not out["comparison"][1]["agree"]
    assert "**NO**" in open(tmp_path / "out" / "review.md").read()
