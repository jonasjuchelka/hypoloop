"""Tests for the overnight watchdog's checks (stub chalkcompute, no network, no API)."""
import base64
import io
import json
import os
import sys
import types

import numpy as np
import pandas as pd

if "chalkcompute" not in sys.modules or not hasattr(sys.modules["chalkcompute"], "_stub"):
    mod = types.ModuleType("chalkcompute")

    class _Img:
        @staticmethod
        def base(_):
            return _Img()

        def run_commands(self, *_):
            return self

    mod.Image, mod._stub = _Img, True
    mod.function = lambda **_: (lambda f: f)
    mod.Secret = types.SimpleNamespace(from_chalk_env=lambda name: name)
    sys.modules["chalkcompute"] = mod
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "chalk"))
import monitor_job as mj  # noqa: E402


def _meta(n=400):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"row": np.arange(n), "split": rng.choice(["train", "val", "test"], n),
                         "target": rng.random(n) < 0.2})


def _results(meta, m=16, k=4, good=True):
    n = len(meta)
    y = meta.target.to_numpy()
    probe = (y * 1.0 + np.random.default_rng(1).normal(0, 0.6, n)).astype(np.float32) if good else np.zeros(n, np.float32)
    idx = np.tile(np.arange(k, dtype=np.int16), (n, 1))
    vals = np.ones((n, k), np.float16)
    d = dict(score=probe.copy(), probe=probe, device=np.array(["cuda"]))
    for s in range(3):
        d[f"idx{s}"], d[f"vals{s}"], d[f"dead{s}"] = idx, vals, np.array([0.2 if good else 0.9])
    return d


def test_notify_without_topic_is_silent():
    assert mj.notify("", "t", "x") is False


def test_chunk_files_parses_and_sorts():
    names = [f"{mj.WEIGHTS}_008192_016384.npz", "junk.txt", f"{mj.WEIGHTS}_000000_008192.npz"]
    assert [c[:2] for c in mj.chunk_files(names)] == [(0, 8192), (8192, 16384)]


def test_check_chunk_flags_nan_and_shape():
    good = np.random.default_rng(0).random((10, 1024)).astype(np.float16)
    assert mj.check_chunk(good, np.zeros(10), 10) == []
    bad = good.copy()
    bad[0, 0] = np.nan
    assert any("NaN" in p for p in mj.check_chunk(bad, np.zeros(10), 10))
    assert any("rows" in p for p in mj.check_chunk(good, np.zeros(10), 12))


def test_results_good_and_bad():
    meta = _meta()
    num, probs = mj.test_results(_results(meta), meta, 16, 4)
    assert probs == [] and num["probe_auc_val"] > 0.65 and num["used_neurons_seed0"] == 4
    num, probs = mj.test_results(_results(meta, good=False), meta, 16, 4)
    assert any("probe val AUC" in p for p in probs) and any("dead" in p for p in probs)


def test_outputs_flags_missing_shortcut(tmp_path):
    os.makedirs(tmp_path / "out")
    v = [{"name": "chest drain", "verdict": "confirmed", "auc_test": 0.7, "p_bonferroni": 0.01, "type": "device or treatment"},
         {"name": "effusion", "verdict": "confirmed", "auc_test": 0.65, "p_bonferroni": 0.02, "type": "disease or anatomy"}]
    json.dump(v, open(tmp_path / "out" / "verdicts.json", "w"))
    num, probs = mj.test_outputs(str(tmp_path))
    assert num["n_confirmed"] == 2 and num["drain_like"] == ["chest drain"]
    assert any("same verdict" in p for p in probs) and any("no shortcut" in p for p in probs)


def test_stage_exits_and_kappa():
    log = "--- 04_select.py (exit 0)\nok\n--- 05_name.py (exit 1)\nboom"
    assert mj.stage_exits(log) == {"04_select.py": 0, "05_name.py": 1}
    assert mj.kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert abs(mj.kappa([1, 1, 0, 0], [1, 0, 1, 0])) < 1e-9


def test_zip_dirs_contains_code():
    import zipfile

    root = os.path.join(os.path.dirname(__file__), "..")
    z = zipfile.ZipFile(io.BytesIO(base64.b64decode(mj.zip_dirs(root, ["pipeline", "chalk"]))))
    assert "pipeline/claude_vision.py" in z.namelist() and "chalk/monitor_job.py" in z.namelist()


def test_ask_retries_when_reply_is_cut_off():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
    import claude_vision as cv

    replies = iter(['{"name": "Asymmetric lung/pleural abnormality with volume loss', '{"name": "drain", "question": "Tube?"}'])
    calls = []

    class Msgs:
        def create(self, **kw):
            calls.append(kw["max_tokens"])
            return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=next(replies))])

    out = cv.ask(types.SimpleNamespace(messages=Msgs()), "m", "img", "p")
    assert out["name"] == "drain" and calls == [2048, 8192]
