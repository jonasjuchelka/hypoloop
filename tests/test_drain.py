"""Drain test: sampling, the with/without-drain AUC analysis, SAE link and plot (synthetic data, no API)."""
import os
import sys
import types

import numpy as np
import pandas as pd

if "chalkcompute" not in sys.modules:
    mod = types.ModuleType("chalkcompute")

    class _Img:
        @staticmethod
        def base(_):
            return _Img()

        def run_commands(self, *_):
            return self

    mod.Image, mod.function = _Img, (lambda **_: (lambda f: f))
    mod.Secret = types.SimpleNamespace(from_chalk_env=lambda name: name)
    sys.modules["chalkcompute"] = mod
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "chalk"))
import drain_job as dj  # noqa: E402


def test_sample_rows_only_test_split():
    meta = pd.DataFrame({"row": np.arange(100), "split": ["test"] * 50 + ["train"] * 50,
                         "target": [True] * 10 + [False] * 90})
    r = dj.sample_rows(meta, 5, 20)
    assert len(r) == 25 and (r < 50).all() and (r < 10).sum() == 5


def test_analyze_finds_the_shortcut(tmp_path):
    rng = np.random.default_rng(0)
    n_pos, n_neg = 200, 200
    drain = np.r_[rng.random(n_pos) < 0.6, rng.random(n_neg) < 0.05]
    target = np.r_[np.ones(n_pos, bool), np.zeros(n_neg, bool)]
    score = rng.normal(0, 1, n_pos + n_neg) + 2.0 * drain + 0.8 * target
    df = pd.DataFrame({"row": np.arange(n_pos + n_neg), "target": target,
                       "drain": np.where(drain, "yes", "no"), "score": score})
    acts = np.zeros((len(df), 6), np.float32)
    acts[:, 2] = drain * rng.random(len(df))
    acts[:, 4] = rng.random(len(df))
    res = dj.analyze(df, rng.normal(0, 1, 2000), acts)
    assert res["auc_with_drain"] > res["auc_without_drain"] and res["drain_rate_pos"] > res["drain_rate_neg"]
    assert res["fisher_p"] < 0.001 and res["drain_neurons"][0]["neuron"] == 2
    dj.plot(res, tmp_path / "d.png")
    assert (tmp_path / "d.png").stat().st_size > 1000
    assert dj.kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
