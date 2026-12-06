"""Tests for the night experiments (stub chalkcompute, no network). The PyTorch test runs where torch exists."""
import os
import sys
import types

import numpy as np
import pytest

if "chalkcompute" not in sys.modules:
    mod = types.ModuleType("chalkcompute")

    class _Img:
        @staticmethod
        def base(_):
            return _Img()

        def run_commands(self, *_):
            return self

    mod.Image = _Img
    mod.function = lambda **_: (lambda f: f)
    mod.Secret = types.SimpleNamespace(from_chalk_env=lambda name: name)
    sys.modules["chalkcompute"] = mod
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "chalk"))
import night_job as nj  # noqa: E402


def _data(n=600, d=16, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.3
    x = rng.normal(size=(n, d)).astype(np.float32)
    x[:, 0] += 1.5 * y
    split = rng.choice(["train", "val", "test"], n, p=[0.6, 0.2, 0.2])
    return x, y, split


def test_notify_and_email_are_silent_without_config():
    assert nj.notify("", "t", "x") is False and nj.send_email("s", "t", [], None) is False


def test_boot_ci_brackets_auc():
    x, y, _ = _data()
    lo, hi = nj.boot_ci(x[:, 0], y, n=100)
    assert lo < nj.auc(x[:, 0], y) < hi


def test_neuron_aucs_and_match_rate():
    x, y, _ = _data()
    acts = np.maximum(x, 0)
    a = nj.neuron_aucs(acts, y)
    assert a.argmax() == 0 and a[0] > 0.7
    matched, corr = nj.match_rate(acts[:, :3], acts)
    assert matched == [True, True, True] and min(corr) > 0.99


def test_learning_curve_improves_and_plots(tmp_path):
    x, y, split = _data(2000)
    lc = nj.learning_curve(x, y, split, [50, 200])
    assert [r["n"] for r in lc][-1] == int((split == "train").sum()) and lc[-1]["val"] > 0.7
    nj.plot_learning(lc, tmp_path / "lc.png")
    curves = {"all": {"fpr": [0, 1], "tpr": [0, 1], "auc": 0.5, "ci": (0.4, 0.6)}}
    nj.plot_roc(curves, tmp_path / "roc.png")
    h = [{"epoch": 1, "val_loss": 0.5, "dead": 0.1, "best_auc": 0.6}]
    nj.plot_sweep({"M8 K2": h}, tmp_path / "sweep.png")
    nj.plot_seeds([{"seed": 0, "best_auc": 0.7, "matched": [True, False]},
                   {"seed": 1, "best_auc": 0.68, "matched": [True, True]}], tmp_path / "seeds.png")
    assert all((tmp_path / f).stat().st_size > 1000 for f in ("lc.png", "roc.png", "sweep.png", "seeds.png"))


def test_train_sae_runs_in_pytorch():
    pytest.importorskip("torch")
    x, y, split = _data(400)
    hist, acts = nj.train_sae(x[split == "train"], x[split == "val"], y[split == "val"], m=8, k=2, epochs=2, batch=64)
    assert len(hist) == 2 and acts.shape == ((split == "val").sum(), 8)
    assert ((acts > 0).sum(1) <= 2).all() and hist[-1]["val_loss"] < 2


def test_random_baseline_and_permutation_null(tmp_path):
    x, y, _ = _data(1500)
    acts = nj.random_sae_acts(x, m=12, k=3)
    assert acts.shape == (1500, 12) and ((acts > 0).sum(1) <= 3).all()
    real = np.maximum(x, 0)
    null = nj.permutation_null(real, y, n=50)
    best = nj.neuron_aucs(real, y).max()
    assert len(null) == 50 and best > np.percentile(null, 99)
    b = {"trained_top": [0.8, 0.7], "random_top": [0.6, 0.55], "null_best": list(null), "trained_best": float(best),
         "random_best": 0.6, "p_best": 0.0}
    nj.plot_baselines(b, tmp_path / "b.png")
    assert (tmp_path / "b.png").stat().st_size > 1000
