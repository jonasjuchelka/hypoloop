"""Cross-validation job: patient-grouped folds, probe and neuron-selection CV, summary and plot (synthetic)."""
import os
import sys
import types

import numpy as np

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
import cv_job as cj  # noqa: E402


def test_folds_never_split_a_patient_and_cv_separates_real_from_noise(tmp_path):
    rng = np.random.default_rng(0)
    n = 3000
    groups = rng.integers(0, 600, n)
    y = rng.random(n) < 0.2
    x = rng.normal(size=(n, 12)).astype(np.float32)
    x[:, 0] += 1.2 * y
    folds = cj.make_folds(y, groups, 5)
    assert len(folds) == 5 and all(not set(groups[tr]) & set(groups[te]) for tr, te in folds)
    assert sorted(np.concatenate([te for _, te in folds]).tolist()) == list(range(n))
    acts = np.zeros((n, 40), np.float32)
    acts[:, 3] = np.maximum(x[:, 0], 0)                       # one real concept
    acts[:, 4:] = (rng.random((n, 36)) < 0.02) * rng.random((n, 36))  # sparse noise neurons
    probe = [cj.probe_fold(x, y, tr, te) for tr, te in folds]
    neuron = [cj.neuron_fold(acts, y, tr, te, top=5) for tr, te in folds]
    s = cj.summarize(probe, neuron)
    assert s["probe_mean"] > 0.7 and s["probe_std"] < 0.05
    assert [r["neuron"] for r in s["robust_neurons"]] == [3]
    assert s["selected_heldout_auc"] < s["selected_train_auc"]
    cj.plot({"probe": probe, "neuron": neuron}, tmp_path / "cv.png")
    assert (tmp_path / "cv.png").stat().st_size > 1000


def test_enrichment_finds_sparse_real_neuron_and_ignores_noise():
    rng = np.random.default_rng(1)
    n = 6000
    groups = rng.integers(0, 1500, n)
    y = rng.random(n) < 0.1
    acts = ((rng.random((n, 30)) < 0.03) * 1.0).astype(np.float32)          # sparse noise
    acts[:, 7] = ((rng.random(n) < np.where(y, 0.25, 0.02)) * 1.0)           # sparse but real
    folds = cj.make_folds(y, groups, 5)
    en = [cj.enrich_fold(acts, y, te, min_fire=10) for _, te in folds]
    out = cj.summarize_enrich(en, 30)
    assert [r["neuron"] for r in out] == [7] and out[0]["odds_ratio"] > 5
    assert cj.auc(acts[:, 7], y) < 0.65   # the same neuron looks weak by AUC
