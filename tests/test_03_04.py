"""Tests for stages 3 and 4 that need no torch: sparsity stats and neuron selection."""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
d3 = importlib.import_module("03_sae")
d4 = importlib.import_module("04_select")


def test_sparsity_stats():
    acts = np.zeros((4, 5))
    acts[:, 0] = 1
    acts[0, 1] = 2
    st = d3.sparsity_stats(acts, k=1)
    assert st["dead_share"] == 0.6 and st["rows_over_k"] == 1


def test_selection_finds_planted_neuron():
    """Neuron 7 fires on positives only on follow-ups (a planted shortcut); it must rank first,
    and its context columns must show the follow-up skew."""
    rng = np.random.default_rng(0)
    n, m = 3000, 40
    y = rng.random(n) < 0.3
    first = rng.random(n) < 0.4
    ap = rng.random(n) < 0.4
    split = rng.choice(["train", "val", "test"], n, p=[0.7, 0.15, 0.15])
    acts = np.where(rng.random((n, m)) < 0.2, rng.random((n, m)), 0.0)
    acts[:, 7] = np.where(y & ~first, 1 + rng.random(n), 0.0)
    tab = d4.neuron_table(acts, y, split, first, ap, n_select=5)
    assert tab.iloc[0].neuron == 7
    assert tab.iloc[0].auc_test > 0.7
    assert tab.iloc[0].top100_followup == 1.0
