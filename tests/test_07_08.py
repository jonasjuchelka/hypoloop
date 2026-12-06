"""Checks and verdict rules on synthetic data with known answers (no API calls)."""
import importlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
c7 = importlib.import_module("07_checks")
c8 = importlib.import_module("08_verdict")


def world(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    first = rng.random(n) < 0.3
    ap = rng.random(n) < 0.4
    y = rng.random(n) < np.where(first, 0.01, 0.07)
    drain = y & ~first & (rng.random(n) < 0.8)            # planted shortcut: only on treated follow-ups
    disease = y & (rng.random(n) < 0.6) | (rng.random(n) < 0.02)  # real sign, everywhere
    groups = {"first scan": first, "follow-up": ~first, "AP": ap, "PA": ~ap}
    return y, drain, disease, groups


def test_planted_shortcut_has_large_followup_ratio():
    y, drain, disease, groups = world()
    eff_drain = c7.context_effects(drain, y, groups)
    eff_dis = c7.context_effects(disease, y, groups)
    assert c7.shortcut_ratio(eff_drain) > 3                # drain never on first scans -> inf
    assert c7.shortcut_ratio(eff_dis) < 3


def test_fisher_and_matters():
    y, drain, disease, _ = world()
    odds, p = c7.fisher(disease, y)
    assert odds > 5 and p < 1e-6
    score = y * 0.5 + drain * 1.0 + np.random.default_rng(1).random(len(y))
    a_with, a_without = c7.matters(score, drain, y)
    assert a_with > a_without            # model looks better on positives that have the shortcut


def test_best_match_finds_copy():
    rng = np.random.default_rng(0)
    a = rng.random(500)
    others = [np.c_[rng.random((500, 3)), a + 0.01 * rng.random(500)], rng.random((500, 4))]
    m = c7.best_match(a, others)
    assert m[0] > 0.9 and m[1] < 0.5


def base(**kw):
    r = dict(name="x", type="disease or anatomy", auc_test=0.7, p_bonferroni=0.001, seeds_matched=2,
             shortcut_ratio=1.2, sign_consistent=True)
    r.update(kw)
    return r


def test_verdict_rules_in_order():
    assert c8.verdict(base())[0] == "confirmed"
    assert c8.verdict(base(auc_test=0.55))[0] == "rejected"
    assert c8.verdict(base(p_bonferroni=0.2))[0] == "rejected"
    assert c8.verdict(base(seeds_matched=1))[0] == "unstable"
    assert c8.verdict(base(type="device or treatment"))[0] == "shortcut"
    assert c8.verdict(base(shortcut_ratio=5.0))[0] == "shortcut"
    assert c8.verdict(base(sign_consistent=False))[0] == "context-dependent"
    assert c8.verdict(base(shortcut_ratio=float("nan")))[0] == "confirmed"
