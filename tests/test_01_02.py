"""Tests for stages 1 and 2 on synthetic data (no downloads, no GPU)."""
import importlib
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
d1 = importlib.import_module("01_data")
d2 = importlib.import_module("02_embed")


def fake_hf(n_pat=300, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(1, n_pat + 1):
        for sc in range(rng.integers(1, 5)):
            rows.append(dict(patient_id=str(p), scan_id=sc, age=int(rng.integers(20, 90)),
                             sex=rng.choice(["M", "F"]), labels=[8] if rng.random() < 0.1 else [0]))
    return pd.DataFrame(rows)


def build():
    hf = fake_hf()
    names = [f"{int(p):08d}_{s:03d}.png" for p, s in zip(hf.patient_id, hf.scan_id)]
    nih = pd.DataFrame({"Image Index": names, "View Position": np.where(np.arange(len(names)) % 3, "PA", "AP")})
    test = {n for n in names if int(n[:8]) > 240}
    return d1.build_meta(hf, nih, test)


def test_labels_and_names():
    m = build()
    assert m.loc[0, "image_index"] == "00000001_000.png"
    assert set(m.loc[m.target, "labels"]) == {"Pneumothorax"}
    assert m.view.notna().all()


def test_no_patient_in_two_splits():
    m = build()
    assert d1.leaks(m) == 0
    assert set(m.split) == {"train", "val", "test"}
    assert (m.loc[m.patient_id > 240, "split"] == "test").all()


def test_subset_keeps_every_positive():
    m = build()
    keep = d1.choose_subset(m, 400)
    assert keep[m.target.to_numpy()].all()
    assert abs(keep.sum() - 400) <= 3


def test_embedding_is_resumable(tmp_path):
    calls = []

    def fake_embed(rows):
        calls.append(len(rows))
        return np.tile(rows[:, None].astype(float), (1, 4)), rows.astype(float)

    rows = np.arange(10)
    f1, s1 = d2.embed_rows(rows, fake_embed, parts_dir=str(tmp_path), chunk=4, log=lambda *_: None)
    f2, s2 = d2.embed_rows(rows, fake_embed, parts_dir=str(tmp_path), chunk=4, log=lambda *_: None)
    assert calls == [4, 4, 2]              # second run used the saved chunks
    assert f1.shape == (10, 4) and (f1 == f2).all() and (s1 == s2).all()
