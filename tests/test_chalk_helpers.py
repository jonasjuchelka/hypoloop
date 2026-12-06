"""Tests for the Chalk job helpers with a stub chalkcompute module (no Chalk account needed)."""
import os
import sys
import types

import numpy as np


def _stub_chalkcompute():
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


_stub_chalkcompute()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "chalk"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
import gpu_jobs  # noqa: E402
import run_gpu  # noqa: E402


def test_pack_roundtrip():
    a = np.arange(12, dtype=np.float16).reshape(3, 4)
    d = gpu_jobs.unpack(gpu_jobs.pack(a=a, start=np.array([5])))
    assert (d["a"] == a).all() and int(d["start"][0]) == 5


def test_chunks_cover_everything_once():
    c = gpu_jobs.chunks(10, 4)
    assert c == [(0, 4), (4, 8), (8, 10)]


def test_dense_from_topk():
    idx = np.array([[2, 0], [1, 3]], np.int16)
    vals = np.array([[0.5, 0.25], [1.0, 2.0]], np.float16)
    out = run_gpu.dense(idx, vals, 4)
    assert out[0, 2] == 0.5 and out[0, 0] == 0.25 and out[1, 3] == 2.0 and out.sum() == 3.75


def test_topk_keeps_largest():
    acts = np.array([[0.1, 0.9, 0.0, 0.5], [0.0, 0.0, 0.3, 0.2]], np.float32)
    idx, vals = gpu_jobs._topk(acts, 2)
    back = run_gpu.dense(idx, vals, 4).astype(np.float32)
    assert np.allclose(back, [[0, 0.9, 0, 0.5], [0, 0, 0.3, 0.2]], atol=1e-3)


def test_finish_job_results_to_files(tmp_path):
    import finish_job
    import gpu_jobs
    rows = np.array([0, 2])
    idx = np.array([[1, 0], [2, 3], [0, 1]], np.int16)
    vals = np.ones((3, 2), np.float16)
    text = gpu_jobs.pack(score=np.arange(3, dtype=np.float32), probe=np.arange(3, dtype=np.float32),
                         device=np.array(["cuda"]), **{f"idx{s}": idx for s in range(3)},
                         **{f"vals{s}": vals for s in range(3)}, **{f"dead{s}": np.array([0.1]) for s in range(3)})
    dead, dev = finish_job.results_to_files(text, rows, 4, str(tmp_path))
    acts = np.load(tmp_path / "runs" / "acts_seed0.npy")
    assert dev == "cuda" and acts.shape == (2, 4) and acts[1, 0] == 1 and acts[1, 1] == 1
    assert (np.load(tmp_path / "data" / "probe.npy") == [0, 2]).all()


def test_zip_dir_has_pipeline(tmp_path):
    import zipfile, io, base64
    import finish_job
    z = zipfile.ZipFile(io.BytesIO(base64.b64decode(finish_job.zip_dir(os.path.join(os.path.dirname(__file__), "..", "pipeline")))))
    names = z.namelist()
    assert "pipeline/04_select.py" in names and "pipeline/common.py" in names
