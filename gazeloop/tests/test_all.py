import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gaze import core, pipeline  # noqa: E402


def test_times_and_codes():
    assert core.parse_times("At around 2.7 seconds, who is Person 0 looking at?") == [2.7]
    assert core.parse_times("Which pair makes eye contact between 2.5 and 4.5 seconds?") == [2.5, 4.5]
    assert core.parse_times("In the gaze following event between 1.0s and 3.0s, who looks first?") == [1.0, 3.0]
    assert core.parse_times("Who is looking at whom?") == []
    assert core.gaze_code("T3") == "T3" and core.gaze_code("mutual_gaze_recognition") == "T3"
    assert core.gaze_code("Group Attention Dynamics") == "T6" and core.gaze_code("G2 pointing") is None


def test_frames():
    ts = core.pick_frame_times(10.0, [2.7])
    assert ts[0] >= 1.1 and ts[-1] <= 4.3 and len(ts) <= 10
    assert len(core.pick_frame_times(60.0, [])) == 10
    assert core.pick_frame_times(0, []) == [0.0]
    assert max(core.pick_frame_times(3.0, [9.0])) < 3.0  # time beyond clip -> whole clip


def test_options_and_answers():
    items = core.normalize_options(["Person 0", "Person 2", "Person 12"])
    assert items[1] == ("B", "Person 2")
    assert core.gold_letter("Person 2", items) == "B"
    assert core.gold_letter("B", items) == "B" and core.gold_letter("(B)", items) == "B"
    assert core.gold_letter("B. Person 2", items) == "B"
    items2 = core.normalize_options({"A": "Looking at the same thing", "B": "Eye contact"})
    assert core.gold_letter("Eye contact", items2) == "B"
    assert core.gold_letter("A person", core.normalize_options(["x", "A person"])) == "B"
    assert core.normalize_options(["(A) yes", "(B) no"])[1] == ("B", "no")
    assert core.parse_reply('{"answer": "C", "reason": "x"}') == "C"
    assert core.parse_reply('Sure: {"answer":"b"}') == "B"
    assert core.parse_reply('"answer": "D"') == "D"


def test_heads_targets():
    kps = np.zeros((17, 3))
    kps[0] = [100, 50, .9]; kps[1] = [95, 45, .9]; kps[2] = [105, 45, .9]; kps[3] = [90, 50, .8]; kps[4] = [110, 50, .8]
    hb = core.head_box(kps, [70, 30, 130, 200], 640, 480)
    assert hb[0] < 90 and hb[2] > 110 and hb[1] < 45 and hb[3] > 50
    hb2 = core.head_box(None, [70, 30, 130, 200], 640, 480)
    assert 29.9 <= hb2[1] < hb2[3] <= 200
    heads = [(80, 30, 120, 70), (380, 30, 420, 70)]
    persons = [(60, 20, 140, 300), (360, 20, 440, 300)]
    tg = core.assign_targets([(400, 50), (100, 200), (10, 10)], [0.9, 0.9, 0.1], heads + [(0, 0, 5, 5)],
                             persons + [(0, 0, 5, 5)])
    assert tg == [("person", 1), ("person", 0), ("out", None)]
    s = core.summarize([{"t": 1.0, "dets": [{"label": "H1", "target_label": "H2"}]},
                        {"t": 1.5, "dets": [{"label": "H1", "target_label": "H2"}]}])
    assert "H1 → H2 in 2/2" in s


def test_bootstrap_and_content():
    d, lo, hi = core.paired_bootstrap([0, 0, 1, 0], [1, 1, 1, 0])
    assert d == 0.5 and lo <= d <= hi
    c = core.build_content("b", [1.0], ["xx"], "Q?", [("A", "a"), ("B", "b")], summary="H1 → H2")
    assert c[1]["text"].startswith("Frame 1") and "H1 → H2" in c[-1]["text"] and '"answer"' in c[-1]["text"]
    assert "arrow" in core.build_content("c", [1.0], ["xx"], "Q?", [("A", "a")])[0]["text"]
    d4 = core.build_content("d", [1.0], ["xx"], "Q?", [("A", "a")], summary="H1 → H2")
    assert "arrow" in d4[0]["text"] and "H1 → H2" in d4[-1]["text"]


class FakeDet:
    def run(self, frames):
        H, W = frames[0].shape[:2]
        return [[{"tid": 7, "pbox": [20, 20, 120, 230], "hbox": [50, 25, 90, 65]},
                 {"tid": 9, "pbox": [200, 20, 300, 230], "hbox": [230, 25, 270, 65]}] for _ in frames]


class FakeGaze:
    def predict(self, fr, heads):
        return [(250, 45), (70, 45)][: len(heads)], [0.9, 0.9][: len(heads)]


class FakeClaude:
    def ask(self, content):
        tail = content[-1]["text"]
        return ('{"answer": "B", "reason": "H1 looks at H2"}' if "H1 →" in tail else '{"answer": "A"}'), \
            {"input_tokens": 100, "output_tokens": 10}


def _bench(tmp):
    b = os.path.join(tmp, "bench")
    os.makedirs(b)
    for i, (cat, q, opts, ans) in enumerate([
        ("gaze_target_identification", "At around 1.0 seconds, who is Person 0 looking at?", ["Person 0", "Person 1"], "Person 1"),
        ("T3", "How long do Person 0 and Person 1 keep eye contact starting at 0.5 seconds?", ["1.0 seconds", "2.0 seconds"], "B"),
        ("pointing_gesture", "Who points?", ["Person 0", "Person 1"], "A"),
        ("gaze_target_identification", "Who is Person 1 looking at between 0.5 and 2.0 seconds?", ["Person 0", "Person 1"], "Person 0"),
    ]):
        vp = os.path.join(b, f"clip{i}.mp4")
        w = cv2.VideoWriter(vp, cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
        for k in range(30):
            w.write(np.full((240, 320, 3), k * 5 % 255, np.uint8))
        w.release()
        json.dump({"clip_file": f"clip{i}.mp4", "qa": {"category": cat, "question": q, "options": opts, "answer": ans}},
                  open(os.path.join(b, f"item{i}.json"), "w"))
    return b


def test_pipeline_end_to_end(tmp_path):
    bench = _bench(str(tmp_path))
    cfg = {"root": str(tmp_path / "gaze"), "mount": str(tmp_path), "local_bench": bench, "no_ping": True,
           "n_per_cat": 5, "smoke": 2, "model": "fake"}
    out = json.loads(pipeline.main(cfg, backends=(FakeDet(), FakeGaze(), FakeClaude())))
    res = json.load(open(tmp_path / "gaze" / "out" / "results.json"))
    assert res["n_items"] == 3 and set(res["per_cat"]) == {"T1", "T3"}
    assert out["a"] < out["b"] and out["d"] == out["b"] and set(out) == {"a", "b", "c", "d"}
    assert os.path.exists(tmp_path / "gaze" / "results.tar.gz")
    assert os.path.exists(tmp_path / "gaze" / "out" / "accuracy.png")
    g = json.load(open(tmp_path / "gaze" / "items" / "item0" / "gaze.json"))
    assert g["frames"][0]["dets"][0]["target_label"] == "H2"
    # resumable: a second run reuses everything
    pipeline.main(cfg, backends=(FakeDet(), FakeGaze(), FakeClaude()))
