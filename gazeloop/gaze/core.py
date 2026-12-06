"""Pure helpers (no torch): question parsing, frame picking, head boxes, gaze targets, prompts, scoring, drawing."""
import json
import re

import numpy as np

LETTERS = "ABCDEFGHIJ"
GAZE_NAMES = ["gaze target", "gaze event", "mutual gaze", "gaze following", "temporal gaze", "group attention"]
PAPER_CLAUDE_46 = {"T1": 17.1, "T2": 56.1, "T3": 18.2, "T4": 11.9, "T5": 30.7, "T6": 35.7}  # GRASP Table 1

_NUM = r"(\d+(?:\.\d+)?)"
TIME_RE = re.compile(_NUM + r"\s*(?:s\b|sec\b|secs\b|seconds?\b)")
BETWEEN_RE = re.compile(r"between\s+" + _NUM + r"\s*(?:s|sec|seconds?)?\s+and\s+" + _NUM)


def gaze_code(category):
    """'T3 Mutual Gaze Recognition' / 'mutual_gaze' / 'T3' -> 'T3'; non-gaze -> None."""
    c = str(category).lower().replace("_", " ").strip()
    m = re.search(r"\bt([1-6])\b", c)
    if m:
        return "T" + m.group(1)
    for i, n in enumerate(GAZE_NAMES):
        if n in c:
            return f"T{i + 1}"
    return None


def parse_times(question):
    q = str(question)
    ts = [float(x) for x in TIME_RE.findall(q)]
    for a, b in BETWEEN_RE.findall(q):
        ts += [float(a), float(b)]
    return sorted(set(ts))


def pick_frame_times(duration, times, fps=2.0, pad=1.5, cap=10):
    if not duration or duration <= 0:
        return [0.0]
    lo, hi = 0.0, duration
    if times:
        lo, hi = max(0.0, min(times) - pad), min(duration, max(times) + pad)
        if hi - lo < 0.5:
            lo, hi = 0.0, duration
    ts = list(np.arange(lo, hi + 1e-6, 1.0 / fps))
    if len(ts) > cap:
        ts = [ts[i] for i in np.linspace(0, len(ts) - 1, cap).round().astype(int)]
    last = max(duration - 0.05, 0.0)
    return sorted({round(float(min(t, last)), 2) for t in ts}) or [0.0]


def _clamp_box(b, W, H):
    x1, y1, x2, y2 = b
    x1, x2 = max(0.0, min(x1, W - 1)), max(0.0, min(x2, W))
    y1, y2 = max(0.0, min(y1, H - 1)), max(0.0, min(y2, H))
    return (float(x1), float(y1), float(max(x2, x1 + 1)), float(max(y2, y1 + 1)))


def head_box(kps, pbox, W, H, conf=0.3):
    """Head box from COCO keypoints (0 nose, 1-2 eyes, 3-4 ears, 5-6 shoulders); falls back to top of person box."""
    x1, y1, x2, y2 = pbox
    pw, ph = x2 - x1, y2 - y1
    kps = np.asarray(kps, float) if kps is not None else np.zeros((0, 3))
    pts = np.array([kps[i, :2] for i in range(min(5, len(kps))) if kps[i, 2] >= conf])
    if len(pts) >= 2:
        cx, cy = pts.mean(0)
        span = max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]))
        sh = [kps[i, :2] for i in (5, 6) if len(kps) > 6 and kps[i, 2] >= conf]
        shw = abs(sh[0][0] - sh[1][0]) if len(sh) == 2 else 0.0
        w = max(span * 1.8, shw * 0.55, pw * 0.18, 12.0)
        h = w * 1.15
        cy -= 0.1 * h
    else:
        w = max(pw * 0.45, 12.0)
        h = max(min(ph * 0.22, w * 1.3), 12.0)
        cx, cy = (x1 + x2) / 2, y1 + h / 2
    return _clamp_box((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), W, H)


def _inside(p, b, scale=1.0):
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    hw, hh = (b[2] - b[0]) * scale / 2, (b[3] - b[1]) * scale / 2
    return cx - hw <= p[0] <= cx + hw and cy - hh <= p[1] <= cy + hh


def assign_targets(peaks, inouts, heads, persons, thr=0.5):
    """For each head i: ('out', None) | ('person', j) | ('object', None). Heads first, then bodies."""
    out = []
    for i, p in enumerate(peaks):
        io = inouts[i] if inouts else None
        if io is not None and io < thr:
            out.append(("out", None))
            continue
        cands = []
        for j in range(len(heads)):
            if j == i:
                continue
            hc = ((heads[j][0] + heads[j][2]) / 2, (heads[j][1] + heads[j][3]) / 2)
            d = float(np.hypot(p[0] - hc[0], p[1] - hc[1]))
            if _inside(p, heads[j], 1.6):
                cands.append((0, d, j))
            elif _inside(p, persons[j]):
                cands.append((1, d, j))
        out.append(("person", min(cands)[2]) if cands else ("object", None))
    return out


def target_text(target, labels):
    kind, j = target
    if kind == "person":
        return labels[j]
    return "outside the frame" if kind == "out" else "something that is not a person"


def summarize(frames):
    """frames: [{'t', 'dets': [{'label', 'target_label'}]}] -> text for condition b."""
    lines, counts, seen = [], {}, {}
    for f in frames:
        parts = []
        for d in f["dets"]:
            parts.append(f"{d['label']} → {d['target_label']}")
            seen[d["label"]] = seen.get(d["label"], 0) + 1
            counts[(d["label"], d["target_label"])] = counts.get((d["label"], d["target_label"]), 0) + 1
        lines.append(f"t={f['t']:.1f}s: " + ("; ".join(parts) if parts else "no heads detected"))
    overall = []
    for src in sorted(seen, key=lambda s: int(s[1:]) if s[1:].isdigit() else 0):
        best = max(((c, tgt) for (s, tgt), c in counts.items() if s == src), default=None)
        if best:
            overall.append(f"{src} → {best[1]} in {best[0]}/{seen[src]} frames where {src} is visible")
    return "Per frame:\n" + "\n".join(lines) + "\nMost frequent:\n" + ("\n".join(overall) or "none")


def normalize_options(opts):
    if isinstance(opts, str):
        try:
            opts = json.loads(opts)
        except Exception:  # noqa: BLE001
            opts = [o for o in opts.splitlines() if o.strip()]
    if isinstance(opts, dict):
        return [(str(k).strip().strip("().").upper()[:1], str(v).strip()) for k, v in opts.items()]
    items = []
    for i, o in enumerate(opts or []):
        s = str(o).strip()
        m = re.match(r"^\(?([A-J])[\).:]\s*(.*)$", s)
        items.append((m.group(1), m.group(2).strip()) if m else (LETTERS[i], s))
    return items


def gold_letter(answer, items):
    a = str(answer).strip()
    letters = [l for l, _ in items]
    m = re.match(r"^\(?([A-J])\)?(?:[.:]\s*.*)?$", a)
    if m and m.group(1) in letters:
        return m.group(1)
    low = a.lower().rstrip(".")
    for l, t in items:
        if low == t.lower().rstrip("."):
            return l
    for l, t in items:
        if t and (re.search(r"\b" + re.escape(t.lower()) + r"\b", low) or re.search(r"\b" + re.escape(low) + r"\b", t.lower())):
            return l
    return None


def parse_reply(text):
    t = str(text)
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            ans = str(json.loads(m.group(0)).get("answer", "")).strip().upper()
            if ans[:1] in LETTERS:
                return ans[:1]
        except Exception:  # noqa: BLE001
            pass
    m = re.search(r'"answer"\s*:\s*"?\(?([A-J])', t) or re.search(r"\b([A-J])\b", t)
    return m.group(1) if m else None


BASE = ("These are frames sampled at about 2 frames per second from a short video clip. The people are marked with "
        "boxes and ID labels (for example P0, P1, ...) that are part of the video. Use the frames to answer a "
        "multiple-choice question about where people are looking.")
NOTE_B = ("A specialized gaze-estimation model (Gaze-LLE) also analyzed these frames. Its detected heads carry small "
          "yellow tags H1, H2, ... (these are NOT the person IDs; match them to the person labels yourself). Its "
          "estimates of whom each head looks at:\n{summary}\nThe gaze model can be wrong; treat it as evidence.")
NOTE_C = ("A specialized gaze-estimation model (Gaze-LLE) annotated the frames: each detected head has a small yellow "
          "tag H1, H2, ... (NOT the person IDs) and a colored arrow from that head to the point the model thinks the "
          "person looks at. A tag 'OUT' means it thinks the person looks outside the frame. The gaze model can be "
          "wrong; treat it as evidence.")


def question_text(question, items):
    opts = "\n".join(f"{l}. {t}" for l, t in items)
    return (f"Question: {question}\nOptions:\n{opts}\n"
            'Reply with JSON only: {"answer": "<letter>", "reason": "<at most 20 words>"}')


def build_content(cond, frame_ts, images_b64, question, items, summary=""):
    """a = frames, b = frames + gaze text, c = frames with arrows, d = arrows + gaze text."""
    content = [{"type": "text", "text": BASE + ("\n\n" + NOTE_C if cond in ("c", "d") else "")}]
    for k, (t, b64) in enumerate(zip(frame_ts, images_b64)):
        content.append({"type": "text", "text": f"Frame {k + 1} (t = {t:.1f} s):"})
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
    tail = (NOTE_B.format(summary=summary) + "\n\n" if cond in ("b", "d") else "") + question_text(question, items)
    content.append({"type": "text", "text": tail})
    return content


def paired_bootstrap(a, b, n=2000, seed=0):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0:
        return 0.0, 0.0, 0.0
    idx = np.random.default_rng(seed).integers(0, len(a), (n, len(a)))
    d = (b[idx] - a[idx]).mean(1)
    return float(b.mean() - a.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


COLORS = [(224, 125, 37), (48, 114, 244), (23, 138, 0), (226, 76, 106), (172, 127, 238), (71, 70, 236)]  # BGR: blue, orange, green, violet, pink, red


def draw(frame, dets, arrows, scale_ref=None):
    """dets: [{'label','hbox','peak','target':kind}] -> annotated copy (cv2, BGR)."""
    import cv2

    img = frame.copy()
    s = max(1.0, (scale_ref or max(img.shape[:2])) / 700)
    th, fs = max(1, int(2 * s)), 0.5 * s
    for k, d in enumerate(dets):
        col = COLORS[k % len(COLORS)]
        x1, y1, x2, y2 = [int(v) for v in d["hbox"]]
        hc = ((x1 + x2) // 2, (y1 + y2) // 2)
        if arrows and d.get("peak") is not None and d.get("target") != "out":
            p = (int(d["peak"][0]), int(d["peak"][1]))
            cv2.arrowedLine(img, hc, p, col, th + 1, tipLength=0.04)
            cv2.circle(img, p, int(5 * s), col, -1)
        tag = d["label"] + (" OUT" if arrows and d.get("target") == "out" else "")
        (tw, tht), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        ty = max(y1 - 4, tht + 4)
        cv2.rectangle(img, (x1, ty - tht - 4), (x1 + tw + 4, ty + 2), (0, 230, 255), -1)
        cv2.putText(img, tag, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th)
    return img


def to_jpeg_b64(img, long_side=768, quality=85):
    import base64

    import cv2

    h, w = img.shape[:2]
    r = long_side / max(h, w)
    if r < 1:
        img = cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode()
