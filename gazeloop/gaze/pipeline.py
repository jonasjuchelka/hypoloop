"""GazeLoop pipeline: GRASP-Bench gaze questions -> Gaze-LLE -> Claude under 3 conditions -> accuracy.

Conditions: a = frames only, b = frames + Gaze-LLE summary as text, c = frames with Gaze-LLE arrows.
Every stage is resumable: finished items are saved to the volume and skipped on a re-run.
"""
import csv
import glob
import html
import json
import os
import random
import shutil
import tarfile
import threading
import time
import traceback
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from . import core, notify

CONDS = ("a", "b", "c", "d")
NAMES = {"a": "a: frames only", "b": "b: + gaze text", "c": "c: + gaze arrows", "d": "d: arrows + text"}


class Ctx:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = cfg.get("root", "/cache/gaze")
        self.mount = cfg.get("mount", "/cache")
        for d in ("raw", "items", "answers", "out", "out/examples"):
            os.makedirs(os.path.join(self.root, d), exist_ok=True)
        self.lock = threading.Lock()

    def p(self, *parts):
        return os.path.join(self.root, *parts)

    def log(self, msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with self.lock, open(self.p("out", "log.txt"), "a") as f:
            f.write(line + "\n")

    def ping(self, title, text, prio=3):
        self.log(f"[ping] {title}: {text[:200]}")
        topic = self.cfg.get("topic")
        if not topic or self.cfg.get("no_ping"):
            return
        try:
            req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=text[:3500].encode(), method="POST",
                                         headers={"Title": ("GazeLoop: " + title)[:120], "Priority": str(prio)})
            urllib.request.urlopen(req, timeout=20)
        except Exception:  # noqa: BLE001
            pass

    def commit(self):
        hook = os.path.join(self.mount, ".chalk-volume", "commit")
        if os.path.exists(hook):
            os.system(hook)


# ---------------------------------------------------------------- data
def stage_download(ctx):
    raw = ctx.p("raw")
    done = os.path.join(raw, "bench", ".extracted")
    if os.path.exists(done):
        return os.path.join(raw, "bench")
    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN") or None
    if not token:
        raise RuntimeError("HF_TOKEN missing in Chalk secrets (chalk secret set HF_TOKEN)")
    ctx.log("downloading GRASP test split from Hugging Face")
    try:
        for fn in ("test/annotations.jsonl", "test/grasp_bench.tar"):
            hf_hub_download("interlive/GRASP", fn, repo_type="dataset", token=token, local_dir=raw)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Hugging Face download failed ({type(e).__name__}: {str(e)[:300]}). "
                           "Did you click 'agree' on the GRASP dataset page with the same account as the token?")
    tar_p = os.path.join(raw, "test", "grasp_bench.tar")
    os.makedirs(os.path.join(raw, "bench"), exist_ok=True)
    with tarfile.open(tar_p) as t:
        t.extractall(os.path.join(raw, "bench"), filter="data")
    open(done, "w").write("ok")
    os.remove(tar_p)
    ctx.commit()
    return os.path.join(raw, "bench")


def _video_index(bench):
    idx = {}
    for p in glob.glob(os.path.join(bench, "**", "*.mp4"), recursive=True):
        idx.setdefault(os.path.basename(p), p)
    return idx


def load_items(ctx, bench):
    """Unified items: id, category, code, question, options(list of (L,text)), gold, video."""
    vids = _video_index(bench)
    items, raw_cats = [], {}
    for jp in sorted(glob.glob(os.path.join(bench, "**", "*.json"), recursive=True)):
        try:
            d = json.load(open(jp))
        except Exception:  # noqa: BLE001
            continue
        qa = d.get("qa", d)
        clip = d.get("clip_file") or d.get("video") or qa.get("clip_file") or qa.get("video")
        cat = qa.get("category", d.get("category", ""))
        code = next((c for c in (core.gaze_code(qa.get(k, d.get(k))) for k in ("category", "task", "type", "subcategory")
                                 if qa.get(k, d.get(k))) if c), None)
        raw_cats[str(cat)] = raw_cats.get(str(cat), 0) + 1
        if not clip or not qa.get("question"):
            continue
        vp = vids.get(os.path.basename(str(clip)))
        if vp is None and os.path.exists(os.path.join(os.path.dirname(jp), str(clip))):
            vp = os.path.join(os.path.dirname(jp), str(clip))
        opts = core.normalize_options(qa.get("options"))
        items.append({"id": os.path.splitext(os.path.basename(jp))[0], "category": str(cat),
                      "code": code, "question": qa["question"], "options": opts,
                      "gold": core.gold_letter(qa.get("answer", ""), opts) if opts else None,
                      "answer_raw": str(qa.get("answer", "")), "video": vp})
    if not items:
        ap = os.path.join(os.path.dirname(bench), "test", "annotations.jsonl")
        for line in open(ap) if os.path.exists(ap) else []:
            d = json.loads(line)
            cat = d.get("category", "")
            raw_cats[str(cat)] = raw_cats.get(str(cat), 0) + 1
            if d.get("format", "mcq") != "mcq" or not d.get("question"):
                continue
            opts = core.normalize_options(d.get("options"))
            items.append({"id": str(d.get("id")), "category": str(cat), "code": core.gaze_code(cat),
                          "question": d["question"], "options": opts,
                          "gold": core.gold_letter(d.get("answer", ""), opts) if opts else None,
                          "answer_raw": str(d.get("answer", "")), "video": vids.get(os.path.basename(str(d.get("video"))))})
    return items, raw_cats, vids


def format_report(ctx, bench, items, raw_cats, vids):
    import cv2

    lines = ["# GRASP-Bench format report", f"- JSON items: {len(items)}, MP4 files: {len(vids)}",
             "- categories: " + json.dumps(raw_cats)]
    js = sorted(glob.glob(os.path.join(bench, "**", "*.json"), recursive=True))[:2]
    for jp in js:
        lines.append(f"- example `{os.path.relpath(jp, bench)}`:\n```\n{open(jp).read()[:1500]}\n```")
    first = next((it for it in items if it["video"]), None)
    if first:
        cap = cv2.VideoCapture(first["video"])
        lines.append(f"- first video {os.path.basename(first['video'])}: {int(cap.get(3))}x{int(cap.get(4))}, "
                     f"fps {cap.get(5):.1f}, frames {int(cap.get(7))}")
        ok, fr = cap.read()
        if ok:
            cv2.imwrite(ctx.p("out", "example_raw_frame.jpg"), fr)
    no_gold = sum(1 for it in items if it["code"] and it["options"] and not it["gold"])
    no_vid = sum(1 for it in items if it["code"] and not it["video"])
    lines.append(f"- gaze items without parsable gold answer: {no_gold}; without video: {no_vid}")
    open(ctx.p("out", "format_report.md"), "w").write("\n".join(lines) + "\n")
    return lines


def select(items, n_per_cat, seed=0):
    ok = [it for it in items if it["code"] and it["video"] and it["options"] and it["gold"]]
    by = {}
    for it in ok:
        by.setdefault(it["code"], []).append(it)
    rng, sel = random.Random(seed), []
    for code in sorted(by):
        g = sorted(by[code], key=lambda x: x["id"])
        rng.shuffle(g)
        sel += g[:n_per_cat]
    return sel


# ---------------------------------------------------------------- gaze
def read_frames(video, times):
    import cv2

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    dur = n / fps if n else 0.0
    ts = core.pick_frame_times(dur, times)
    out = []
    for t in ts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(int(round(t * fps)), max(n - 1, 0)))
        ok, fr = cap.read()
        if ok:
            out.append((t, fr))
    return out, dur


def gaze_item(ctx, it, detector, gazer):
    import cv2

    d = ctx.p("items", it["id"])
    if os.path.exists(os.path.join(d, "gaze.json")):
        return json.load(open(os.path.join(d, "gaze.json")))
    os.makedirs(d, exist_ok=True)
    frames, dur = read_frames(it["video"], core.parse_times(it["question"]))
    if not frames:
        raise RuntimeError(f"no frames read from {it['video']}")
    tracks = detector.run([f for _, f in frames])
    relabel, recs = {}, []
    for k, ((t, fr), dets) in enumerate(zip(frames, tracks)):
        H, W = fr.shape[:2]
        for dd in dets:
            relabel.setdefault(dd["tid"], f"H{len(relabel) + 1}")
        heads = [dd["hbox"] for dd in dets]
        peaks, inouts = gazer.predict(fr, heads) if heads else ([], [])
        tg = core.assign_targets(peaks, inouts, heads, [dd["pbox"] for dd in dets])
        labels = [relabel[dd["tid"]] for dd in dets]
        rec = {"t": t, "W": W, "H": H, "dets": []}
        for j, dd in enumerate(dets):
            rec["dets"].append({"label": labels[j], "hbox": [round(v, 1) for v in dd["hbox"]],
                                "pbox": [round(v, 1) for v in dd["pbox"]],
                                "peak": [round(peaks[j][0], 1), round(peaks[j][1], 1)],
                                "inout": None if inouts[j] is None else round(inouts[j], 3),
                                "target": tg[j][0], "target_label": core.target_text(tg[j], labels)})
        recs.append(rec)
        for cond, img in (("a", fr), ("b", core.draw(fr, rec["dets"], False)), ("c", core.draw(fr, rec["dets"], True))):
            cv2.imwrite(os.path.join(d, f"{cond}_{k:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    out = {"id": it["id"], "duration": dur, "frames": recs, "summary": core.summarize(recs)}
    json.dump(out, open(os.path.join(d, "gaze.json"), "w"))
    return out


def stage_gaze(ctx, items, detector, gazer, label="gaze", strict=False):
    t0, fails = time.time(), 0
    for i, it in enumerate(items):
        try:
            gaze_item(ctx, it, detector, gazer)
        except Exception as e:  # noqa: BLE001
            if strict:
                raise
            fails += 1
            ctx.log(f"gaze failed for {it['id']}: {type(e).__name__}: {e}")
            if fails > max(5, len(items) // 5):
                raise
        if (i + 1) % 20 == 0:
            ctx.commit()
        if len(items) >= 40 and (i + 1) in {len(items) // 4, len(items) // 2, 3 * len(items) // 4}:
            ctx.ping(f"{label} {i + 1}/{len(items)}", f"{time.time() - t0:.0f}s so far, {fails} failed", 2)
    ctx.commit()
    return fails


# ---------------------------------------------------------------- claude
def ask_item(ctx, it, cond, client):
    import cv2

    ap = ctx.p("answers", f"{it['id']}_{cond}.json")
    if os.path.exists(ap):
        return json.load(open(ap))
    g = json.load(open(ctx.p("items", it["id"], "gaze.json")))
    src = "c" if cond == "d" else cond
    imgs = [core.to_jpeg_b64(cv2.imread(ctx.p("items", it["id"], f"{src}_{k:02d}.jpg")))
            for k in range(len(g["frames"]))]
    content = core.build_content(cond, [f["t"] for f in g["frames"]], imgs, it["question"], it["options"], g["summary"])
    text, usage = client.ask(content)
    pred = core.parse_reply(text)
    rec = {"id": it["id"], "cond": cond, "code": it["code"], "gold": it["gold"], "pred": pred,
           "correct": pred == it["gold"], "reply": text[:600], "usage": usage}
    json.dump(rec, open(ap, "w"))
    return rec


def stage_claude(ctx, items, client, workers=4, label="claude", strict=False):
    tasks = [(it, c) for it in items for c in CONDS
             if os.path.exists(ctx.p("items", it["id"], "gaze.json"))]
    t0, done, fails = time.time(), 0, 0
    marks = {len(tasks) // 4, len(tasks) // 2, 3 * len(tasks) // 4}
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(ask_item, ctx, it, c, client): (it["id"], c) for it, c in tasks}
        for f in as_completed(futs):
            done += 1
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                if strict:
                    raise
                fails += 1
                ctx.log(f"claude failed {futs[f]}: {type(e).__name__}: {str(e)[:200]}")
                if fails > max(10, len(tasks) // 5):
                    raise
            if done % 30 == 0:
                ctx.commit()
            if len(tasks) >= 60 and done in marks:
                ctx.ping(f"{label} {done}/{len(tasks)}", f"{time.time() - t0:.0f}s so far, {fails} failed", 2)
    ctx.commit()
    return fails


# ---------------------------------------------------------------- score
def stage_score(ctx, items):
    recs = {}
    for it in items:
        for c in CONDS:
            ap = ctx.p("answers", f"{it['id']}_{c}.json")
            if os.path.exists(ap):
                recs[(it["id"], c)] = json.load(open(ap))
    full = [it for it in items if all((it["id"], c) in recs for c in CONDS)]
    codes = sorted({it["code"] for it in full})
    res = {"n_items": len(full), "per_cat": {}, "overall": {}, "deltas": {}, "tokens_in": 0, "tokens_out": 0}
    for r in recs.values():
        u = r.get("usage") or {}
        res["tokens_in"] += u.get("input_tokens", 0)
        res["tokens_out"] += u.get("output_tokens", 0)
    vec = {c: [float(recs[(it["id"], c)]["correct"]) for it in full] for c in CONDS}
    for c in CONDS:
        res["overall"][c] = round(100 * sum(vec[c]) / max(len(full), 1), 1)
    for c in CONDS[1:]:
        d, lo, hi = core.paired_bootstrap(vec["a"], vec[c])
        res["deltas"][f"{c}-a"] = [round(100 * d, 1), round(100 * lo, 1), round(100 * hi, 1)]
    for code in codes:
        sub = [it for it in full if it["code"] == code]
        res["per_cat"][code] = {"n": len(sub), **{c: round(100 * sum(recs[(it["id"], c)]["correct"] for it in sub)
                                                         / len(sub), 1) for c in CONDS}}
    json.dump(res, open(ctx.p("out", "results.json"), "w"), indent=2)

    md = ["# GazeLoop results: Claude on GRASP-Bench gaze questions",
          f"Items: {res['n_items']} · model: {ctx.cfg.get('model')} · tokens in/out: {res['tokens_in']}/{res['tokens_out']}",
          "", "| Category | n | " + " | ".join(NAMES[c] for c in CONDS) + " | paper: Claude Sonnet 4.6 (full bench) |",
          "|---" * (len(CONDS) + 3) + "|"]
    for code, v in res["per_cat"].items():
        md.append(f"| {code} | {v['n']} | " + " | ".join(str(v[c]) for c in CONDS) + f" | {core.PAPER_CLAUDE_46.get(code, '')} |")
    o = res["overall"]
    md.append(f"| **all** | {res['n_items']} | " + " | ".join(f"**{o[c]}**" for c in CONDS) + " | 30.2 (avg) |")
    for k, (d, lo, hi) in res["deltas"].items():
        md.append(f"\n- {k}: {d:+.1f} points (95% paired bootstrap CI {lo:+.1f} to {hi:+.1f})")
    md.append("\nPaper numbers use the full benchmark and an older Claude; only a/b/c here are directly comparable.")
    open(ctx.p("out", "results.md"), "w").write("\n".join(md) + "\n")

    with open(ctx.p("out", "answers.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "code", "gold"] + [f"pred_{c}" for c in CONDS] + ["question", "reply_c"])
        for it in full:
            w.writerow([it["id"], it["code"], it["gold"]] + [recs[(it["id"], c)]["pred"] for c in CONDS]
                       + [it["question"], recs[(it["id"], "c")]["reply"][:200]])
    _plot(ctx, res)
    _examples(ctx, full, recs)
    tar_p = ctx.p("results.tar.gz")
    with tarfile.open(tar_p, "w:gz") as t:
        t.add(ctx.p("out"), arcname="out")
        for it in full:
            t.add(ctx.p("items", it["id"], "gaze.json"), arcname=f"gaze/{it['id']}.json")
    ctx.commit()
    return res


def _plot(ctx, res):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cats = list(res["per_cat"]) + ["all"]
    vals = {c: [res["per_cat"][k][c] for k in res["per_cat"]] + [res["overall"][c]] for c in CONDS}
    names = NAMES
    cols = {"a": "#257de0", "b": "#f47230", "c": "#00b894", "d": "#f2a600"}
    fig, ax = plt.subplots(figsize=(8.5, 3.8), dpi=150)
    w = 0.2
    for i, c in enumerate(CONDS):
        xs = [k + (i - 1.5) * w for k in range(len(cats))]
        ax.bar(xs, vals[c], w * 0.92, color=cols[c], label=names[c])
    ax.set_xticks(range(len(cats)), cats)
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#e7e7e7")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper left", fontsize=8)
    ax.set_title(f"Claude on GRASP-Bench gaze questions (n={res['n_items']})", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(ctx.p("out", "accuracy.png"))
    plt.close(fig)


def _examples(ctx, full, recs):
    win = [it for it in full if recs[(it["id"], "c")]["correct"] and not recs[(it["id"], "a")]["correct"]][:3]
    lose = [it for it in full if not recs[(it["id"], "c")]["correct"]][:3]
    for tag, group in (("helped", win), ("wrong", lose)):
        for it in group:
            g = json.load(open(ctx.p("items", it["id"], "gaze.json")))
            k = len(g["frames"]) // 2
            src = ctx.p("items", it["id"], f"c_{k:02d}.jpg")
            if os.path.exists(src):
                shutil.copy(src, ctx.p("out", "examples", f"{tag}_{it['code']}_{it['id']}.jpg"))
                open(ctx.p("out", "examples", f"{tag}_{it['code']}_{it['id']}.txt"), "w").write(
                    f"Q: {it['question']}\nOptions: {it['options']}\nGold: {it['gold']}\n"
                    + "\n".join(f"{c}: {recs[(it['id'], c)]['pred']} | {recs[(it['id'], c)]['reply'][:300]}" for c in CONDS))


# ---------------------------------------------------------------- main
def main(cfg, backends=None):
    ctx = Ctx(cfg)
    try:
        ctx.ping("started", f"GPU job running on Chalk. {cfg.get('n_per_cat')} questions per gaze category, "
                            f"model {cfg.get('model')}.", 3)
        bench = cfg.get("local_bench") or stage_download(ctx)
        items, raw_cats, vids = load_items(ctx, bench)
        rep = format_report(ctx, bench, items, raw_cats, vids)
        sel = select(items, cfg.get("n_per_cat", 50))
        by = {}
        for it in sel:
            by[it["code"]] = by.get(it["code"], 0) + 1
        ctx.ping("data ready", f"{len(items)} bench items, {len(vids)} videos. Selected {len(sel)}: {by}\n" + rep[2][:600], 3)
        if not sel:
            raise RuntimeError("no gaze items selected; see out/format_report.md")
        detector, gazer, client = backends or _real_backends(cfg, ctx)
        smoke = sel[: cfg.get("smoke", 3)]
        stage_gaze(ctx, smoke, detector, gazer, "smoke gaze", strict=True)
        stage_claude(ctx, smoke, client, label="smoke claude", strict=True)
        s_lines = []
        for it in smoke:
            g = json.load(open(ctx.p("items", it["id"], "gaze.json")))
            nd = sum(len(f["dets"]) for f in g["frames"])
            r = {c: json.load(open(ctx.p("answers", f"{it['id']}_{c}.json"))) for c in CONDS}
            s_lines.append(f"{it['code']} gold {it['gold']}: " + " ".join(f"{c}={r[c]['pred']}" for c in CONDS) + " "
                           f"({len(g['frames'])} frames, {nd} heads) | a says: {r['a']['reply'][:140]}")
        ctx.ping("smoke test passed", "\n".join(s_lines), 3)
        err = notify.send(cfg, "GazeLoop: smoke test passed, full run started",
                          "<p>The 3-question test on Chalk worked end to end (download, heads, Gaze-LLE, Claude). "
                          f"The full run now covers <b>{len(sel)} gaze questions × 4 conditions</b> with "
                          f"{html.escape(str(cfg.get('model')))}.</p><pre style='font-size:12px'>"
                          + html.escape("\n".join(s_lines)) + "</pre>"
                          + notify.HOW.format(model=html.escape(str(cfg.get("model")))) + notify.WATCH,
                          images=sorted(glob.glob(ctx.p("items", smoke[0]["id"], "c_*.jpg")))[:2])
        ctx.log(f"smoke email: {err or 'sent'}")
        f1 = stage_gaze(ctx, sel, detector, gazer)
        ctx.ping("gaze stage done", f"{len(sel)} items, {f1} failed. Now asking Claude ({len(CONDS) * len(sel)} calls).", 2)
        stage_claude(ctx, sel, client, workers=cfg.get("workers", 4))
        res = stage_score(ctx, sel)
        o, dl = res["overall"], res["deltas"]
        summ = f"n={res['n_items']}: " + " ".join(f"{c}={o[c]}%" for c in CONDS) + ". " + " ".join(
            f"{k} {v[0]:+} [{v[1]:+},{v[2]:+}]" for k, v in dl.items())
        ctx.ping("DONE", summ + f". Per category: {json.dumps(res['per_cat'])}", 4)
        deltas = "".join(f"<li><b>{k}: {v[0]:+} points</b> (95% CI {v[1]:+} to {v[2]:+})"
                         f"{' — clear effect' if v[1] > 0 or v[2] < 0 else ' — interval crosses 0, no clear effect'}</li>"
                         for k, v in dl.items())
        ex = sorted(glob.glob(ctx.p("out", "examples", "*.jpg")))[:4]
        err = notify.send(cfg, f"GazeLoop results: a {o['a']}% · b {o['b']}% · c {o['c']}% · d {o['d']}%",
                          "<h2>GazeLoop results (Project 1 for Fiona)</h2>"
                          + notify.table_html(res, CONDS, NAMES) + f"<ul>{deltas}</ul>"
                          f"<p>Tokens: {res['tokens_in']:,} in / {res['tokens_out']:,} out.</p>"
                          + notify.HOW.format(model=html.escape(str(cfg.get("model")))) + notify.WATCH
                          + "<h3>Next</h3><p>On your Mac: <code>cd ~/hypoloop && python gazeloop/chalk/gaze_job.py fetch</code> "
                          "downloads everything (answers.csv, all examples). The images below: accuracy chart, then "
                          "examples where the arrows helped and where Claude was still wrong.</p>",
                          images=[ctx.p("out", "accuracy.png")] + ex,
                          attachments=[ctx.p("out", "results.md"), ctx.p("out", "answers.csv")])
        ctx.log(f"results email: {err or 'sent'}")
        return json.dumps(res["overall"])
    except Exception:  # noqa: BLE001
        tb = traceback.format_exc()
        open(ctx.p("out", "error.txt"), "w").write(tb)
        ctx.commit()
        ctx.ping("FAILED", tb[-1500:], 5)
        notify.send(cfg, "GazeLoop FAILED on Chalk",
                    "<p>The job stopped with an error. Finished items are saved and are skipped when you restart.</p>"
                    f"<pre style='font-size:12px'>{html.escape(tb[-2500:])}</pre>"
                    "<h3>What to do</h3><ul><li>Forward this mail or paste the last lines to Claude.</li>"
                    "<li>After the fix, restart with the same start command; nothing is lost.</li>"
                    "<li>If the error mentions HF_TOKEN or 401/403: accept the conditions on the GRASP dataset page "
                    "with the same Hugging Face account as the token.</li></ul>")
        raise


PIP_NAMES = {"sklearn": "scikit-learn", "cv2": "opencv-python", "PIL": "pillow", "yaml": "pyyaml",
             "skimage": "scikit-image"}


def _real_backends(cfg, ctx=None):
    """Loads the models; if a Python package is missing, installs it and tries again (up to 4 times)."""
    import subprocess
    import sys

    for attempt in range(5):
        try:
            return _load_backends(cfg)
        except ModuleNotFoundError as e:
            mod = (e.name or str(e).split("'")[1]).split(".")[0]
            if attempt == 4:
                raise
            if ctx:
                ctx.log(f"missing module {mod}: installing {PIP_NAMES.get(mod, mod)} and retrying")
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", PIP_NAMES.get(mod, mod)], check=False)


def _load_backends(cfg):
    from .backends import Claude, GazeLLE, YoloTracker

    return YoloTracker(cfg.get("yolo", "yolo11m-pose.pt")), GazeLLE(cfg.get("gazelle", "gazelle_dinov2_vitl14_inout")), \
        Claude(cfg.get("model", "claude-opus-5-5"))
