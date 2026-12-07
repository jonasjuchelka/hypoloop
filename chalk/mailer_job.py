"""Emails the night curves as real images, straight from Chalk (Gmail SMTP with an app password).

Checks chalk://hypoloop-cache/night/ every 5 minutes. When a plot is new or updated, it emails it inline (with the
numbers from the night job) to Jonas. At most one email per 30 minutes, except the first and the last. Runs until
the night job is done (or 10 hours). Needs the Chalk secret GMAIL_APP_PASSWORD (Google app password).

Start (then close the lid):  python chalk/mailer_job.py start
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

import chalkcompute

MOUNT = "/cache"
VOLUME = ("hypoloop-cache", MOUNT)
IMAGE = chalkcompute.Image.base("python:3.12-slim").run_commands("pip install numpy")
SECRETS = [chalkcompute.Secret.from_chalk_env("GMAIL_APP_PASSWORD")]
TO = "jonas.juchelka@gmail.com"
TOPIC = os.environ.get("HYPO_NTFY", "hypoloop-jj-3233fd2bbd")
EVERY, MIN_GAP, HOURS = 300, 1800, 10.0
CAPTIONS = {"1_roc.png": "ROC curves of the audited model on test X-rays, by group",
            "2_learning_curve.png": "Probe learning curve: AUC vs number of training X-rays",
            "3_sae_sweep.png": "PyTorch SAE sweep: loss, dead neurons, best concept AUC per epoch",
            "4_seed_stability.png": "Seed stability: how often the top concepts come back in retrains",
            "5_baselines.png": "Sanity check: trained SAE vs random SAE vs shuffled labels",
            "6_drain.png": "Drain test: model AUC with vs without a chest drain, and the SAE neurons that track drains",
            "7_cross_validation.png": "Cross-validation by patient: probe AUC per fold, and SAE neurons picked vs held-out"}


def changed(night_dir, sent):
    """PNG files that are new or modified since they were last emailed: [(name, mtime)]."""
    out = []
    for f in sorted(os.listdir(night_dir)) if os.path.isdir(night_dir) else []:
        if f.endswith(".png"):
            m = os.path.getmtime(os.path.join(night_dir, f))
            if sent.get(f) != m:
                out.append((f, m))
    return out


def build_email(pngs, notes, subject):
    """HTML email with every PNG shown inline (cid) and the night job's numbers above it."""
    from email.message import EmailMessage
    from email.utils import make_msgid

    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = TO, TO, subject
    msg.set_content("HypoLoop night curves:\n" + "\n".join(notes) + "\n\n(Images are inline in the HTML version.)")
    cids = [make_msgid(domain="hypoloop")[1:-1] for _ in pngs]
    html = ["<h2>HypoLoop: night curves from Chalk</h2>"]
    if notes:
        html.append("<ul>" + "".join(f"<li>{n}</li>" for n in notes) + "</ul>")
    for p, cid in zip(pngs, cids):
        name = os.path.basename(p)
        html.append(f"<h3>{CAPTIONS.get(name, name)}</h3><img src=\"cid:{cid}\" style=\"max-width:100%\">")
    msg.add_alternative("".join(html), subtype="html")
    part = msg.get_payload()[1]
    for p, cid in zip(pngs, cids):
        part.add_related(open(p, "rb").read(), maintype="image", subtype="png", cid=f"<{cid}>",
                         filename=os.path.basename(p))
    return msg


def send(msg, password):
    import smtplib

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=60) as s:
        s.login(TO, password.replace(" ", ""))
        s.send_message(msg)


def ping(topic, title, text, prio=2):
    try:
        urllib.request.urlopen(urllib.request.Request(f"https://ntfy.sh/{topic}", data=text.encode(), method="POST",
                                                      headers={"Title": title, "Priority": str(prio)}), timeout=20)
    except Exception:  # noqa: BLE001
        pass


def _hook(name):
    p = f"{MOUNT}/.chalk-volume/{name}"
    if os.path.exists(p):
        subprocess.run([p], check=False)


@chalkcompute.function(image=IMAGE, cpu="1", memory="2Gi", volumes=[VOLUME], secrets=SECRETS, retries=1)
def mailer_job(topic: str, hours: float = HOURS) -> str:
    pw = os.environ.get("GMAIL_APP_PASSWORD", "")
    night, state_p = f"{MOUNT}/night", f"{MOUNT}/mailer_state.json"
    st = json.load(open(state_p)) if os.path.exists(state_p) else {"sent": {}, "notes_sent": 0, "last": 0, "n": 0}
    t_end = time.time() + hours * 3600
    while time.time() < t_end:
        _hook("reload")
        res = json.load(open(f"{night}/results.json")) if os.path.exists(f"{night}/results.json") else {}
        done = bool(res.get("done"))
        new = changed(night, st["sent"])
        due = new and (st["n"] == 0 or done or time.time() - st["last"] > MIN_GAP)
        if due:
            notes = res.get("shared", [])[st["notes_sent"]:]
            subject = f"HypoLoop night curves ({len(new)} {'final' if done else 'new'})"
            try:
                send(build_email([f"{night}/{f}" for f, _ in new], notes, subject), pw)
                st["sent"].update(dict(new))
                st["notes_sent"] += len(notes)
                st["last"], st["n"] = time.time(), st["n"] + 1
                ping(topic, "Mailer: email sent", f"{subject}: {', '.join(f for f, _ in new)}")
            except Exception as e:  # noqa: BLE001
                ping(topic, "Mailer: email FAILED", f"{type(e).__name__}: {str(e)[:300]}", 4)
                if st["n"] == 0:
                    return f"failed: {type(e).__name__}"
            json.dump(st, open(state_p, "w"))
            _hook("commit")
        if done and not changed(night, st["sent"]):
            return f"done: {st['n']} emails"
        time.sleep(EVERY)
    return f"time up: {st['n']} emails"


def main():
    if (sys.argv[1] if len(sys.argv) > 1 else "start") == "start":
        mailer_job.defer(TOPIC)
        print("Mailer queued on Chalk: the first email with the curves so far arrives in a few minutes.")


if __name__ == "__main__":
    main()
