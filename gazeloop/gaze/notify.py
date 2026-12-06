"""Email notifications from the Chalk job (Gmail SMTP with the GMAIL_APP_PASSWORD Chalk secret)."""
import html
import os
from email.message import EmailMessage
from email.utils import make_msgid

HOW = """<h3>How it worked</h3>
<ol>
<li><b>Data:</b> the job downloaded the GRASP-Bench test split (Fiona's NeurIPS 2026 benchmark) from Hugging Face and kept
only the six <b>gaze</b> categories T1–T6 (who looks at whom, eye contact, gaze following, shared attention).</li>
<li><b>Frames:</b> for each question it read the time mentioned in the question (e.g. "at around 2.7 seconds") and took
frames at 2 per second around that moment (at most 10).</li>
<li><b>Heads:</b> a YOLO pose model found every person and their head (nose, eyes, ears) and kept the same ID across frames.
These heads are tagged H1, H2, … in yellow.</li>
<li><b>Gaze-LLE:</b> Fiona's model (CVPR 2025) predicted for every head a heatmap of where that person looks. The peak of the
heatmap is the gaze point. If the peak lies on another person's head or body, that person is the target; if the model's
in/out score is below 0.5, the target is "outside the frame".</li>
<li><b>Claude ({model}) answered every question four ways:</b> a = frames only · b = frames + a text summary of the
Gaze-LLE estimates · c = frames with Gaze-LLE arrows drawn in · d = arrows + text summary.</li>
<li><b>Scoring:</b> accuracy per category, and the difference to condition a with a 95% paired bootstrap confidence
interval (resampling the same questions 2,000 times).</li>
</ol>"""

WATCH = """<h3>What to watch out for</h3>
<ul>
<li><b>Only compare a/b/c/d with each other.</b> The paper's numbers (Claude Sonnet 4.6: 30.2% gaze average) used the full
benchmark and an older model, so they are context, not a baseline.</li>
<li><b>A difference only counts if its confidence interval stays above 0.</b> If the interval crosses 0, say "no clear
effect", not "it helps".</li>
<li><b>H tags are not the P labels.</b> Claude has to match our H1/H2 tags to the video's own P0/P1 labels. Wrong matches are a
known failure source; check it in the example images.</li>
<li><b>The head detector misses people who face away</b> (no visible nose or eyes). Those people get no arrow.</li>
<li><b>Gaze-LLE can be wrong.</b> Before you claim "the gaze model helps", look at the failure examples: was the arrow wrong,
or did Claude ignore a correct arrow?</li>
<li><b>License:</b> GRASP is CC BY-NC 4.0, research only. Fine for this demo and a thesis, not for a product.</li>
</ul>"""


def send(cfg, subject, body_html, images=(), attachments=()):
    """images: paths shown inline; attachments: paths attached. Returns '' on success, else the error text."""
    pw = os.environ.get("GMAIL_APP_PASSWORD", "")
    to = cfg.get("email_to")
    if not pw or not to or cfg.get("no_ping"):
        return "email skipped"
    try:
        import smtplib

        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = to, to, subject
        msg.set_content("GazeLoop update. Open the HTML version for tables and images.")
        cids = [make_msgid(domain="gazeloop")[1:-1] for _ in images]
        imgs_html = "".join(f'<p><img src="cid:{c}" style="max-width:100%"></p><p style="color:#666;font-size:12px">'
                            f'{html.escape(os.path.basename(p))}</p>' for p, c in zip(images, cids))
        msg.add_alternative(f"<div style='font-family:Helvetica,Arial,sans-serif;font-size:14px;line-height:1.45'>"
                            f"{body_html}{imgs_html}</div>", subtype="html")
        part = msg.get_payload()[1]
        for p, c in zip(images, cids):
            sub = "png" if p.endswith(".png") else "jpeg"
            part.add_related(open(p, "rb").read(), maintype="image", subtype=sub, cid=f"<{c}>",
                             filename=os.path.basename(p))
        for p in attachments:
            msg.add_attachment(open(p, "rb").read(), maintype="application", subtype="octet-stream",
                               filename=os.path.basename(p))
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=60) as s:
            s.login(to, pw.replace(" ", ""))
            s.send_message(msg)
        return ""
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def table_html(res, conds, names):
    head = "".join(f"<th style='padding:4px 8px'>{names[c]}</th>" for c in conds)
    rows = []
    for code, v in res["per_cat"].items():
        rows.append(f"<tr><td style='padding:4px 8px'>{code}</td><td>{v['n']}</td>"
                    + "".join(f"<td style='padding:4px 8px'>{v[c]}%</td>" for c in conds) + "</tr>")
    o = res["overall"]
    rows.append(f"<tr style='font-weight:bold'><td style='padding:4px 8px'>all</td><td>{res['n_items']}</td>"
                + "".join(f"<td style='padding:4px 8px'>{o[c]}%</td>" for c in conds) + "</tr>")
    return (f"<table style='border-collapse:collapse' border='1' bordercolor='#ddd'><tr><th>Category</th><th>n</th>{head}</tr>"
            + "".join(rows) + "</table>")
