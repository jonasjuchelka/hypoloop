"""Mailer: finds new/updated plots and builds an email with inline images (no SMTP, no network)."""
import os
import sys
import types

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
import mailer_job as mj  # noqa: E402

PNG = (b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
       b"\x00\x00\x00\rIDATx\x9cc\xf8\x0f\x00\x00\x01\x01\x00\x05\x18\xd8N\x00\x00\x00\x00IEND\xaeB`\x82")


def test_changed_and_email(tmp_path):
    for f in ("1_roc.png", "2_learning_curve.png"):
        (tmp_path / f).write_bytes(PNG)
    (tmp_path / "results.json").write_text("{}")
    new = mj.changed(str(tmp_path), {})
    assert [f for f, _ in new] == ["1_roc.png", "2_learning_curve.png"]
    assert mj.changed(str(tmp_path), dict(new)) == []
    msg = mj.build_email([str(tmp_path / f) for f, _ in new], ["ROC: AUC 0.749"], "HypoLoop night curves (2 new)")
    html_part = msg.get_body(("html",))
    images = [p for p in msg.walk() if p.get_content_type() == "image/png"]
    assert "cid:" in html_part.get_content() and "AUC 0.749" in html_part.get_content() and len(images) == 2
    html = msg.get_payload()[1]
    assert html.get_content_type() == "multipart/related"
