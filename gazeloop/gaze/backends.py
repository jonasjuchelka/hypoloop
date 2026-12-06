"""GPU / API backends (only imported on Chalk): YOLO pose tracker, Gaze-LLE, Claude."""
import numpy as np

from . import core


class YoloTracker:
    """People + head boxes with IDs that stay the same across the frames of one clip."""

    def __init__(self, weights="yolo11m-pose.pt"):
        from ultralytics import YOLO

        self.weights = weights
        YOLO(weights)  # download once

    def run(self, frames):
        from ultralytics import YOLO

        model = YOLO(self.weights)  # fresh tracker state per clip
        out = []
        for k, fr in enumerate(frames):
            H, W = fr.shape[:2]
            r = model.track(fr, persist=True, conf=0.3, verbose=False, tracker="bytetrack.yaml")[0]
            dets = []
            if r.boxes is not None and len(r.boxes):
                xyxy = r.boxes.xyxy.cpu().numpy()
                ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else None
                kps = r.keypoints.data.cpu().numpy() if r.keypoints is not None else None
                for j, pb in enumerate(xyxy):
                    tid = int(ids[j]) if ids is not None else 1000 * (k + 1) + j
                    hb = core.head_box(kps[j] if kps is not None else None, pb.tolist(), W, H)
                    dets.append({"tid": tid, "pbox": [float(v) for v in pb], "hbox": list(hb)})
            out.append(dets)
        return out


class GazeLLE:
    def __init__(self, name="gazelle_dinov2_vitl14_inout"):
        import torch

        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.transform = torch.hub.load("fkryan/gazelle", name, trust_repo=True)
        self.model.eval().to(self.dev)

    def predict(self, frame_bgr, heads):
        from PIL import Image

        H, W = frame_bgr.shape[:2]
        img = Image.fromarray(np.ascontiguousarray(frame_bgr[:, :, ::-1]))
        x = self.transform(img).unsqueeze(0).to(self.dev)
        bb = [[(max(0.0, b[0] / W), max(0.0, b[1] / H), min(1.0, b[2] / W), min(1.0, b[3] / H)) for b in heads]]
        with self.torch.no_grad():
            out = self.model({"images": x, "bboxes": bb})
        peaks, inouts = [], []
        io = out.get("inout")
        for k in range(len(heads)):
            hm = out["heatmap"][0][k].float().cpu().numpy()
            py, px = np.unravel_index(int(hm.argmax()), hm.shape)
            peaks.append(((px + 0.5) / hm.shape[1] * W, (py + 0.5) / hm.shape[0] * H))
            inouts.append(None if io is None or io[0] is None else float(io[0][k]))
        return peaks, inouts


class Claude:
    def __init__(self, model="claude-opus-5-5"):
        import anthropic

        self.client = anthropic.Anthropic(max_retries=8)
        self.model = model

    def ask(self, content, max_tokens=200):
        r = self.client.messages.create(model=self.model, max_tokens=max_tokens,
                                        messages=[{"role": "user", "content": content}])
        text = "".join(getattr(b, "text", "") for b in r.content)
        return text, {"input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens}
