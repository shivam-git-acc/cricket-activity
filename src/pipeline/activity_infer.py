"""Run the outcome classifier over a video and return per-frame class probabilities."""
from __future__ import annotations

import numpy as np
import torch

from src.activity.features import ClipFeaturizer, read_frames, video_meta
from src.activity.model import ACTIVITIES, build_model


class ActivityPredictor:
    def __init__(self, weights: str, device: str | None = None, detector: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(weights, map_location=self.device)
        self.t = ck["t"]
        self.classes = ck.get("classes", ACTIVITIES)
        # one or more models (trained with different seeds) whose outputs are averaged
        self.models = []
        for sd in ck["state_dicts"] if "state_dicts" in ck else [ck["state_dict"]]:
            m = build_model(ck.get("model", "concat"), ck["in_dim"], len(self.classes), self.t).to(self.device)
            m.load_state_dict(sd)
            self.models.append(m.eval())
        use_crops = ck.get("use_crops", False)
        if use_crops and not detector:
            raise ValueError("this outcome model uses umpire/striker close-ups: pass the detector weights")
        self.fz = ClipFeaturizer(t=self.t, device=self.device, use_signal=ck.get("use_signal", True),
                                 crop_detector=detector if use_crops else None)
        assert self.fz.dim == ck["in_dim"], f"feature dim {self.fz.dim} != trained {ck['in_dim']}"

    @torch.no_grad()
    def _probs(self, frames) -> tuple[np.ndarray, np.ndarray]:
        x = torch.tensor(self.fz.from_frames(frames)[None], dtype=torch.float32, device=self.device)
        out = [m(x) for m in self.models]
        probs = torch.stack([torch.softmax(logits, -1)[0] for logits, _ in out]).mean(0)
        attn = torch.stack([a[0] for _, a in out]).mean(0)
        return probs.cpu().numpy(), attn.cpu().numpy()

    def predict_video(self, path: str, window_s: float = 6.0, stride_s: float = 1.0,
                      whole_if_shorter_than: float = 12.0) -> tuple[np.ndarray, list[dict]]:
        """Returns (per-frame probs [N, C], list of window predictions)."""
        n, fps = video_meta(path)
        dur = n / fps
        windows = []
        if dur <= whole_if_shorter_than:
            spans = [(0, n)]
        else:
            w, s = int(window_s * fps), max(1, int(stride_s * fps))
            spans = [(a, min(a + w, n)) for a in range(0, max(n - w, 0) + 1, s)]
        per_frame = np.zeros((n, len(self.classes)), np.float32)
        cover = np.zeros(n, np.float32)
        for a, b in spans:
            idx = np.linspace(a, b - 1, self.t).astype(int)
            p, attn = self._probs(read_frames(path, idx))
            key = int(idx[int(attn.argmax())])      # the frame the model relied on most
            per_frame[a:b] += p
            cover[a:b] += 1
            windows.append({"start_frame": int(a), "end_frame": int(b - 1),
                            "start_s": round(a / fps, 2), "end_s": round((b - 1) / fps, 2),
                            "key_frame": key, "probs": {c: round(float(v), 4) for c, v in zip(self.classes, p)}})
        per_frame /= np.maximum(cover, 1)[:, None]
        return per_frame, windows


def events_from_probs(per_frame: np.ndarray, classes: list[str], fps: float,
                      min_conf: float = 0.5, min_len_s: float = 1.0) -> list[dict]:
    """Group consecutive frames whose top class is a non-normal event into event segments."""
    top = per_frame.argmax(1)
    conf = per_frame.max(1)
    events, start = [], None
    for i in range(len(top) + 1):
        cur = classes[top[i]] if i < len(top) and conf[i] >= min_conf else None
        if cur == "normal":
            cur = None
        if start is not None and (cur != classes[top[start]] or i == len(top)):
            if (i - start) / fps >= min_len_s:
                events.append({"label": classes[top[start]], "start_frame": start, "end_frame": i - 1,
                               "start_s": round(start / fps, 2), "end_s": round((i - 1) / fps, 2),
                               "confidence": round(float(conf[start:i].mean()), 4)})
            start = None
        if start is None and cur is not None:
            start = i
    return events


def anchor_events(events: list[dict], windows: list[dict], fps: float, lead_s: float = 0.5) -> list[dict]:
    """Start each event near the frame with the highest temporal attention, not at the window start.

    The classifier gives one answer per window, so this is an estimate of the moment, not a trained one.
    """
    out = []
    for e in events:
        keys = [w["key_frame"] for w in windows
                if "key_frame" in w and max(w["probs"], key=w["probs"].get) == e["label"]
                and w["start_frame"] <= e["end_frame"] and w["end_frame"] >= e["start_frame"]]
        if keys:
            start = max(e["start_frame"], min(keys) - int(lead_s * fps))
            if start < e["end_frame"]:
                e = {**e, "start_frame": start, "start_s": round(start / fps, 2), "anchored": True}
        out.append(e)
    return out
