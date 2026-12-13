"""Per-frame features for delivery-outcome classification.

For each clip we sample T frames and compute two feature streams:
  * appearance: a frozen DINOv2 image embedding per frame (CLS + mean patch token).
    This captures the scene: boundary rope shots, crowd, umpire close-ups,
    the batter's body contact, batters running.
  * signal: hand-crafted umpire-signal features from YOLO-pose keypoints
    (arms straight out = wide, both arms up = six, waving arm = four,
    tapping a raised knee = leg bye). We take the person in the frame
    with the strongest arm signal, so no umpire detector is needed here.

  * player crops (optional): embeddings of umpire and striker close-ups found by our detector.

They are concatenated per frame -> [T, D], fed to the temporal head.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

SIG_DIM = 10


def video_meta(path: str) -> tuple[int, float]:
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    return n, fps


def sample_indices(n_frames: int, t: int, jitter: bool = False, rng: np.random.Generator | None = None,
                   crop: tuple[float, float] = (0.0, 1.0)) -> np.ndarray:
    """T indices spread over [crop0, crop1] of the clip; with jitter, each lands randomly in its segment."""
    lo, hi = int(crop[0] * n_frames), max(int(crop[1] * n_frames), int(crop[0] * n_frames) + 1)
    edges = np.linspace(lo, hi, t + 1)
    if jitter:
        rng = rng or np.random.default_rng()
        idx = edges[:-1] + rng.random(t) * (edges[1:] - edges[:-1])
    else:
        idx = (edges[:-1] + edges[1:]) / 2
    return np.clip(idx.astype(int), 0, max(n_frames - 1, 0))


def read_frames(path: str, indices: np.ndarray) -> list[np.ndarray]:
    """Read the given frame indices (BGR). Missing frames repeat the last good one."""
    cap = cv2.VideoCapture(path)
    wanted = sorted(set(int(i) for i in indices))
    got, i, last = {}, 0, None
    target = iter(wanted)
    nxt = next(target, None)
    while nxt is not None:
        ok, frame = cap.read()
        if not ok:
            break
        if i == nxt:
            got[i] = frame
            last = frame
            nxt = next(target, None)
        i += 1
    cap.release()
    out = []
    for j in indices:
        f = got.get(int(j), last)
        if f is None:
            f = np.zeros((224, 224, 3), np.uint8)
        out.append(f)
    return out


class AppearanceEncoder:
    def __init__(self, name: str = "facebook/dinov2-small", device: str | None = None):
        from transformers import AutoImageProcessor, AutoModel
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()
        self.dim = self.model.config.hidden_size * 2

    @torch.no_grad()
    def __call__(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
        inp = self.proc(images=rgb, return_tensors="pt").to(self.device)
        h = self.model(**inp).last_hidden_state  # [T, 1+N, C]
        feat = torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=-1)
        return feat.float().cpu().numpy()


class SignalEncoder:
    """Umpire-signal features from YOLO-pose (COCO 17 keypoints)."""
    # COCO indices
    LSH, RSH, LEL, REL, LWR, RWR, LHIP, RHIP, LKN, RKN = 5, 6, 7, 8, 9, 10, 11, 12, 13, 14

    def __init__(self, weights: str = "yolo11s-pose.pt", device: str | None = None, conf: float = 0.3):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.device, self.conf = device, conf
        self.dim = SIG_DIM

    def person_features(self, k: np.ndarray, kc: np.ndarray) -> np.ndarray | None:
        """k: [17,2] keypoints (pixels), kc: [17] confidences."""
        need = [self.LSH, self.RSH, self.LHIP, self.RHIP]
        if (kc[need] < 0.3).any():
            return None
        sh = (k[self.LSH] + k[self.RSH]) / 2
        hip = (k[self.LHIP] + k[self.RHIP]) / 2
        torso = max(np.linalg.norm(sh - hip), 1.0)
        f = np.zeros(SIG_DIM, np.float32)
        for j, (s, w) in enumerate([(self.LSH, self.LWR), (self.RSH, self.RWR)]):
            if kc[w] < 0.3:
                continue
            f[j] = (k[s, 1] - k[w, 1]) / torso              # wrist height above shoulder
            f[2 + j] = abs(k[w, 0] - k[s, 0]) / torso       # horizontal reach
            v = k[w] - k[s]
            f[4 + j] = np.arctan2(-v[1], abs(v[0]) + 1e-6) / (np.pi / 2)  # elevation in [-1,1]
        knee_up = []
        for hp, kn in [(self.LHIP, self.LKN), (self.RHIP, self.RKN)]:
            if kc[kn] >= 0.3:
                knee_up.append((k[kn, 1] - k[hp, 1]) / torso)  # small => knee raised
        f[6] = -min(knee_up) if knee_up else 0.0
        dists = [np.linalg.norm(k[w] - k[kn]) / torso
                 for w in (self.LWR, self.RWR) for kn in (self.LKN, self.RKN)
                 if kc[w] >= 0.3 and kc[kn] >= 0.3]
        f[7] = -min(dists) if dists else -3.0                  # hand near knee (leg bye tap)
        f[8] = float(f[2] > 1.0 and f[3] > 1.0 and abs(f[0]) < 0.6 and abs(f[1]) < 0.6)  # wide pose
        f[9] = float(f[0] > 0.8 and f[1] > 0.8)                # both arms up (six)
        return f

    @torch.no_grad()
    def __call__(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(frames_bgr), SIG_DIM), np.float32)
        out[:, 7] = -3.0
        results = self.model.predict(frames_bgr, conf=self.conf, verbose=False, device=self.device)
        for t, r in enumerate(results):
            if r.keypoints is None or r.keypoints.xy is None or len(r.keypoints.xy) == 0:
                continue
            kxy = r.keypoints.xy.cpu().numpy()
            kcf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else np.ones(kxy.shape[:2])
            best, best_score = None, -np.inf
            for k, kc in zip(kxy, kcf):
                f = self.person_features(k, kc)
                if f is None:
                    continue
                score = max(f[0], f[1]) + 0.5 * (f[2] + f[3]) + f[8] + f[9]
                if score > best_score:
                    best, best_score = f, score
            if best is not None:
                out[t] = best
        return out


class PlayerCropEncoder:
    """Close-ups of the umpire and the striker, found by our own detector.

    In a wide broadcast frame both are only a few dozen pixels tall, too small for the whole-frame
    embedding to show an umpire signal or pad contact. We crop them from the full-resolution frame and
    embed the crops, so the temporal model learns these cues from pixels, without pose rules.
    Per frame: [umpire emb, striker emb, umpire found, striker found].
    """

    def __init__(self, detector_weights: str, app: AppearanceEncoder, conf: float = 0.25, imgsz: int = 960,
                 pad: float = 0.35, device: str | None = None, batch: int = 4):
        from ultralytics import YOLO
        self.det = YOLO(detector_weights)
        self.names = {i: n.lower() for i, n in self.det.names.items()}
        self.app, self.conf, self.imgsz, self.pad = app, conf, imgsz, pad
        self.device, self.batch = device, batch
        self.emb = app.dim
        self.dim = 2 * self.emb + 2

    def _crop(self, frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
        x1, y1, x2, y2 = box
        side = max(x2 - x1, y2 - y1) * (1 + 2 * self.pad)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        H, W = frame.shape[:2]
        a, b = int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0))
        c, d = int(min(cx + side / 2, W)), int(min(cy + side / 2, H))
        crop = frame[b:d, a:c]
        return None if crop.size == 0 else cv2.resize(crop, (224, 224), interpolation=cv2.INTER_CUBIC)

    @staticmethod
    def _fill_umpire(frames: list[np.ndarray], boxes: list, max_gap: int = 4) -> list:
        """The detector often loses the umpire while they signal (it was trained on umpires standing
        still), so borrow the box from the nearest sampled frame if the picture around it is unchanged."""
        small = [cv2.cvtColor(cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                 .astype(np.float32) for f in frames]
        out = list(boxes)
        for t in range(len(frames)):
            if boxes[t] is not None:
                continue
            near = [s for s in range(max(0, t - max_gap), min(len(frames), t + max_gap + 1)) if boxes[s] is not None]
            for s in sorted(near, key=lambda s: abs(s - t)):
                if np.abs(small[t] - small[s]).mean() < 12:     # same shot, camera roughly still
                    out[t] = boxes[s]
                    break
        return out

    @staticmethod
    def _striker(batters: np.ndarray, umpire: np.ndarray | None) -> np.ndarray | None:
        """Striker = far batter, or the near one if the umpire (bowler's end) is beyond both."""
        if len(batters) == 0:
            return None
        far, near = batters[batters[:, 3].argmin()], batters[batters[:, 3].argmax()]
        if umpire is not None and len(batters) > 1 and abs(umpire[3] - far[3]) < abs(umpire[3] - near[3]):
            return near
        return far

    @torch.no_grad()
    def __call__(self, frames_bgr: list[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(frames_bgr), self.dim), np.float32)
        umpire: list[np.ndarray | None] = [None] * len(frames_bgr)
        batters: list[np.ndarray] = []
        for s in range(0, len(frames_bgr), self.batch):     # small batches fit a 4 GB GPU
            res = self.det.predict(frames_bgr[s:s + self.batch], conf=self.conf, imgsz=self.imgsz,
                                   verbose=False, device=self.device)
            for t, r in enumerate(res, start=s):
                names = np.array([self.names[int(c)] for c in r.boxes.cls], dtype=object)
                xyxy, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
                ump = np.flatnonzero((names == "umpire") & (conf >= 0.5))  # weak ones are often the bowler
                if len(ump):
                    umpire[t] = xyxy[ump[conf[ump].argmax()]]
                batters.append(xyxy[names == "batter"])
        filled = self._fill_umpire(frames_bgr, umpire)
        crops, slots = [], []
        for t, frame in enumerate(frames_bgr):
            for k, box in ((0, filled[t]), (1, self._striker(batters[t], filled[t]))):
                crop = self._crop(frame, box) if box is not None else None
                if crop is not None:
                    crops.append(crop)
                    slots.append((t, k))
        if crops:
            for (t, k), e in zip(slots, self.app(crops)):
                out[t, k * self.emb:(k + 1) * self.emb] = e
                out[t, 2 * self.emb + k] = 1.0
        return out


class ClipFeaturizer:
    def __init__(self, t: int = 16, device: str | None = None, use_signal: bool = True,
                 crop_detector: str | None = None):
        self.t = t
        self.app = AppearanceEncoder(device=device)
        self.sig = SignalEncoder(device=device) if use_signal else None
        self.crops = PlayerCropEncoder(crop_detector, self.app, device=device) if crop_detector else None
        self.dim = self.app.dim + (self.crops.dim if self.crops else 0) + (SIG_DIM if use_signal else 0)

    def from_frames(self, frames: list[np.ndarray]) -> np.ndarray:
        parts = [self.app(frames)]
        if self.crops is not None:
            parts.append(self.crops(frames))
        if self.sig is not None:
            parts.append(self.sig(frames))      # the pose signal always comes last
        return np.concatenate(parts, axis=1)

    def from_video(self, path: str, jitter: bool = False, rng=None, crop=(0.0, 1.0)) -> np.ndarray:
        n, _ = video_meta(path)
        idx = sample_indices(n, self.t, jitter=jitter, rng=rng, crop=crop)
        return self.from_frames(read_frames(path, idx))
