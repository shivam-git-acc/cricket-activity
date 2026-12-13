"""YOLO detector + ByteTrack + RoleAssigner, one frame at a time."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from ultralytics import YOLO

from .roles import DET_CLASSES, Detection, RoleAssigner

DEFAULT_TRACKER = str(Path(__file__).resolve().parents[2] / "configs" / "bytetrack_cricket.yaml")


class PlayerTracker:
    def __init__(self, weights: str, conf: float = 0.25, imgsz: int = 960,
                 tracker_cfg: str = DEFAULT_TRACKER, device: str | None = None):
        self.model = YOLO(weights)
        self.names = {i: n.lower() for i, n in self.model.names.items()}
        self.conf, self.imgsz, self.tracker_cfg, self.device = conf, imgsz, tracker_cfg, device
        self.roles = RoleAssigner()
        self._coco = "person" in self.names.values()
        self.id_offset = self.max_id = 0

    def reset(self):
        """Call between unrelated videos/shots."""
        self.roles.reset()
        self.id_offset = self.max_id        # IDs restart at 1 after a reset; keep them unique per video
        if getattr(self.model, "predictor", None) is not None:
            for t in getattr(self.model.predictor, "trackers", []) or []:
                t.reset()

    def __call__(self, frame: np.ndarray) -> list[Detection]:
        res = self.model.track(frame, persist=True, conf=self.conf, imgsz=self.imgsz,
                               tracker=self.tracker_cfg, agnostic_nms=True, verbose=False, device=self.device)[0]
        dets = []
        if res.boxes is None or res.boxes.id is None:
            return self.roles.update([])
        for box, cls, conf, tid in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy(),
                                       res.boxes.conf.cpu().numpy(), res.boxes.id.cpu().numpy()):
            name = self.names[int(cls)]
            if self._coco:
                if name != "person":
                    continue
                name = "other"
            if name not in DET_CLASSES:
                continue
            tid = int(tid) + self.id_offset
            self.max_id = max(self.max_id, tid)
            dets.append(Detection(tid, tuple(float(v) for v in box), name, float(conf)))
        return self.roles.update(dets)
