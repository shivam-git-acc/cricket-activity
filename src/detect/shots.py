"""Camera-cut detection, so tracks and roles are not carried over to a different shot."""
from __future__ import annotations

import cv2
import numpy as np


class CutDetector:
    """Flags a hard cut when colour layout and pixels both change sharply between two frames."""

    def __init__(self, hist_thr: float = 0.35, diff_thr: float = 18.0, min_gap: int = 8):
        self.hist_thr, self.diff_thr, self.min_gap = hist_thr, diff_thr, min_gap
        self.reset()

    def reset(self):
        self.prev = None
        self.since = 0

    @staticmethod
    def _describe(frame: np.ndarray):
        small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hists = []
        for part in np.array_split(hsv, 3, axis=1):     # left / middle / right keeps some layout
            h = cv2.calcHist([np.ascontiguousarray(part)], [0, 1], None, [16, 8], [0, 180, 0, 256])
            hists.append(cv2.normalize(h, None, alpha=1, norm_type=cv2.NORM_L1))
        return hists, cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)

    def __call__(self, frame: np.ndarray) -> bool:
        cur, self.since = self._describe(frame), self.since + 1
        prev, self.prev = self.prev, cur
        if prev is None:
            return False
        hist = np.mean([cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA) for a, b in zip(prev[0], cur[0])])
        diff = float(np.abs(prev[1] - cur[1]).mean())
        if hist > self.hist_thr and diff > self.diff_thr and self.since >= self.min_gap:
            self.since = 0
            return True
        return False
