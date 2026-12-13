"""Turn per-frame tracked detections into stable cricket roles.

The detector predicts 5 classes: batter, wicketkeeper, umpire, other, bowler.
This module:
  1. Smooths each track's class over time (exponential vote, weighted by confidence),
     so one bad frame doesn't flip a label.
  2. Applies field constraints per frame: at most 2 batters, at most 1 keeper,
     at most 1 bowler, at most 2 umpires. Extra tracks fall back to their next best class or "other".
  3. Splits the two batters into striker / non-striker using pitch geometry.
     In the standard end-on broadcast view (camera behind the bowler), the striker is
     at the far end, so higher up in the image (smaller box bottom y) and close
     to the wicketkeeper. The non-striker is at the bowler's end, nearer the camera.
     Some broadcasts also use the opposite end (camera behind the striker). The main umpire
     always stands at the bowler's end, so an umpire beyond both batters means the view is
     reversed and the far batter is the non-striker. The view is remembered for the whole shot.
     The split is also smoothed per track.

Output roles: striker, non_striker, bowler, umpire, wicketkeeper, other.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DET_CLASSES = ["batter", "wicketkeeper", "umpire", "other", "bowler"]
ROLES = ["striker", "non_striker", "bowler", "umpire", "wicketkeeper", "other"]
MAX_PER_CLASS = {"batter": 2, "wicketkeeper": 1, "umpire": 2, "bowler": 1}


@dataclass
class Detection:
    track_id: int
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 (pixels)
    det_class: str
    conf: float
    role: str = "other"
    role_conf: float = 0.0


@dataclass
class _TrackState:
    votes: np.ndarray = field(default_factory=lambda: np.zeros(len(DET_CLASSES)))
    striker_score: float = 0.0  # >0 -> striker, <0 -> non-striker
    last_seen: int = 0


class RoleAssigner:
    def __init__(self, decay: float = 0.85, end_decay: float = 0.8, forget_after: int = 50):
        self.decay = decay            # class-vote memory per frame
        self.end_decay = end_decay    # striker/non-striker memory per frame
        self.forget_after = forget_after
        self.tracks: dict[int, _TrackState] = {}
        self.frame_idx = 0
        self.view = 0.0               # >0 camera behind the bowler, <0 camera behind the striker

    def reset(self):
        self.tracks.clear()
        self.view = 0.0
        self.frame_idx = 0

    def update(self, dets: list[Detection]) -> list[Detection]:
        self.frame_idx += 1
        # 1. temporal class voting
        probs = {}
        for d in dets:
            st = self.tracks.setdefault(d.track_id, _TrackState())
            st.votes *= self.decay
            st.votes[DET_CLASSES.index(d.det_class)] += d.conf
            st.last_seen = self.frame_idx
            probs[d.track_id] = st.votes / max(st.votes.sum(), 1e-6)

        # 2. constraint-aware assignment: greedy by confidence for limited classes
        assigned: dict[int, str] = {}
        cls_conf: dict[int, float] = {}
        for cname, cap in MAX_PER_CLASS.items():
            ci = DET_CLASSES.index(cname)
            cands = sorted(
                (d for d in dets if d.track_id not in assigned and probs[d.track_id].argmax() == ci),
                key=lambda d: -probs[d.track_id][ci])
            for d in cands[:cap]:
                assigned[d.track_id] = cname
                cls_conf[d.track_id] = float(probs[d.track_id][ci])
        for d in dets:
            if d.track_id not in assigned:
                assigned[d.track_id] = "other"
                cls_conf[d.track_id] = float(probs[d.track_id][DET_CLASSES.index("other")])

        # 3. striker / non-striker split
        batters = [d for d in dets if assigned[d.track_id] == "batter"]
        keeper = next((d for d in dets if assigned[d.track_id] == "wicketkeeper"), None)
        umpires = [d for d in dets if assigned[d.track_id] == "umpire"]
        self._update_view(batters, umpires)
        self._split_batters(batters, keeper)

        for d in dets:
            c = assigned[d.track_id]
            if c == "batter":
                s = self.tracks[d.track_id].striker_score
                d.role = "striker" if s >= 0 else "non_striker"
                end_conf = min(1.0, 0.5 + abs(s) / 2)
                d.role_conf = round(d.conf * cls_conf[d.track_id] ** 0.5 * end_conf, 3)
            else:
                d.role = c
                d.role_conf = round(d.conf * cls_conf[d.track_id] ** 0.5, 3)

        # forget stale tracks
        stale = [t for t, s in self.tracks.items() if self.frame_idx - s.last_seen > self.forget_after]
        for t in stale:
            del self.tracks[t]
        return dets

    def _update_view(self, batters: list[Detection], umpires: list[Detection]):
        if len(batters) != 2:
            return
        feet = [d.box[3] for d in batters]
        xs = [(d.box[0] + d.box[2]) / 2 for d in batters]
        reach = max(d.box[3] - d.box[1] for d in batters)
        for u in umpires:
            x, y = (u.box[0] + u.box[2]) / 2, u.box[3]
            if not min(xs) - reach < x < max(xs) + reach:
                continue                                # square-leg umpire: says nothing about the view
            vote = abs(y - min(feet)) - abs(y - max(feet))  # umpire nearer the close batter -> normal view
            self.view = float(np.clip(self.view + np.sign(vote), -10, 10))

    def _split_batters(self, batters: list[Detection], keeper: Detection | None):
        if not batters:
            return
        def foot_y(d):
            return d.box[3]
        def center(d):
            return np.array([(d.box[0] + d.box[2]) / 2, d.box[3]])

        if len(batters) == 2:
            a, b = batters
            # far end = smaller foot y; keeper proximity breaks near-ties
            evidence = np.sign(foot_y(b) - foot_y(a))  # +1 if a is further away
            if self.view < 0:
                evidence = -evidence                   # camera behind the striker
            if keeper is not None:
                ka = np.linalg.norm(center(a) - center(keeper))
                kb = np.linalg.norm(center(b) - center(keeper))
                evidence += 0.5 * np.sign(kb - ka)
            obs = {a.track_id: evidence, b.track_id: -evidence}
        else:
            d = batters[0]
            if keeper is not None:
                # near the keeper -> striker
                h = d.box[3] - d.box[1]
                close = np.linalg.norm(center(d) - center(keeper)) < 4 * h
                obs = {d.track_id: 1.0 if close else -1.0}
            else:
                obs = {d.track_id: 0.0}  # no evidence, keep memory
        for tid, e in obs.items():
            st = self.tracks[tid]
            st.striker_score = float(np.clip(st.striker_score * self.end_decay + e, -3, 3))
