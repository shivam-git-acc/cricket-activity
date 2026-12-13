"""Decide each player's role once per camera shot, using everything seen in that shot.

`RoleAssigner` (roles.py) works frame by frame, so a label can flicker, and the two batters can
swap when they run past each other. The video pipeline reads the whole clip before it draws, so it
can do better:
  1. A track is cut in two only where its box jumps and its detector class changes too, because then
     it has moved to another player. Any other class change is treated as detector noise.
  2. Each part gets one class: the one with the most confidence-weighted votes, with at most
     2 batters, 1 keeper, 1 bowler and 2 umpires on screen together. There are always two batters on
     the pitch, so if a wide view shows only one, the next most batter-like player becomes the other,
     preferably one at the opposite end. If three look like batters, the most keeper-like is the keeper.
  3. Batters are split into striker / non-striker with evidence from all frames where they are seen
     together: which one is at the far end, which end the umpire and bowler are at, and who is next to the
     keeper. Early frames count more, because after the ball is hit the batters may run and cross.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product

import numpy as np

from .roles import Detection

CAPS = {"batter": 2, "wicketkeeper": 1, "umpire": 2, "bowler": 1}
JUMP_IOU = 0.3         # a box that overlaps its previous one less than this has jumped
SECOND_BATTER = 0.25   # batter votes a player needs to be picked as the missing second batter


@dataclass
class _Part:
    dets: dict[int, Detection] = field(default_factory=dict)      # frame -> detection
    votes: dict[str, float] = field(default_factory=dict)
    cls: str = "other"

    def add(self, f: int, d: Detection):
        self.dets[f] = d
        self.votes[d.det_class] = self.votes.get(d.det_class, 0.0) + d.conf

    def share(self, c: str) -> float:
        return self.votes.get(c, 0.0) / max(sum(self.votes.values()), 1e-6)


def _iou(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def _split_track(seq: list[tuple[int, Detection]], min_len: int) -> list[_Part]:
    """Cut a track where its box jumps, if the player before and after the jump look different."""
    parts = [_Part()]
    for k, (f, d) in enumerate(seq):
        if k and _iou(seq[k - 1][1].box, d.box) < JUMP_IOU:
            parts.append(_Part())
        parts[-1].add(f, d)
    k = 1
    while k < len(parts):
        a, b = parts[k - 1], parts[k]
        same = max(a.votes, key=a.votes.get) == max(b.votes, key=b.votes.get)
        if same or min(len(a.dets), len(b.dets)) < min_len:
            for f, d in b.dets.items():
                a.add(f, d)
            del parts[k]
        else:
            k += 1
    return parts


def _together(a: _Part, b: _Part) -> list[int]:
    return sorted(a.dets.keys() & b.dets.keys())


def _assign_classes(parts: list[_Part]):
    """Give every part its best class, respecting how many of each can be on screen together."""
    options = sorted(((v, i, c) for i, p in enumerate(parts) for c, v in p.votes.items() if c != "other"), reverse=True)
    best = [max(p.votes, key=p.votes.get) for p in parts]
    done: set[int] = set()

    def room(i: int, c: str) -> bool:
        p, need = parts[i], max(3, 0.2 * len(parts[i].dets))
        same = [q for j, q in enumerate(parts) if j in done and q.cls == c and len(_together(p, q)) >= need]
        if len(same) < CAPS[c]:
            return True
        crowd = sum(all(f in q.dets for q in same[:CAPS[c]]) for f in p.dets)    # really all there at once?
        return len(same) == CAPS[c] and crowd < need

    for _, i, c in options:                           # strongest evidence first
        if i in done or best[i] != c:
            continue
        if room(i, c):
            parts[i].cls = c
            done.add(i)
        elif c == "batter":                           # a third batter: is one of the three really the keeper?
            trio = [i] + [j for j in done if parts[j].cls == "batter" and _together(parts[i], parts[j])]
            k = max(trio, key=lambda j: parts[j].share("wicketkeeper"))
            if parts[k].share("wicketkeeper") >= 0.15:
                done.discard(k)
                if room(k, "wicketkeeper"):
                    parts[k].cls = "wicketkeeper"
                    done.add(k)
                    if k != i and room(i, "batter"):
                        parts[i].cls = "batter"
                        done.add(i)
                elif k != i:
                    done.add(k)
    # two batters are always on the pitch: look for a missing one when the view is wide
    for a in [p for p in parts if p.cls == "batter"]:
        need = 0.5 * len(a.dets)
        if any(q is not a and q.cls == "batter" and len(_together(a, q)) >= 0.3 * len(a.dets) for q in parts):
            continue
        if not any(q.cls in ("umpire", "bowler") and len(_together(a, q)) >= 0.3 * len(a.dets) for q in parts):
            continue
        cand = [q for i, q in enumerate(parts) if q.cls == "other" and q.share("batter") >= SECOND_BATTER
                and len(_together(a, q)) >= need and room(i, "batter")]
        if cand:
            def fit(q: _Part) -> float:               # batter votes, and standing at the other end
                gap = np.median([abs(q.dets[f].box[3] - a.dets[f].box[3]) / _height(a.dets[f]) for f in _together(a, q)])
                return q.votes["batter"] * (0.5 + min(1.0, float(gap)))
            max(cand, key=fit).cls = "batter"


def _foot(d: Detection) -> np.ndarray:
    return np.array([(d.box[0] + d.box[2]) / 2, d.box[3]])


def _height(d: Detection) -> float:
    return d.box[3] - d.box[1]


def _far_end(a: Detection, b: Detection) -> float:
    """+1 if a is clearly further from the camera than b, -1 if closer, in between when they are level."""
    return float(np.clip((b.box[3] - a.box[3]) / (0.25 * max(_height(a), _height(b))), -1, 1))


def _at(parts: list[_Part], cls: str, f: int) -> list[Detection]:
    return [p.dets[f] for p in parts if p.cls == cls and f in p.dets]


def _split_batters(parts: list[_Part], fps: float) -> dict[int, tuple[str, float]]:
    bat = [i for i, p in enumerate(parts) if p.cls == "batter"]
    if not bat:
        return {}
    alone, pair = np.zeros(len(bat)), {}              # > 0 means striker / means first-of-pair is the striker
    for x, i in enumerate(bat):
        for y in range(x + 1, len(bat)):
            a, b = parts[i], parts[bat[y]]
            frames = _together(a, b)
            if len(frames) < 3:
                continue
            view = ev = total = 0.0
            for f in frames:
                w = 0.5 ** ((f - frames[0]) / fps)    # the first second or so matters most
                da, db = a.dets[f], b.dets[f]
                far = _far_end(da, db)
                total += w
                ev += w * far
                lo, hi = sorted((_foot(da)[0], _foot(db)[0]))
                reach = max(_height(da), _height(db))
                for u in _at(parts, "umpire", f):     # the umpire in line with the pitch is at the bowler's end
                    if lo - reach < _foot(u)[0] < hi + reach:
                        near, away = max(da.box[3], db.box[3]), min(da.box[3], db.box[3])
                        view += w * np.sign(abs(u.box[3] - away) - abs(u.box[3] - near))
            if view < -0.2 * total:
                ev = -ev                              # camera behind the striker
            for f in frames:
                w = 0.5 ** ((f - frames[0]) / fps)
                pa, pb = _foot(a.dets[f]), _foot(b.dets[f])
                for k in _at(parts, "wicketkeeper", f):       # the keeper stands behind the striker
                    ev += 0.5 * w * np.sign(np.linalg.norm(pb - _foot(k)) - np.linalg.norm(pa - _foot(k)))
                for k in _at(parts, "bowler", f):             # the bowler starts at the non-striker's end
                    ev += 0.5 * w * np.sign(np.linalg.norm(pa - _foot(k)) - np.linalg.norm(pb - _foot(k)))
            pair[x, y] = (ev / total, len(frames))
        # a batter seen without the other one
        p, s = parts[i], []
        for f, d in p.dets.items():
            if any(f in parts[j].dets for j in bat if j != i):
                continue
            h = _height(d)
            for k in _at(parts, "wicketkeeper", f):
                s.append(1.0 if np.linalg.norm(_foot(d) - _foot(k)) < 4 * h else 0.0)
            for u in _at(parts, "umpire", f):
                if abs(_foot(d)[0] - _foot(u)[0]) < 2 * h and abs(d.box[3] - u.box[3]) < 0.5 * h:
                    s.append(-1.0)                    # level with the umpire: the bowler's end
        alone[x] = np.mean(s) * min(1.0, len(s) / fps) if s else 0.0

    def total_score(lab) -> float:
        s = float(np.dot(lab, alone)) + 1e-3 * sum(lab)                  # no evidence at all -> striker
        for (x, y), (e, n) in pair.items():
            s += e * n / fps * (lab[x] - lab[y]) / 2 - (5.0 * n / fps if lab[x] == lab[y] else 0.0)
        return s

    if len(bat) <= 12:
        lab = max(product((1, -1), repeat=len(bat)), key=total_score)
    else:                                             # very long shots: improve one label at a time
        lab, changed = [1] * len(bat), True
        while changed:
            changed = False
            for x in range(len(bat)):
                flip = lab[:x] + [-lab[x]] + lab[x + 1:]
                if total_score(flip) > total_score(lab) + 1e-9:
                    lab, changed = flip, True
    out = {}
    for x, i in enumerate(bat):
        e = [abs(v) for k, (v, _) in pair.items() if x in k] + [abs(alone[x])]
        out[i] = ("striker" if lab[x] > 0 else "non_striker", min(1.0, max(e)))
    return out


def assign_shot_roles(frames: list[list[Detection]], cuts: list[int], fps: float, min_part_s: float = 1.0):
    """Set `role` and `role_conf` on every detection. `cuts` are the first frames of new camera shots."""
    edges = [0, *cuts, len(frames)]
    for start, end in zip(edges, edges[1:]):
        tracks: dict[int, list[tuple[int, Detection]]] = {}
        for f in range(start, end):
            for d in frames[f]:
                tracks.setdefault(d.track_id, []).append((f, d))
        parts = [p for seq in tracks.values() for p in _split_track(seq, max(3, int(min_part_s * fps)))]
        _assign_classes(parts)
        ends = _split_batters(parts, fps)
        for i, p in enumerate(parts):
            role, sure = ends.get(i, (p.cls, 1.0))
            scale = p.share(p.cls) ** 0.5 * (0.5 + 0.5 * sure)
            for d in p.dets.values():
                d.role, d.role_conf = role, round(d.conf * scale, 3)
