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
MIN_SHARE = 0.15       # votes a class needs to be considered for a player at all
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
    """Choose the classes that together keep the most votes without putting too many of one on screen."""
    if not parts:
        return
    first = min(min(p.dets) for p in parts)
    seen = np.zeros((len(parts), max(max(p.dets) for p in parts) - first + 1))
    for i, p in enumerate(parts):
        seen[i, [f - first for f in p.dets]] = 1
    options = [[c for c in (*CAPS, "other") if c == "other" or p.share(c) >= MIN_SHARE] for p in parts]
    for p, opt in zip(parts, options):
        p.cls = max(opt, key=lambda c: p.votes.get(c, 0.0))
    count = {c: sum((seen[i] for i, p in enumerate(parts) if p.cls == c), np.zeros(seen.shape[1])) for c in CAPS}

    def gain(change: dict[int, str]) -> float:
        """Change in (votes kept - one per person over the limit per frame) if these parts change class."""
        g = sum(parts[i].votes.get(c, 0.0) - parts[i].votes.get(parts[i].cls, 0.0) for i, c in change.items())
        for k in {parts[i].cls for i in change} | set(change.values()):
            if k == "other":
                continue
            new = count[k] + sum(seen[i] * ((c == k) - (parts[i].cls == k)) for i, c in change.items())
            g += np.maximum(count[k] - CAPS[k], 0).sum() - np.maximum(new - CAPS[k], 0).sum()
        return g

    n = len(parts)
    near = [(i, j) for i in range(n) for j in range(i + 1, n) if (seen[i] * seen[j]).any()]
    for _ in range(50):
        moves = [{i: c} for i in range(n) for c in options[i] if c != parts[i].cls]
        moves += [{i: c, j: e} for i, j in near for c in options[i] for e in options[j]
                  if c != parts[i].cls and e != parts[j].cls]
        best = max(moves, key=gain, default=None)
        if best is None or gain(best) <= 1e-6:
            break
        for i, c in best.items():
            if parts[i].cls != "other":
                count[parts[i].cls] = count[parts[i].cls] - seen[i]
            if c != "other":
                count[c] = count[c] + seen[i]
            parts[i].cls = c

    def room(i: int, c: str) -> bool:
        return (count[c] * seen[i] >= CAPS[c]).sum() < 0.2 * seen[i].sum()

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
            new = max(cand, key=fit)
            new.cls = "batter"
            count["batter"] = count["batter"] + seen[next(i for i, q in enumerate(parts) if q is new)]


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
            view = run_up = ev = total = 0.0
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
                for u in _at(parts, "bowler", f):     # so is the bowler, at least until the ball is bowled
                    near, away = max(da.box[3], db.box[3]), min(da.box[3], db.box[3])
                    run_up += w * np.sign(abs(u.box[3] - away) - abs(u.box[3] - near))
            if view < -0.2 * total or (abs(view) <= 0.2 * total and run_up < -0.4 * total):
                ev = -ev                              # camera behind the striker
            for f in frames:
                w = 0.5 ** ((f - frames[0]) / fps)
                pa, pb = _foot(a.dets[f]), _foot(b.dets[f])
                for k in _at(parts, "wicketkeeper", f):       # the keeper stands behind the striker
                    ev += 0.5 * w * np.sign(np.linalg.norm(pb - _foot(k)) - np.linalg.norm(pa - _foot(k)))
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


def _keeper_at_wrong_end(parts: list[_Part], ends: dict[int, tuple[str, float]]):
    """The keeper stands behind the striker, so a "keeper" at the non-striker's end is the umpire."""
    strikers = [parts[i] for i, (r, _) in ends.items() if r == "striker"]
    others = [parts[i] for i, (r, _) in ends.items() if r == "non_striker"]
    for k in parts:
        if k.cls != "wicketkeeper" or k.share("umpire") < 0.1:
            continue
        wrong = []
        for a, b in product(strikers, others):
            for f in k.dets.keys() & a.dets.keys() & b.dets.keys():
                y = k.dets[f].box[3]
                wrong.append(abs(y - b.dets[f].box[3]) < abs(y - a.dets[f].box[3]))
        umpires = sum(bool(_at(parts, "umpire", f)) for f in k.dets)
        if len(wrong) >= 0.5 * len(k.dets) and np.mean(wrong) > 0.8 and umpires < 0.2 * len(k.dets):
            k.cls = "umpire"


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
        _keeper_at_wrong_end(parts, ends)
        for i, p in enumerate(parts):
            role, sure = ends.get(i, (p.cls, 1.0))
            scale = p.share(p.cls) ** 0.5 * (0.5 + 0.5 * sure)
            for d in p.dets.values():
                d.role, d.role_conf = role, round(d.conf * scale, 3)
