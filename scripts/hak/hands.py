"""Fingers. A finger set is {joint: the way that bone points, in the hand's own axes (along straight fingers, thumb side, out of the palm)}, so it fits every rig.
SETS are starting points on an average hand: fit a grip to the real handle and the real hand mesh with blender/grip_check.py."""
import math

import numpy as np

from .curves import smooth

LONG = ("index", "middle", "ring", "pinky")


def bent(s, curls, thumb=((.62, .62, .48), (.80, .42, .42), (.90, .25, .35))):
    """curls: four rows (knuckle, middle joint, tip joint), index to pinky: degrees each joint bends toward the palm, 0 = straight. thumb: the way its three bones point."""
    out = {}
    for f, three in zip(LONG, curls):
        for i, a in enumerate(np.cumsum(three), 1):
            out[f"{f}_{i}_{s}"] = np.array([math.cos(math.radians(a)), 0, math.sin(math.radians(a))])
    for i, way in enumerate(thumb, 1):
        out[f"thumb_{i}_{s}"] = np.array(way, float) / np.linalg.norm(way)
    return out


HOLD = (5.0, 4.0, 4.6, 6.2)                                                # a sword's handle, measured with grip_check.py: it lies in the palm, thumb and fingers round it


def grip(s, wide=3.2):
    """A fist round a bar `wide` cm thick (kit space) that runs along the thumb's side. wide may be four numbers, index to pinky: a handle that lies aslant is not equally far from every
    finger, so tune each until grip_check.py is content."""
    rows = []
    for w, more in zip(np.broadcast_to(np.asarray(wide, float), 4), (-6, 0, 4, 8)):
        k = np.clip((w - 2.0) / 3.5, 0, 1.6)                               # a thin bar closes the hand further
        rows.append((74 - 16 * k + more, 92 - 26 * k + min(more, 0), 52 - 18 * k + min(more, 0)))
    return bent(s, rows, ((.42, .40, .81), (.62, -.28, .73), (.40, -.72, .56)))


SETS = {
    "relaxed": lambda s: bent(s, [(16, 24, 12), (22, 30, 16), (28, 34, 18), (34, 36, 18)], ((.78, .33, .53), (.93, .10, .36), (.95, -.08, .30))),      # the thumb lies beside the index finger; standing off it, the hand looks like a claw
    "open": lambda s: bent(s, [(2, 5, 3), (3, 6, 3), (4, 7, 4), (5, 8, 4)], ((.50, .80, .33), (.62, .74, .25), (.70, .68, .20))),
    "flat": lambda s: bent(s, [(4, 4, 2)] * 4, ((.72, .62, .30), (.88, .42, .22), (.94, .28, .18))),
    "grip": grip,
    "fist": lambda s: grip(s, 1.),
    "claw": lambda s: bent(s, [(8, 48, 30), (10, 50, 32), (12, 52, 32), (14, 52, 32)], ((.45, .62, .64), (.62, .40, .67), (.72, .10, .69))),
    "point": lambda s: bent(s, [(4, 6, 4), (72, 88, 48), (76, 90, 48), (80, 90, 48)], ((.42, .40, .81), (.62, -.28, .73), (.40, -.72, .56))),
}


def fingers(poses, t, s, *marks):
    """Puts finger sets on the poses. marks: (second it starts to change, set name or dict, seconds it takes). The first mark holds from the start.
    Give a hand .15-.25 s to open or close, begin opening before it arrives, and never switch in one frame."""
    pick = lambda m: SETS[m](s) if isinstance(m, str) else m
    rows = {b: np.tile(v, (len(poses), 1)) for b, v in pick(marks[0][1]).items()}
    for at, m, lasts in marks[1:]:
        k = smooth((np.asarray(t) - at) / lasts)[:, None]
        for b, v in pick(m).items():
            now = rows[b] * (1 - k) + v * k
            rows[b] = now / np.maximum(np.linalg.norm(now, axis=1, keepdims=True), 1e-9)
    for i, p in enumerate(poses):
        p.fingers |= {b: v[i] for b, v in rows.items()}
