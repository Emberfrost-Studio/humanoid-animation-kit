"""The body as rigid parts, for writing motion in plain numbers. Needs only numpy.

KIT SPACE (everything you author): centimetres, X = the character's LEFT, Y = up, Z = forward, floor at Y = 0.
Every rig is scaled so that its thigh + shin measure REF_LEG cm. So 85 cm or 160 cm always means the same height on the body, whatever
the real rig measures; blender/bake.py scales back. Angles are degrees: +yaw turns left, +pitch leans forward (points down), +roll leans right.

A Rig is read from the .json that blender/read_rig.py writes. A Pose holds one world rotation (since the rest pose) and one pivot per part."""
import json
import math
from pathlib import Path

import numpy as np

REF_LEG = 80.6
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def rx(d):
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(d):
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(d):
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def turn(yaw, pitch=0., roll=0.):
    return ry(yaw) @ rx(pitch) @ rz(roll)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def about(axis, d):
    """Rotation by d degrees about an axis."""
    x, y, z = unit(axis)
    c, s = math.cos(math.radians(d)), math.sin(math.radians(d))
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * k + (1 - c) * k @ k


def frame(a, b):
    """Orthonormal frame: first axis along a, second in the plane of a and b."""
    a = unit(a)
    b = np.asarray(b, float)
    b = unit(b - a * a.dot(b))
    return np.column_stack((a, b, np.cross(a, b)))


def quaternion(R):
    """wxyz of a rotation matrix. (Branching at w > .5 matters: near half a turn the short formula divides by almost nothing and single frames flicker.)"""
    w = math.sqrt(max(0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > .5:
        return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(0, 1 + R[i, i] - R[j, j] - R[k, k])) * 2
    q = np.zeros(4)
    q[0], q[1 + i], q[1 + j], q[1 + k] = (R[k, j] - R[j, k]) / s, s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    return q


def matrix(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def between(A, B, k):
    """The rotation a part k of the way from A to B (slerp)."""
    a, b = quaternion(A), quaternion(B)
    b = -b if a.dot(b) < 0 else b
    w = math.acos(min(1, a.dot(b)))
    return A if w < 1e-6 else matrix(math.sin((1 - k) * w) * a + math.sin(k * w) * b)


class Rig:
    """Rest measures of one character. Part names: pelvis, spine_1..n (the last carries the shoulders and is also called rig.chest), neck_1..m, head and,
    with _l / _r: clavicle, upperarm, forearm, hand, thigh, calf, foot, toe; finger joints thumb_1_l ... pinky_3_r.
    The pelvis's pivot is the MIDDLE OF THE TWO HIP JOINTS, not the pelvis bone, so hip heights mean the same on every rig."""

    def __init__(self, path):
        d = json.loads(Path(path).read_text())
        self.path, self.name, self.scale = str(path), d["name"], d["scale"]            # scale: kit cm per metre of the real rig
        J = self.J = {n: np.array(p, float) for n, p in d["joints"].items()}
        self.spine = sorted((n for n in J if n.startswith("spine_")), key=lambda n: int(n[6:]))
        self.necks = sorted((n for n in J if n.startswith("neck_")), key=lambda n: int(n[5:]))
        self.chest = self.spine[-1]
        self.pivot = {"pelvis": (J["thigh_l"] + J["thigh_r"]) / 2, **{n: p for n, p in J.items() if n != "pelvis" and "tip" not in n and not n.startswith("heel") and n[:-4] not in FINGERS}}
        up = {}
        chain = ["pelvis", *self.spine, *self.necks, "head"]
        up |= dict(zip(chain[1:], chain))
        for s in "lr":
            up |= {f"clavicle_{s}": self.chest, f"upperarm_{s}": f"clavicle_{s}", f"forearm_{s}": f"upperarm_{s}", f"hand_{s}": f"forearm_{s}",
                   f"thigh_{s}": "pelvis", f"calf_{s}": f"thigh_{s}", f"foot_{s}": f"calf_{s}", f"toe_{s}": f"foot_{s}"}
        self.parent = {"pelvis": None, **up}
        P = self.pivot
        dist = lambda a, b: float(np.linalg.norm(P[a] - P[b]))
        self.thigh, self.calf = dist("thigh_l", "calf_l"), dist("calf_l", "foot_l")
        self.upper, self.fore = dist("upperarm_l", "forearm_l"), dist("forearm_l", "hand_l")
        # the foot: ankle height over a flat sole, ball and heel seen from the ankle along the foot, the toe tip's length ahead of the ball
        way = (P["toe_l"] - P["foot_l"]) * [1, 0, 1]
        self.sole, self.out0 = float(P["foot_l"][1]), math.degrees(math.atan2(way[0], way[2]))
        self.ball = np.array([0, P["toe_l"][1] - self.sole, np.linalg.norm(way)])
        self.toe_length = float(np.linalg.norm((J["toe_tip_l"] - P["toe_l"]) * [1, 0, 1]))
        self.heel = np.array([0, -self.sole, -float(np.linalg.norm((J["heel_l"] - P["foot_l"]) * [1, 0, 1]))])
        self.hinge = {}
        for s in "lr":
            self.hinge[f"arm_{s}"] = self._hinge(f"upperarm_{s}", f"forearm_{s}", f"hand_{s}", [0, 0, -1])
            self.hinge[f"leg_{s}"] = self._hinge(f"thigh_{s}", f"calf_{s}", f"foot_{s}", [0, 0, 1])
        self.hand = {s: Hand(self, s) for s in "lr"}
        self.shoulders = (P["upperarm_l"] + P["upperarm_r"]) / 2
        self.F0 = {b: self._anatomy(b) for b in P}

    def _hinge(self, a, b, c, bulge):
        """The axis the middle joint turns about in the rest pose. A limb that is straight at rest (T-pose) has none: then `bulge` says which way knee or elbow points."""
        a, b, c = (self.pivot[n] for n in (a, b, c))
        n = np.cross(unit(b - a), unit(c - b))
        if np.linalg.norm(n) < math.sin(math.radians(4)):
            m = b + 5 * np.array(bulge, float)
            n = np.cross(m - a, c - m)
        return unit(n)

    def _anatomy(self, b):
        """Axes with the same meaning on every rig: along the limb and its hinge; fingers, thumb side, palm; the way a foot points. They carry a clip from one rig to another."""
        P, s = self.pivot, b[-1]
        if b.startswith(("upperarm", "forearm")):
            nxt = {"u": f"forearm_{s}", "f": f"hand_{s}"}[b[0]]
            return frame(P[nxt] - P[b], self.hinge[f"arm_{s}"])
        if b.startswith(("thigh", "calf")):
            nxt = {"t": f"calf_{s}", "c": f"foot_{s}"}[b[0]]
            return frame(P[nxt] - P[b], self.hinge[f"leg_{s}"])
        if b.startswith("hand"):
            return frame(self.hand[s].fingers, self.hand[s].thumb)
        if b.startswith(("foot", "toe")):
            return frame([0, 1., 0], (P[f"toe_{s}"] - P[f"foot_{s}"]) * [1, 0, 1])
        return np.eye(3)


class Hand:
    """A hand's own axes in the rest pose: fingers (where straight fingers point), thumb (the thumb's side = the way a gripped bar runs) and palm (the way the palm looks).
    own: these three as columns; points and directions "in the hand's own axes" are (along the fingers, toward the thumb's side, out of the palm)."""

    def __init__(self, rig, s):
        J, wrist = rig.J, rig.pivot[f"hand_{s}"]
        self.s, self.rig = s, rig
        if f"middle_1_{s}" in J and f"index_1_{s}" in J and f"pinky_1_{s}" in J:
            self.fingers = unit(J[f"middle_1_{s}"] - wrist)
            across = J[f"index_1_{s}"] - J[f"pinky_1_{s}"]
        else:                                                                    # no fingers: a relaxed hand, thumb ahead
            self.fingers, across = unit(wrist - rig.pivot[f"forearm_{s}"]), np.array([0, 0, 1.])
        self.thumb = unit(across - self.fingers * across.dot(self.fingers))
        self.palm = np.cross(self.fingers, self.thumb) * (1 if s == "l" else -1)
        self.own = np.column_stack([self.fingers, self.thumb, self.palm])
        self.length = float(np.linalg.norm(J.get(f"middle_1_{s}", wrist + self.fingers * 9.5) - wrist))
        self.fist = np.array([.82, -.04, .30]) * self.length * 1.03               # the middle of a closed fist from the wrist, own axes; move it with the grip you fit

    def turned(self, fingers, thumb):
        """The hand's rotation that points its thumb side along `thumb`, and its fingers as near as it can to `fingers`."""
        return frame(thumb, fingers) @ frame(self.thumb, self.fingers).T


class Pose:
    """One frame: {part: rotation since rest}, {part: pivot}. fingers: {joint: the way the bone points, in the hand's own axes} (hands.py makes them)."""

    def __init__(self, rig):
        self.rig, self.R, self.at, self.fingers, self.slant = rig, {}, {}, {}, {}

    def at_point(self, part, p0):
        """Where a rest-pose position fixed to a part is now."""
        return self.at[part] + self.R[part] @ (np.asarray(p0, float) - self.rig.pivot[part])

    def place(self, part, R, at=None):
        self.R[part] = R
        self.at[part] = np.asarray(at, float) if at is not None else self.at_point(self.rig.parent[part], self.rig.pivot[part])

    def two_bone(self, limb, s, target, pole, reach=.998):
        """Two-bone IK. limb: "arm" or "leg"; target: where wrist or ankle goes; pole: the way elbow or knee points. Returns the bend, degrees."""
        upper, lower, end = (f"{n}_{s}" for n in (("upperarm", "forearm", "hand") if limb == "arm" else ("thigh", "calf", "foot")))
        P = self.rig.pivot
        a, c = self.at_point(self.rig.parent[upper], P[upper]), np.asarray(target, float)
        la, lb = np.linalg.norm(P[lower] - P[upper]), np.linalg.norm(P[end] - P[lower])
        d = np.linalg.norm(c - a)
        far, near = (la + lb) * reach, abs(la - lb) + 1.
        if d > far or d < near:
            k = np.clip(d, near, far) / max(d, 1e-9)
            c, d = a + (c - a) * k, d * k
        along = (c - a) / d
        side = unit(np.asarray(pole, float) - along * along.dot(pole))
        x = (d * d + la * la - lb * lb) / (2 * d)
        mid = a + along * x + side * math.sqrt(max(la * la - x * x, 1e-9))
        n0, n = self.rig.hinge[f"{limb}_{s}"], np.cross(mid - a, c - mid)
        self.R[upper] = frame(mid - a, n) @ frame(P[lower] - P[upper], n0).T
        self.R[lower] = frame(c - mid, n) @ frame(P[end] - P[lower], n0).T
        self.at[upper], self.at[lower], self.at[end] = a, mid, c
        return math.degrees(math.acos(np.clip(unit(mid - a).dot(unit(c - mid)), -1, 1)))

    def trunk(self, chest, head, shrug=((0, 0), (0, 0)), share=.45):
        """Chest and head as world rotations; spine and neck bones share the difference. shrug: ((up, forward) left, right) of the collar bones, degrees."""
        sp, nk, base = self.rig.spine, self.rig.necks, self.R["pelvis"]
        for i, b in enumerate(sp):
            self.place(b, between(base, chest, (i + 1) / len(sp) if len(sp) != 2 else (share, 1)[i]))
        for i, b in enumerate(nk):
            self.place(b, between(chest, head, .42 if len(nk) == 1 else (i + 1) / (len(nk) + 1)))
        self.place("head", head)
        for (up, ahead), s, g in zip(shrug, "lr", (1, -1)):
            self.place(f"clavicle_{s}", chest @ rz(g * up) @ ry(-g * ahead))
            self.at[f"upperarm_{s}"] = self.at_point(f"clavicle_{s}", self.rig.pivot[f"upperarm_{s}"])

    def arm(self, s, wrist, pole, hand):
        """Arm to a wrist position with the hand turned `hand` (world, since rest). Returns the elbow's bend."""
        bend = self.two_bone("arm", s, wrist, pole)
        self.R[f"hand_{s}"] = hand
        return bend

    def leg(self, s, ankle, foot, toe, knee):
        bend = self.two_bone("leg", s, ankle, knee)
        self.R[f"foot_{s}"] = foot
        self.place(f"toe_{s}", toe)
        return bend

    def own(self, s):
        """The hand's fingers, thumb side and palm in the world, as columns."""
        return self.R[f"hand_{s}"] @ self.rig.hand[s].own


def standing(rig, at=(0, 0, 0), yaw=0.):
    """The rest pose as a Pose, moved and turned."""
    p = Pose(rig)
    p.place("pelvis", ry(yaw), rig.pivot["pelvis"] + np.asarray(at, float))
    for b in rig.parent:
        if b != "pelvis":
            p.place(b, ry(yaw))
    return p
