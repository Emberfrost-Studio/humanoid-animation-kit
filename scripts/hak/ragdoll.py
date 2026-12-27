"""A body that is thrown about: the parts as rigid bodies on joints, with muscles that pull toward a shape but only so hard. A limp doll looks dead and a keyed fall looks placed;
this lies between. Position based dynamics in small steps (Mueller et al. 2020, "Detailed Rigid Body Simulation with Extended Position Based Dynamics"): stable at any stiffness.

    doll = Ragdoll(rig)
    doll.start(poses[i], poses[i - 1], 1 / RATE)                       # takes over a performance with its speed
    for k, now in enumerate(t):
        doll.hold("chest", rest_point, where_the_fist_is[k])           # as long as somebody has him; doll.let_go() ends it
        out.append(doll.run(1 / RATE, shape(rig, ...), tone))          # a Pose a sample

Poses in and out are body.Pose (kit cm); inside: metres, kilograms, seconds."""
import math

import numpy as np

from .arms import norm
from .body import Pose, about, quaternion, turn
from .curves import smooth

SMALL = 1 / 960                                                # seconds a step
# kilograms (an 80 kg man in light armour: scale to taste), the radius of the capsule in cm
MASS = {"pelvis": (15, 12), "spine": (13, 12), "chest": (24, 14), "neck": (2, 6), "head": (6, 10), "upperarm": (3, 5), "forearm": (2, 4.2), "hand": (.9, 3), "thigh": (10, 8), "calf": (4.6, 5.5), "foot": (1.6, 4)}
# how far a joint gives, degrees from the rest pose about X (over 0: forward), Y, Z; a spine or neck of several bones shares it
BOX = {"spine": ((-24, 48), (-26, 26), (-26, 26)), "neck": ((-44, 44), (-58, 58), (-38, 38)), "foot": ((-20, 45), (-14, 14), (-14, 14))}
BEND = {"calf": 138, "forearm": 142}                           # hinges: from straight to this
CONE = {"upperarm": ((.62, -.15, .77), 102), "thigh": ((.12, -.72, .69), 64)}      # the limb points somewhere within so many degrees of this way (left side; in its parent's axes)
MUSCLE = {"spine": (420, 190), "neck": (90, 38), "upperarm": (75, 75), "forearm": (45, 55), "hand": (9, 9), "thigh": (190, 170), "calf": (110, 130), "foot": (34, 45)}      # Nm a radian, most Nm
STIFF, GROUND, DEAD = 4000, 2e5, 1.3                           # a joint's stop, Nm a radian; the floor, N a metre; how dead the blow is
BACK = np.array([1, -1, -1, -1.])


def mul(a, b):
    w, x, y, z = a.T
    p, q, r, s = b.T
    return np.column_stack([w * p - x * q - y * r - z * s, w * q + x * p + y * s - z * r, w * r - x * s + y * p + z * q, w * s + x * r - y * q + z * p])


def mats(q):
    w, x, y, z = q.T
    m = np.empty((len(q), 3, 3))
    m[:, 0, 0], m[:, 0, 1], m[:, 0, 2] = 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)
    m[:, 1, 0], m[:, 1, 1], m[:, 1, 2] = 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)
    m[:, 2, 0], m[:, 2, 1], m[:, 2, 2] = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    return m


def vector(q):
    """Quaternions -> axis times angle."""
    q = q * np.where(q[:, :1] < 0, -1, 1)
    s = np.linalg.norm(q[:, 1:], axis=1)
    return q[:, 1:] * np.where(s > 1e-9, 2 * np.arctan2(s, q[:, 0]) / np.maximum(s, 1e-12), 2)[:, None]


def cross(a, b):
    return np.column_stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]])


def skew(v):
    m = np.zeros((len(v), 3, 3))
    m[:, 0, 1], m[:, 0, 2], m[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    return m - m.transpose(0, 2, 1)


def rot(R, v):
    return (R @ v[..., None])[..., 0]


def nearest(a, b, c, d):
    """The points of segments a-b and c-d (rows) that lie nearest to each other."""
    u, v, w = b - a, d - c, a - c
    A, B, C, D, E = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1), (u * w).sum(1), (v * w).sum(1)
    s = np.clip((B * E - C * D) / np.maximum(A * C - B * B, 1e-9), 0, 1)
    k = np.clip((B * s + E) / np.maximum(C, 1e-9), 0, 1)
    s = np.clip((B * k - D) / np.maximum(A, 1e-9), 0, 1)
    return a + u * s[:, None], c + v * k[:, None]


def shape(rig, chest=(0, 0, 0), head=(0, 0, 0), arms={}, legs={}):
    """A body shape for the muscles to pull toward. chest, head: (yaw, pitch, roll). arms, legs: {"l": (way of the upper bone, way of the lower bone)}: directions (left, up, ahead).
    Everything is seen from the hips; what is left out hangs."""
    p = Pose(rig)
    p.place("pelvis", np.eye(3), rig.pivot["pelvis"])
    p.trunk(turn(*chest), turn(*head))
    for s, g in (("l", 1), ("r", -1)):
        u, f = (norm(np.array(v, float)) for v in legs.get(s, ((.05 * g, -1, .12), (0, -1, -.1))))
        hip = p.at_point("pelvis", rig.pivot[f"thigh_{s}"])
        p.two_bone("leg", s, hip + u * rig.thigh + f * rig.calf, u + [0, 0, .02])
        p.R[f"foot_{s}"] = p.R[f"calf_{s}"] @ about([1, 0, 0], 20)
        p.place(f"toe_{s}", p.R[f"foot_{s}"])
        u, f = (norm(np.array(v, float)) for v in arms.get(s, ((.2 * g, -1, 0), (.1 * g, -1, .25))))
        p.two_bone("arm", s, p.at[f"upperarm_{s}"] + u * rig.upper + f * rig.fore, u - [0, 0, .02])
        p.R[f"hand_{s}"] = p.R[f"forearm_{s}"]
    return p


class Ragdoll:
    def __init__(self, rig, mass=80, walls=(), friction=.6, girth=1.):
        """walls: ((normal), distance along it in cm), ...; the floor is always there. girth: how thick he is."""
        self.rig, P, J = rig, rig.pivot, rig.J
        n_sp, n_nk = len(rig.spine) - 1, len(rig.necks) + 1
        part, up, share = {}, {}, {}
        m, r = MASS["pelvis"]
        half = np.array([abs(P["thigh_l"][0] - P["thigh_r"][0]) / 2, 0, 0])
        part["pelvis"] = (m, P["pelvis"] + half + [0, 3, 0], P["pelvis"] - half + [0, 3, 0], r)
        for i, b in enumerate(rig.spine):
            up[b] = rig.spine[i - 1] if i else "pelvis"
            share[b] = ("spine", len(rig.spine))
            if b == rig.chest:
                part[b] = (MASS["chest"][0] + (0 if n_sp else MASS["spine"][0]), P[b] + [0, 4, 1], rig.shoulders - [0, 6, 0], MASS["chest"][1])
            else:
                mid = (P[b] + P[rig.spine[i + 1]]) / 2
                part[b] = (MASS["spine"][0] / n_sp, mid + [5, 0, 1], mid - [5, 0, -1], MASS["spine"][1])
        line = [*rig.necks, "head"]
        for i, b in enumerate(line):
            up[b], share[b] = line[i - 1] if i else rig.chest, ("neck", n_nk)
            tall = J["head_tip"] - P["head"]
            part[b] = (MASS["head"][0], P["head"] + .35 * tall, P["head"] + .6 * tall, MASS["head"][1]) if b == "head" else (MASS["neck"][0] / len(rig.necks), P[b], P[line[i + 1]] - [0, 1, 0], MASS["neck"][1])
        for s in "lr":
            ends = {"upperarm": ("forearm", rig.chest), "forearm": ("hand", "upperarm"), "thigh": ("calf", "pelvis"), "calf": ("foot", "thigh")}
            for b, (end, above) in ends.items():
                part[f"{b}_{s}"] = (MASS[b][0], P[f"{b}_{s}"], P[f"{end}_{s}"], MASS[b][1])
                up[f"{b}_{s}"] = above if above in (rig.chest, "pelvis") else f"{above}_{s}"
            h = rig.hand[s]
            part[f"hand_{s}"], up[f"hand_{s}"] = (MASS["hand"][0], P[f"hand_{s}"] + h.fingers * 3, P[f"hand_{s}"] + h.fingers * h.length * 1.5, MASS["hand"][1]), f"forearm_{s}"
            along = norm((P[f"toe_{s}"] - P[f"foot_{s}"]) * [1, 0, 1])
            low = P[f"foot_{s}"] * [1, 0, 1] + [0, MASS["foot"][1], 0]
            part[f"foot_{s}"], up[f"foot_{s}"] = (MASS["foot"][0], low + along * (rig.heel[2] + 1), low + along * (rig.ball[2] + rig.toe_length - 1), MASS["foot"][1]), f"calf_{s}"
        for b in part:
            share.setdefault(b, (b[:-2] if b[-2:] in ("_l", "_r") else b, 1))
        scale = mass / sum(v[0] for v in part.values())
        self.part, self.up, self.share, self.names = part, up, share, list(part)
        self.i = {n: i for i, n in enumerate(self.names)}
        spec = [(k * scale, np.array(a) / 100, np.array(b) / 100, r * girth / 100) for k, a, b, r in part.values()]
        self.com, self.w, inertia = np.array([(a + b) / 2 for _, a, b, _ in spec]), np.array([1 / k for k, *_ in spec]), []
        for k, a, b, r in spec:
            L, u = np.linalg.norm(b - a) + 1.33 * r, (b - a) / max(np.linalg.norm(b - a), 1e-9)
            wide = (3 * r * r + L * L) * k / 12
            inertia.append(wide * np.eye(3) + (max(k * r * r / 2, .5 * wide) - wide) * np.outer(u, u))      # a thin limb would spin round its own length at every knock
        self.J, self.g, self.mu = np.linalg.inv(np.array(inertia)), np.array([0, -9.81, 0]), friction
        self.planes = (((0, 1, 0), 0), *((n, d / 100) for n, d in walls))
        spots = [(i, q - self.com[i], r) for i, (_, a, b, r) in enumerate(spec) for q in (a, b)]
        self.spot = np.array([s[0] for s in spots]), np.array([s[1] for s in spots]), np.array([s[2] for s in spots])
        # limbs that must not go through each other: how near their middle lines may come, cm
        trunk = [b for b in ("pelvis", rig.chest) if b in part]
        near = {"thigh_l": {"thigh_r": 13}, "calf_l": {"calf_r": 11, "foot_r": 9, "thigh_r": 12}, "foot_l": {"foot_r": 8, "calf_r": 9}, "calf_r": {"thigh_l": 12}}
        near |= {f"forearm_{s}": {**{b: 16 for b in trunk}, "thigh_l": 11, "thigh_r": 11, "head": 14} for s in "lr"} | {f"hand_{s}": {**{b: 15 for b in trunk}, "thigh_l": 10, "thigh_r": 10, "head": 13} for s in "lr"}
        lines = np.array([(a, b) for _, a, b, _ in spec])
        self.lean = [(self.i[n], lines[self.i[n]], np.array([self.i[k] for k in ks]), lines[[self.i[k] for k in ks]], np.array(list(ks.values())) * girth / 100) for n, ks in near.items()]
        self.thick, self.outside = np.array([r for *_, r in spec]), None
        self.lines = lines
        self.pulls, self.collar, self.sets = {}, {s: np.eye(3) for s in "lr"}, []
        left = list(up)
        while left:                                                    # joints that share no body are solved together
            used, now = set(), []
            for n in left:
                if not used & {n, up[n]}:
                    used |= {n, up[n]}
                    now.append(n)
            self.sets.append(self._set(now))
            left = [n for n in left if n not in now]

    def _set(self, names):
        rig, P = self.rig, self.rig.pivot
        d = dict(names=names, a=np.array([self.i[self.up[n]] for n in names]), b=np.array([self.i[n] for n in names]))
        d["ra"], d["rb"] = (np.array([P[n] / 100 for n in names]) - self.com[d[k]] for k in "ab")
        frames, lo, hi, axis, cone, wide, k, most = [], [], [], [], [], [], [], []
        for n in names:
            (kind, many), F, box, c, s = self.share[n], np.eye(3), ((-1e3, 1e3),) * 3, None, n[-1]
            if kind in BEND:
                h = rig.hinge[("arm_" if kind == "forearm" else "leg_") + s]
                u, f = norm(P[n] - P[self.up[n]]), norm(P[{"calf": "foot_", "forearm": "hand_"}[kind] + s] - P[n])
                bent = math.degrees(math.acos(np.clip(u @ f, -1, 1)))         # the bend the rest pose already has
                y = norm(np.cross([0, .1, 1.], h))
                F, box = np.column_stack([h, y, np.cross(h, y)]), ((2 - bent, BEND[kind] - bent), (0, 0) if kind == "calf" else (0, 0), (0, 0))
            elif kind == "hand":                                              # to the palm and back, the forearm's roll, sideways
                h = rig.hand[s]
                F, box = np.column_stack([h.thumb, h.fingers, np.cross(h.thumb, h.fingers)]), ((-62, 62), (-80, 80), (-24, 24))
            elif kind in BOX:
                box = tuple((a / many, b / many) for a, b in BOX[kind])
            else:
                c = (norm(np.array(CONE[kind][0]) * [1 if s == "l" else -1, 1, 1]), CONE[kind][1])
            u = self.part[n][2] - self.part[n][1]
            frames.append(F), lo.append([b[0] for b in box]), hi.append([b[1] for b in box]), axis.append(norm(np.array(u, float)))
            cone.append(c[0] if c else [0, 1, 0]), wide.append(math.radians(c[1]) if c else 9)
            k.append(MUSCLE[kind][0] * many), most.append(MUSCLE[kind][1])
        return d | dict(F=np.array(frames), lo=np.radians(np.array(lo, float)), hi=np.radians(np.array(hi, float)), axis=np.array(axis), cone=np.array(cone, float), wide=np.array(wide), k=np.array(k, float), most=np.array(most, float))

    # ---- in and out
    def start(self, pose, before=None, seconds=1 / 120):
        """Takes over from a performance: the pose, and the one `seconds` earlier for the speed."""
        before = before or pose
        self.collar = {s: pose.R[self.rig.chest].T @ pose.R[f"clavicle_{s}"] for s in "lr"}
        for d in self.sets:                                            # the shoulder joint sits where the collar bone holds it now
            for j, n in enumerate(d["names"]):
                if n.startswith("upperarm"):
                    c = self.rig.pivot[f"clavicle_{n[-1]}"]
                    d["ra"][j] = (c + self.collar[n[-1]] @ (self.rig.pivot[n] - c)) / 100 - self.com[self.i[self.rig.chest]]
        x, q, v, spin = [], [], [], []
        for i, n in enumerate(self.names):
            now, was = (p.at_point(n, self.com[i] * 100) / 100 for p in (pose, before))
            a, b = quaternion(pose.R[n]), quaternion(before.R[n])
            x.append(now), q.append(a), v.append((now - was) / seconds), spin.append(vector(mul(a[None], (b * BACK)[None]))[0] / seconds)
        self.x, self.q, self.v, self.spin = (np.array(k, float) for k in (x, q, v, spin))
        self.first = pose

    def pose(self):
        p, R, P = Pose(self.rig), mats(self.q), self.rig.pivot
        for i, n in enumerate(self.names):
            p.R[n], p.at[n] = R[i], self.x[i] * 100 + R[i] @ (P[n] - self.com[i] * 100)
        for s in "lr":
            p.place(f"clavicle_{s}", p.R[self.rig.chest] @ self.collar[s])
            p.place(f"toe_{s}", p.R[f"foot_{s}"])
        p.fingers = dict(self.first.fingers)
        return p

    def goals(self, p):
        """{joint: its quaternion within its parent} of a Pose."""
        return {n: quaternion(p.R[self.up[n]].T @ p.R[n]) for n in self.up}

    def hold(self, part, rest_point, to, stiff=2.5e4, most=2500, name=None):
        """Something holds this point of him (rest pose, kit cm) at `to` (kit cm), as a spring of `stiff` N/m and at most `most` N. 80 kg hang at 785 N: two hands share that."""
        n = self.rig.chest if part == "chest" else part
        self.pulls[name or part] = (self.i[n], np.asarray(rest_point, float) / 100 - self.com[self.i[n]], np.asarray(to, float) / 100, stiff, most)

    def let_go(self):
        self.pulls = {}

    def beside(self, lines):
        """What else is there right now and may not be gone through: another person's limbs, a table's edge. lines: ((a, b, thickness), ...), kit cm. Call it every sample; () ends it."""
        self.outside = (np.array([l[:2] for l in lines], float) / 100, np.array([l[2] for l in lines], float) / 100) if len(lines) else None

    def run(self, seconds, goal, tone=1.):
        """Goes on for `seconds` and returns the Pose. goal: a Pose (shape()) or what shapes() gives. tone: how hard the muscles work, a number or {"legs" / "arms" / "trunk" / "neck": number}: 1 awake, .3 dazed, .1 out cold."""
        if not isinstance(tone, dict):
            tone = dict.fromkeys(("legs", "arms", "trunk", "neck"), tone)
        group = {"thigh": "legs", "calf": "legs", "foot": "legs", "upperarm": "arms", "forearm": "arms", "hand": "arms", "spine": "trunk", "neck": "neck"}
        work, want = {n: tone.get(group[self.share[n][0]], 1.) for n in self.up}, goal if isinstance(goal, dict) else self.goals(goal)
        for _ in range(max(1, round(seconds / SMALL))):
            self.step(SMALL, want, work)
        return self.pose()

    # ---- one small step
    def step(self, h, goal, tone):
        x, q, w = self.x, self.q, self.w
        x0, q0 = x.copy(), q.copy()
        self.v += h * self.g
        x += h * self.v
        q += mul(np.column_stack([np.zeros(len(q)), .5 * h * self.spin]), q)
        q /= np.linalg.norm(q, axis=1)[:, None]
        R0, R = mats(q0), mats(q)
        I = R @ self.J @ R.transpose(0, 2, 1)

        def spin(i, by):
            q[i] += .5 * mul(np.column_stack([np.zeros(len(i)), by]), q[i])
            q[i] /= np.linalg.norm(q[i], axis=1)[:, None]
            R[i] = mats(q[i])
        for d in self.sets:
            a, b = d["a"], d["b"]
            Ia, Ib, Ra = I[a], I[b], R[a]
            rel, was = mul(q[a] * BACK, q[b]), mul(q0[a] * BACK, q0[b])           # the muscle and the limits, in the parent's axes
            want, work = np.array([goal[n] for n in d["names"]]), np.array([tone[n] for n in d["names"]])
            off, turned = vector(mul(rel, want * BACK)), vector(mul(rel, was * BACK))
            k = d["k"] * work
            damp = .10 * k + .012 * d["k"]
            pull = np.linalg.norm(k[:, None] * off + damp[:, None] * turned / h, axis=1)
            give = np.minimum(1, d["most"] * np.maximum(work, .15) / np.maximum(pull, 1e-9))
            k, damp = k * give, damp * give
            c = rot(d["F"].transpose(0, 2, 1), vector(rel))
            over = c - np.clip(c, d["lo"], d["hi"])
            hard = (over != 0) * STIFF
            limit = d["F"] @ (hard[:, :, None] * d["F"].transpose(0, 2, 1))
            way = rot(mats(rel), d["axis"])
            out = np.maximum(np.arccos(np.clip((way * d["cone"]).sum(1), -1, 1)) - d["wide"], 0)
            n = cross(d["cone"], way)
            n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
            limit += (STIFF * (out > 0))[:, None, None] * (n[:, :, None] * n[:, None, :])
            push = STIFF * rot(d["F"], over) + STIFF * out[:, None] * n
            W = Ra.transpose(0, 2, 1) @ (Ia + Ib) @ Ra
            drag = damp[:, None, None] * np.eye(3) + .004 * limit
            A = np.eye(3) + (h * h * (k[:, None, None] * np.eye(3) + limit) + h * drag) @ W
            T = rot(Ra, np.linalg.solve(A, -(h * h * (k[:, None] * off + push) + h * rot(drag, turned))[..., None])[..., 0])
            spin(b, rot(Ib, T)), spin(a, -rot(Ia, T))
            ra, rb = rot(R[a], d["ra"]), rot(R[b], d["rb"])                       # and the joint itself
            Sa, Sb = skew(ra), skew(rb)
            K = (w[a] + w[b])[:, None, None] * np.eye(3) - Sa @ Ia @ Sa - Sb @ Ib @ Sb
            P = np.linalg.solve(K, (x[a] + ra - x[b] - rb)[..., None])[..., 0]
            x[a] -= w[a][:, None] * P
            x[b] += w[b][:, None] * P
            spin(a, -rot(Ia, cross(ra, P))), spin(b, rot(Ib, cross(rb, P)))
        for i, local, to, k, most in self.pulls.values():
            r = R[i] @ local
            S = skew(r[None])[0]
            P = np.linalg.solve(np.eye(3) / (h * h * k) + w[i] * np.eye(3) - S @ I[i] @ S, to - x[i] - r)
            P *= min(1, most * h * h / max(np.linalg.norm(P), 1e-12))
            x[i] += w[i] * P
            spin(np.array([i]), (I[i] @ np.cross(r, P))[None])
        for e, ends, parts, lines, near in self.lean:
            p, on = nearest(*(np.broadcast_to(x[e] + R[e] @ (c - self.com[e]), (len(parts), 3)) for c in ends), *(x[parts] + rot(R[parts], lines[:, k] - self.com[parts]) for k in (0, 1)))
            away = p - on
            far = np.linalg.norm(away, axis=1)
            for k in np.flatnonzero(far < near):
                i, n = parts[k], away[k] / max(far[k], 1e-6)
                re, ri = np.cross(p[k] - x[e], n), np.cross(on[k] - x[i], n)
                P = (near[k] - far[k]) / (w[e] + re @ I[e] @ re + w[i] + ri @ I[i] @ ri + 1 / (h * h * 4e4))
                x[e] += w[e] * P * n
                x[i] -= w[i] * P * n
                spin(np.array([e, i]), np.array([I[e] @ re * P, -(I[i] @ ri) * P]))
        if self.outside:
            (ab, thick), n = self.outside, len(x)
            m, i = len(ab), np.repeat(np.arange(n), len(ab))
            ends = [x[i] + rot(R[i], self.lines[i, k] - self.com[i]) for k in (0, 1)]
            p, on = nearest(*ends, np.tile(ab[:, 0], (n, 1)), np.tile(ab[:, 1], (n, 1)))
            away, need = p - on, self.thick[i] + np.tile(thick, n)
            far = np.linalg.norm(away, axis=1)
            for k in np.flatnonzero(far < need):
                j, u = i[k], away[k] / max(far[k], 1e-6)
                r = np.cross(p[k] - x[j], u)
                P = min((need[k] - far[k]) / (w[j] + r @ I[j] @ r + 1 / (h * h * 2e4)), 1200 * h * h)
                x[j] += w[j] * P * u
                spin(np.array([j]), (I[j] @ r * P)[None])
        at, places, radii = self.spot
        for normal, distance in self.planes:
            normal = np.array(normal, float)
            near = np.flatnonzero(distance + .01 + radii - (x[at] + rot(R[at], places)) @ normal > 0)
            nth = np.arange(len(near)) - np.searchsorted(at[near], at[near])
            for k in range(nth.max(initial=-1) + 1):                              # one point of a body at a time
                on = near[nth == k]
                j, local, radius = at[on], places[on], radii[on][:, None]
                r = rot(R[j], local) - radius * normal
                deep = distance - (x[j] + r) @ normal
                on = deep > 0
                if not on.any():
                    continue
                j, local, radius, r, deep = j[on], local[on], radius[on], r[on], deep[on]
                rn = cross(r, np.broadcast_to(normal, r.shape))
                W = w[j] + (rn * rot(I[j], rn)).sum(1) + 1e-9
                old = x0[j] + rot(R0[j], local) - radius * normal
                drag = 2 * DEAD * np.sqrt(GROUND / W)
                P = np.maximum(0, h * h * GROUND * deep - h * drag * ((x[j] + r - old) @ normal)) / (1 + (h * h * GROUND + h * drag) * W)
                x[j] += (w[j] * P)[:, None] * normal
                spin(j, rot(I[j], rn) * P[:, None])
                r = rot(R[j], local) - radius * normal
                slip = x[j] + r - old
                slip -= (slip @ normal)[:, None] * normal
                size = np.maximum(np.linalg.norm(slip, axis=1), 1e-12)
                t = slip / size[:, None]
                rt = cross(r, t)
                F = np.minimum(size / (w[j] + (rt * rot(I[j], rt)).sum(1) + 1e-9), self.mu * P)
                x[j] -= (w[j] * F)[:, None] * t
                spin(j, -rot(I[j], rt) * F[:, None])
        self.v = (x - x0) / h * (1 - .05 * h)
        self.spin = vector(mul(q, q0 * BACK)) / h * (1 - .2 * h)


def shapes(doll, *marks):
    """Shapes over time: marks (second, Pose), ...; returns a function of the second that gives what run() takes, blended joint by joint."""
    at, goals = [m[0] for m in marks], [doll.goals(m[1]) for m in marks]

    def now(t):
        i = int(np.clip(np.searchsorted(at, t, "right") - 1, 0, max(len(at) - 2, 0)))
        j = min(i + 1, len(at) - 1)
        k, out = float(smooth((t - at[i]) / max(at[j] - at[i], 1e-9))), {}
        for n, a in goals[i].items():
            b = goals[j][n]
            q = a * (1 - k) + (b if a @ b >= 0 else -b) * k
            out[n] = q / np.linalg.norm(q)
        return out
    return now


class Played:
    """Simulated (or otherwise ready-made) poses in place of a Performance: clip() and save() as there."""

    def __init__(self, rig, t, poses):
        self.rig, self.t, self.poses, self.props = rig, t, poses, {}

    def clip(self, fps=30, start=None, end=None, events=None, name="clip"):
        from .clip import Clip
        from .curves import RATE
        a, b = (d if v is None else int(round((v - self.t[0]) * RATE)) for v, d in ((start, 0), (end, len(self.t) - 1)))
        return Clip.of(self.rig, self.poses[a:b + 1:RATE // fps], fps, {}, {k: v - self.t[a] for k, v in (events or {}).items()}, False, name)

    def save(self, path, **kw):
        c = self.clip(**kw)
        c.save(path)
        return c


def self_test(rig):
    """Dropped from a metre he must come to rest on the floor in one piece."""
    from .body import rx
    p = shape(rig)
    lying = Pose(rig)
    lying.place("pelvis", rx(-80), (0, 105, 0))
    for b in rig.parent:
        if b != "pelvis":
            lying.place(b, rx(-80) @ p.R[b])
    doll = Ragdoll(rig)
    doll.start(lying)
    for _ in range(20):
        now = doll.run(.1, p, .4)
    apart = max(np.linalg.norm(now.at_point(doll.up[n], rig.pivot[n]) - now.at[n]) for n in doll.up if not n.startswith("upperarm"))
    low = min(now.at_point(n, e)[1] - r for n, (_, a, b, r) in doll.part.items() for e in (a, b))
    speed = np.linalg.norm(doll.v, axis=1).max() * 100
    print(f"  ragdoll dropped 1 m: joints at most {apart:.2f} cm apart, lowest point {low:.1f} cm, still moving {speed:.0f} cm/s after 2 s")
    assert apart < 1 and low > -2 and speed < 40
