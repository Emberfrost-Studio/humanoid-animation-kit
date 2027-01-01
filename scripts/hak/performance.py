"""Puts one performance together: feet and weight (gait), hips, chest, head, then the arms (flow), fingers and props, and saves it as a clip.

    t = clock(0, 3)
    p = Performance(rig, t, Stand(rig, plants, share, t), hips, height, chest, head)
    p.arms({"r": Arm(...), "l": p.hanging("l", ahead, bend)})
    p.fingers("r", (0, "grip", 0))
    p.held("sword", "r", length=95)
    p.save("clips/slash.npz", fps=30, events={"hit": .62})

The order matters: the feet and the trunk make the motion, the arms only carry it out. Look at the clip with the arms hanging first."""
from types import SimpleNamespace

import numpy as np

from . import hands
from .arms import dot, norm
from .body import Pose, about, between, frame, rx, ry, rz, turn
from .clip import Clip
from .curves import RATE, gauss
from .flow import Arm, Goal, solve

# share of the body's weight (de Leva 1996) and where each part's middle is
LIMB = [("upperarm", "forearm", .45, .027), ("forearm", "hand", .55, .022), ("thigh", "calf", .42, .142), ("calf", "foot", .43, .043), ("foot", "toe", .4, .0145)]


class Performance:
    def __init__(self, rig, t, feet, hips, height, chest, head, ahead=2.5, shrug=None):
        """hips, chest, head: (yaw, pitch, roll) in the world, a row a sample (curves.key makes them). height: of the hip joints, cm, a number or a row a sample
        (standing upright: about rig.sole + 78; fighting stance: 66-72 over the sole). ahead: how far the centre of mass is in front of the hips:
        the weight is where `feet` say, the hips that much behind it. -2 to 0 walking upright, 2-5 in a stance or bent forward, more for a deep bend. Too much and the rear leg is short, too little and he falls back.
        A row a sample is allowed: smaller at the moment of a lunge drives the hips forward and straightens the rear knee."""
        self.rig, self.t, self.feet, n = rig, t, feet, len(t)
        wide = lambda v: np.broadcast_to(np.asarray(v, float), (n, 3))
        self.hips, self.chest, self.head = wide(hips), wide(chest), wide(head)
        self.height, self.ahead = np.broadcast_to(np.asarray(height, float), n), np.broadcast_to(np.asarray(ahead, float), n)
        self.shrug = shrug if shrug is not None else np.zeros((n, 4))      # left up, left forward, right up, right forward
        self.props, self.shift, self.holds = {}, np.zeros((n, 2)), {}
        self._build()
        for s in "lr":                                                     # until arms() is called they hang
            self._loose(s)

    def _build(self):
        com = self.feet.com
        self.feet.com = com + self.shift
        self.short = self.feet.set_height(self.hips, self.height, self.ahead)
        self.feet.com = com
        self.poses = []
        for i in range(len(self.t)):
            p = Pose(self.rig)
            p.place("pelvis", turn(*self.hips[i]), self.feet.pelvis[i])
            for f, side in (("l", 1), ("r", -1)):
                foot, cap = self.feet.foot_turn(f, i)
                d = self.feet.foot[f]
                around = (d["yaw"][i] - self.hips[i][0] + 180) % 360 - 180
                p.leg(f, d["ankle"][i], foot, cap, ry(self.hips[i][0] + .7 * around + side * 3) @ np.array([0, 0, 1.]))        # the knee points where the foot points, mostly
            s = self.shrug[i]
            p.trunk(turn(*self.chest[i]), turn(*self.head[i]), (s[:2], s[2:]))
            self.poses.append(p)

    def _loose(self, s):
        g = 1 if s == "l" else -1
        for p, y in zip(self.poses, self.hips[:, 0]):
            a = p.at[f"upperarm_{s}"]
            wrist = a + ry(y) @ np.array([g * 6, -.985 * (self.rig.upper + self.rig.fore), 7.])
            p.arm(s, wrist, ry(y) @ np.array([g * .3, 0, -1]), np.eye(3))
            p.R[f"hand_{s}"] = self.rig.hand[s].turned(norm(wrist - a), ry(y) @ np.array([g * .1, 0, 1.]))

    # ---- places on the body, for goals that go with it
    def spot(self, part, rest_point):
        """Where a rest-pose point fixed to a part is, a row a sample. part: "chest" for the top of the spine."""
        part = self.rig.chest if part == "chest" else part
        return np.array([p.at_point(part, rest_point) for p in self.poses])

    def turned(self, part, v):
        """A direction (or rows) in a part's axes (left, up, forward) as world rows."""
        part = self.rig.chest if part == "chest" else part
        return np.einsum("nij,nj->ni", np.array([p.R[part] for p in self.poses]), np.broadcast_to(np.asarray(v, float), (len(self.t), 3)))

    def from_chest(self, v):
        """Places given from the middle between the shoulders in the chest's axes (left, up, forward; cm) as world rows. The natural way to write a hand's path: it goes with the trunk."""
        return self.spot("chest", self.rig.shoulders) + self.turned("chest", v)

    def hanging(self, s, ahead=0., bend=14., out=7., into=None, palm=None, calm=.4, much=1.4, loose=0., face=None, sway=0.):
        """An Arm that hangs and swings from the shoulder. ahead: how far the upper arm swings ahead of straight down; bend: the elbow, degrees, numbers or rows.
        Left out, both are those of a calm stand: `p.hanging("l")`. A calm walk: ahead -8 to 8, bend 18 to 27; a filmed brisk walk swings 15 to 40 at the elbow and looked too cheerful for most characters.
        out: how far the upper arm stands off the side; into: how far the forearm leans back in, both degrees; palm: how far the palm turns to the back, 0 = it looks at the thigh; a number or rows. loose: how loosely the hand hangs: 0 holds it in line with the forearm, one stiff piece; 1 lets it follow later and swing further, as a relaxed hand in a walk does; 2 clearly so. sway: degrees the whole arm swings to his left, rows: walking sideways both arms drift that way as the left foot lands and back as the right one does. face: degrees the arms' own ahead is turned, the chest's; without it the hips'. The hand must pass BESIDE the thigh and its trousers: measure with scripts/blender/touch.py."""
        g, n, rad = 1 if s == "l" else -1, len(self.t), np.radians
        into = 3 + .55 * (np.asarray(ahead, float) + 10) - (np.asarray(out, float) - 7) if into is None else into
        ahead, bend, out, into, sway = (np.broadcast_to(np.asarray(v, float), n) for v in (ahead, bend, out, into, sway))
        after = lambda late: np.interp(self.t - late, self.t, sway)              # the forearm follows the upper arm, the hand the forearm
        out, into, inhand = out + g * sway, into - g * after(.03), into - g * after(.03 + .024 * loose) * (1 + .1 * loose)
        face = np.array([ry(w) for w in np.broadcast_to(gauss(self.hips[:, 0], .12) if face is None else np.asarray(face, float), n)])
        go = lambda v: np.einsum("nij,nj->ni", face, v)
        line, ways = np.column_stack([-g * np.sin(rad(into)), -np.cos(rad(into)) * np.cos(rad(ahead + bend)), np.cos(rad(into)) * np.sin(rad(ahead + bend))]), []
        if loose:                                                            # the forearm's swing, a little later and wider
            swing = ahead + bend
            late = np.interp(self.t - .024 * loose, self.t, swing)
            hand = late + (.04 + .06 * loose) * (late - swing.mean()) - 4
            line = np.column_stack([-g * np.sin(rad(inhand)), -np.cos(rad(inhand)) * np.cos(rad(hand)), np.cos(rad(inhand)) * np.sin(rad(hand))])
            ways, calm = [Goal((1, 0, 0), go(line), 2.5)], min(calm, .05)
        top = np.array([p.at[f"upperarm_{s}"] for p in self.poses]) if self.shrug.any() else self.spot("chest", self.rig.pivot[f"upperarm_{s}"])
        E = top + self.rig.upper * norm(go(np.column_stack([g * np.sin(rad(out)), -np.cos(rad(ahead)), np.sin(rad(ahead))])))
        F = go(np.column_stack([-g * np.sin(rad(into)), -np.cos(rad(into)) * np.cos(rad(ahead + bend)), np.cos(rad(into)) * np.sin(rad(ahead + bend))]))
        look = np.array([-g * .93, -.05, -.36]) if palm is None else np.column_stack([-g * np.cos(rad(np.broadcast_to(palm, n))), np.zeros(n), -np.sin(rad(np.broadcast_to(palm, n)))])
        if palm is not None and not loose:                                   # square to the hand, or asking for the palm would bend the wrist; a loose hand gets that little extra
            look = look - line * (look * line).sum(1)[:, None]
        return Arm(spots=[Goal((0, 0, 0), E + self.rig.fore * F, much)], ways=[Goal((0, 0, 1), go(norm(np.broadcast_to(look, (n, 3)))), .3 if palm is None else 1.5), *ways], elbow=[Goal(None, E, .6 * much)], calm=calm, collar_speed=90)

    def elbow_out(self, s, hand, degrees):
        """Where the elbow stands when it is turned `degrees` (a number or rows) about the line from shoulder to wrist: 0 hangs, 45-110 open to its own side. hand: rows, where the wrist will be, roughly.
        For Arm(elbow=[Goal(None, p.elbow_out("l", hand, 80), 6)]). With both hands on one handle write it for both arms: left to itself an elbow folds in before the body, and that looks broken at once."""
        a, b, S, g = self.rig.upper, self.rig.fore, self.spot("chest", self.rig.pivot[f"upperarm_{s}"]), 1 if s == "l" else -1
        ax, d = norm(hand - S), np.linalg.norm(hand - S, axis=1).clip(12, .985 * (a + b))
        down = norm(np.array([0, -1., 0]) + ax * ax[:, 1:2])
        x, turned = (a * a - b * b + d * d) / (2 * d), np.radians(np.broadcast_to(np.asarray(degrees, float), len(S)))[:, None]
        return S + ax * x[:, None] + (down * np.cos(turned) + np.cross(ax, down) * np.sin(turned) * g) * np.sqrt((a * a - x * x).clip(4))[:, None]

    def arms(self, arms, **how):
        """Solves the given arms; the ones left out keep hanging still. Returns flow.solve's report."""
        for s, a in arms.items():
            if self.shrug.any() and not len(a.collar):
                a.collar = self.shrug[:, :2] if s == "l" else self.shrug[:, 2:]
        off = solve(self.poses, arms, self.t, **how)
        self.holds = {s: a.bar for s, a in arms.items()}
        self.pair = how.get("both")
        self.solved = off["joints"]
        return off

    def glide(self, s, start, stop, leave=None, lag=.05):
        """Arm s goes from where it is at `start` to where it is at `stop` in one move: shoulder first, then elbow, then wrist, `lag` seconds apart, each joint speeding up once and slowing down once.
        For a hand that lets go, or an arm that sinks home after a blow. Goals that change there pull the arm first one way, then the other, and it pops. Call it after arms(), before held(). At both seconds the arm should be at rest against the chest.
        leave: until then it stays as it is at `start`: a solver that already sees the next goal would let the elbow creep there during a rest."""
        rig, line = self.rig, (self.rig.chest, f"clavicle_{s}", f"upperarm_{s}", f"forearm_{s}", f"hand_{s}")
        a, b = (int(np.argmin(abs(self.t - x))) for x in (start, stop))
        leave = start if leave is None else leave
        own = lambda p: [p.R[up].T @ p.R[n] for up, n in zip(line, line[1:])]
        first, last = own(self.poses[a]), own(self.poses[b])
        for i in range(a + 1, b):
            p = self.poses[i]
            for j, (up, n) in enumerate(zip(line, line[1:])):
                late = lag * max(j - 1, 0)
                k = np.clip((self.t[i] - leave - late) / (stop - leave - 2 * lag), 0, 1)
                p.R[n] = p.R[up] @ between(first[j], last[j], k ** 3 * (10 - 15 * k + 6 * k * k))
                p.at[n] = p.at_point(up, rig.pivot[n])

    def balance(self, thing=None, share=0.):
        """Moves the hips so that the real centre of mass of body and weapon stands over the feet: he leans away from what he holds out. thing: rows, where the weapon's own middle is;
        share: its weight against the body's, a number or a row a sample (a 2.5 kg sword on 80 kg: .03; a man held up in front: .5-1, from when he is lifted). Call it after arms(), then call arms() again. Returns the largest miss before, cm."""
        rig, P = self.rig, self.rig.pivot
        solid = [("pelvis", P["pelvis"] + [0, 5, 1], .13), (rig.spine[0], (P[rig.spine[0]] + P[rig.chest]) / 2 + [0, 2, 1], .13), (rig.chest, (P[rig.chest] + rig.shoulders) / 2 + [0, 5, 2], .185), ("head", (P["head"] + rig.J["head_tip"]) / 2 + [0, 0, 1.5], .07)]
        whole = sum(m for *_, m in solid) + 2 * sum(m for *_, m in LIMB)
        mid = np.array([sum(p.at_point(b, q) * m for b, q, m in solid) + sum((p.at[f"{a}_{s}"] * (1 - k) + p.at[f"{b}_{s}"] * k) * m for a, b, k, m in LIMB for s in "lr") for p in self.poses]) / whole
        if thing is not None:
            share = np.broadcast_to(np.asarray(share, float), len(self.t))[:, None]
            mid = (mid + thing * share) / (1 + share)
        miss = self.feet.com - mid[:, [0, 2]]
        self.shift = self.shift + gauss(miss, .10)
        keep = [(dict(p.fingers), dict(p.slant)) for p in self.poses]
        self._build()
        for p, (f, s) in zip(self.poses, keep):
            p.fingers, p.slant = f, s
        for s in "lr":
            self._loose(s)
        return float(np.linalg.norm(miss, axis=1).max())

    def fingers(self, s, *marks):
        hands.fingers(self.poses, self.t, s, *marks)

    def fist(self, s, bar=(0, 1, 0)):
        """(the middle of the fist, the way a held bar points, the way the knuckles look), rows a sample. bar: one direction in the hand's own axes, or rows."""
        h, out = self.rig.hand[s], []
        for p, b in zip(self.poses, norm(np.broadcast_to(np.asarray(bar, float), (len(self.poses), 3)))):
            H, a = p.own(s), np.radians(p.slant.get(s, 0))
            L = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
            e = np.array([1., 0, 0])
            out.append((p.at[f"hand_{s}"] + H @ h.fist, H @ L @ b, H @ L @ norm(e - b * dot(e, b))))
        return tuple(np.array(x) for x in zip(*out))

    def held(self, name, s, length=95, width=4.5, thick=1.2, back=18, bar=None, slide=0., kind="sword"):
        """A weapon in hand s, from `back` cm behind the fist to `length` cm before it; its cutting edge looks where the knuckles look. Kit cm: real cm * rig.scale / 100; a 90 cm sword is about 77 before the fist and 13 behind."""
        o, u, e = self.fist(s, self.holds.get(s, (0, 1, 0)) if bar is None else bar)      # as the arm was solved, unless told otherwise
        slide = np.broadcast_to(np.asarray(slide, float), len(self.t))
        R = np.stack([np.cross(u, e), u, e], -1)                           # its own axes: side, along, edge
        self.props[name] = dict(at=o - u * slide[:, None], R=R, hand=s, kind=kind, size=[length, back, width, thick])
        return self.props[name]["at"], R

    def prop(self, name, at, R=None, kind="ball", size=(6,), hand=""):
        """Anything else that moves: rows of places and rotations."""
        n = len(self.t)
        self.props[name] = dict(at=np.broadcast_to(at, (n, 3)), R=np.broadcast_to(np.eye(3) if R is None else R, (n, 3, 3)), hand=hand, kind=kind, size=list(size))

    def clip(self, fps=30, start=None, end=None, events=None, loop=False, name="clip"):
        a = 0 if start is None else int(round((start - self.t[0]) * RATE))
        b = len(self.t) - 1 if end is None else int(round((end - self.t[0]) * RATE))
        assert RATE % fps == 0, f"fps must divide {RATE}"
        i = np.arange(a, b + 1, RATE // fps)
        for s in {p["hand"] for p in self.props.values() if p["hand"] and p["kind"] != "ball"} | set((getattr(self, "pair", None) or ())[:2]):
            if f"middle_2_{s}" not in self.poses[0].fingers:         # nobody said what the fingers do: they close round what the hand holds
                self.fingers(s, (0, hands.grip(s, hands.HOLD), 0))
        short = self.short[i]
        if short.max() > 1.5:
            print(f"  note: the legs are {short.max():.1f} cm too short for the hip height you asked for at {self.t[i[short.argmax()]]:.2f} s: lower `height` or shorten the step")
        return Clip.of(self.rig, [self.poses[j] for j in i], fps, {n: {**p, "at": p["at"][i], "R": p["R"][i]} for n, p in self.props.items()},
                       {k: v - self.t[a] for k, v in (events or {}).items()}, loop, name, {f: self.feet.foot[f]["down"][i] for f in "lr"})

    def save(self, path, **kw):
        c = self.clip(**kw)
        c.save(path)
        return c


class UpperBody(Performance):
    """For an engine that plays actions on the upper body only, over its own walking: the action owns the chest, the arms and the hands, everything else stays as `base`, one Pose the engine gives
    (its standing pose, or the bones as it had them). chest: (yaw, pitch, roll) on top of base's own, a row a sample. Neck and head move with the chest but keep their turn, as under an aim rig.
    eye: the camera's place in the rest pose, kept against the head; .eye is where it is, a row a sample: write hands and weapon from it."""

    def __init__(self, rig, t, base, chest, shrug=None, eye=None):
        n = len(t)
        self.rig, self.t, self.base, self.props, self.holds = rig, t, base, {}, {}
        self.chest, self.shrug = np.broadcast_to(np.asarray(chest, float), (n, 3)), shrug if shrug is not None else np.zeros((n, 4))
        self.hips, self.short = np.zeros((n, 3)), np.zeros(n)
        self.feet = SimpleNamespace(foot={f: dict(down=np.ones(n, bool)) for f in "lr"})
        self.poses = []
        for c, (lu, la, ru, ra) in zip(self.chest, self.shrug):
            p = Pose(rig)
            p.R, p.at = dict(base.R), dict(base.at)
            p.place(rig.chest, turn(*c) @ base.R[rig.chest])
            for b in (*rig.necks, "head"):
                p.place(b, base.R[b])
            for s, g, up, ahead in (("l", 1, lu, la), ("r", -1, ru, ra)):
                p.place(f"clavicle_{s}", p.R[rig.chest] @ rz(g * up) @ ry(-g * ahead))
                p.at[f"upperarm_{s}"] = p.at_point(f"clavicle_{s}", rig.pivot[f"upperarm_{s}"])
            self.poses.append(p)
        self.eye = self.spot("head", rig.J["head_tip"] if eye is None else eye)
        for s in "lr":
            self._loose(s)
