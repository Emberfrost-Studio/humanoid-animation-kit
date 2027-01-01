"""Arms that flow. You say where the hands, and what they hold, should be: loosely all the time and exactly where it counts. solve() finds every joint of the arms, collar bones
included, as one smooth curve that a body can do, that goes there and stays clear of the character's own body. Nothing is solved frame by frame, so no elbow flips and no keyed corner is left.

    solve(poses, {"r": Arm(spots=[Goal(70, tip, much)], ways=[Goal("bar", blade, .5)], rod=((-20, 95, 3),))}, t)

poses   body.Pose a sample (curves.RATE a second) with legs, trunk and head as they shall be; the arms are filled in.
Goal(what, where, much)
  what    spots: a point in the hand's own axes from the wrist (along the fingers, thumb side, palm; cm), or a number: that far up the held bar from the middle of the fist.
          ways: a direction in the hand's own axes (or rows of them), or "bar".
  where   rows a sample, in kit space (spots: places; ways: unit directions). One row is taken for all samples.
  much    a number or a row a sample. 1: being 3 cm (10 degrees) off costs as much as a joint at its limit. 100: a contact. curves.pulse(t, s, 100): only about second s.
Two hands on one haft: both=(main, other, slide, on): the other fist is `slide` cm up the bar from the main one, as far as `on` (0 to 1, may be a row a sample) says.

It is a Gauss-Newton fit of B-spline curves, coarse to fine; numpy only. 3 seconds of two arms take 10 to 60 seconds."""
import math
from dataclasses import dataclass, field

import numpy as np

from .arms import LIMITS, dot, elbow_side, flat, norm, swing
from .body import about, ry, rz
from .curves import RATE

SPEEDS = np.radians([1100, 1100, 1100, 1200, 1400, 1300, 1300, 200, 500, 500])     # upper arm (three), elbow, forearm, wrist (two), the bar's lean, collar bone up, forward: degrees a second
EASY = {"up": (-4, 16, -9, 30), "ahead": (-8, 14, -16, 26)}                       # the collar bone's own, degrees: without strain from, to; at all from, to
REST = np.radians([0, 0, 0, 80, 0, 0, 5, 0, 3, 2])
WEIGH = np.array([.3, .3, .3, .4, .5, 1, 1, 1, 1.5, 1.5]) * math.sqrt(.02)


@dataclass
class Goal:
    what: object
    where: object
    much: object = 1.


@dataclass
class Arm:
    spots: list = field(default_factory=list)
    ways: list = field(default_factory=list)
    elbow: list = field(default_factory=list)       # Goals for the elbow (`what` unused): where it shall stand
    bar: tuple = (0, 1, 0)                          # the held bar's direction in the hand's own axes; rows a sample where the grip changes (a haft that lies otherwise in the fist at rest)
    edge: tuple = ()                                # the way the held thing's edge looks in the hand's own axes. Given for both hands of one haft, they turn it as one. May be rows, too
    slant: float = 0                                # how far the bar may lie aslant in the palm, degrees. 0 for a weapon fixed to the hand bone; film hands may give up to 22
    rod: tuple = ()                                 # ((from, to, thickness), ...) up the bar: what must not go through the body or the floor
    free: object = 1.                               # a row a sample: 0 where that does not count (a blade that shall touch the floor)
    fastest: float = 23.                            # m/s: the far end of the rod goes no faster. 30-46 for a one-handed blow in a game
    still: object = 1.                              # how much smoothness counts, a number or a row a sample
    calm: object = 0.                               # how firmly the wrist stays straight: 1: 20 degrees cost as much as a joint at its limit
    strict: float = 4.                              # how much the last two degrees before a joint's outer limit count
    follow: float = .5                              # how firmly the collar bones go with the arm instead of by themselves
    open: float = 12.                               # the least bend of the elbow, degrees: 12 is a long arm, 25-35 (97 to 95 % of its length) a blow at full reach that does not snap the elbow
    wrist: float = 1.                               # how much further than a real wrist it may bend and the forearm roll. A game blow with two fists on a haft may need 1.2-1.4; people see it above that
    out: float = 15.                                # how firmly the elbow keeps to its own side (0 to 130 degrees about the line from shoulder to wrist). 0: only the joints' limits count, and it will fold in before the chest
    begin: tuple = ()                               # (elbow, wrist, hand's axes) rows: the whole arm as you expect it. The solver begins there instead of hanging; behind the shoulder or over the head it otherwise finds a wrong twist. search.follow() fills it
    collar: tuple = ()                              # (up, forward) rows, degrees: what the collar bone does by itself, a shoulder that sinks and goes ahead in a walk. Performance fills it from its shrug
    collar_speed: float = 200                       # degrees a second. Busy shoulders are the first thing people see


def _basis(t, start, end, knots):
    """Cubic B-splines on evenly spaced knots, a row a time."""
    x, last = (np.asarray(t) - start) * knots, max(int((end - start) * knots + 1e-6), 1)
    i = np.clip(x.astype(int), 0, last)
    u, B = x - i, np.zeros((len(x), last + 4))
    for k, w in enumerate(((1 - u) ** 3, 3 * u ** 3 - 6 * u ** 2 + 4, -3 * u ** 3 + 3 * u ** 2 + 3 * u + 1, u ** 3)):
        B[np.arange(len(x)), i + k] = w / 6
    return B


def _turn(w):
    """Rotation vectors -> matrices."""
    a = np.sqrt((w * w).sum(-1) + 1e-12)[..., None, None]
    x, y, z = np.moveaxis(w, -1, 0)
    o = np.zeros_like(x)
    K = np.stack([np.stack([o, -z, y], -1), np.stack([z, o, -x], -1), np.stack([-y, x, o], -1)], -2)
    return np.eye(3) + np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K


def _each(M, v):
    """Rows of matrices times one vector, or a vector a row."""
    return np.einsum("nij,nj->ni", M, np.broadcast_to(v, (len(M), 3)))


def _rows(*r):
    return np.stack([np.stack(np.broadcast_arrays(*x), -1) for x in r], -2)


class _Side:
    """One arm as ten numbers a sample: the upper arm's turn (3), elbow, forearm palm up, wrist toward the palm, toward the little finger, the bar's lean, collar bone up, forward."""

    def __init__(self, s, poses, arm, pick=slice(None)):
        rig, bar, self.open, self.wrist = poses[0].rig, arm.bar, arm.open, arm.wrist
        self.rig = rig
        P = rig.pivot
        self.s, self.g = s, 1 if s == "l" else -1
        self.C, self.at = np.array([p.R[rig.chest] for p in poses]), np.array([p.at_point(rig.chest, P[f"clavicle_{s}"]) for p in poses])
        self.out = P[f"upperarm_{s}"] - P[f"clavicle_{s}"]
        self.la, self.lb, self.fist, self.bar = rig.upper, rig.fore, rig.hand[s].fist, _pick(norm(np.array(bar, float)), pick)
        u = norm(np.array([.35 * self.g, -.6, .7]))
        v = flat(swing(u[None], np.array([0, 0, 1.]))[0], u)
        self.ref = np.stack([u, v, np.cross(u, v)], -1)

    def chain(self, th):
        g, cos, sin = self.g, np.cos, np.sin
        up, ahead = g * th[:, 8], -g * th[:, 9]
        Z = _rows((cos(up), -sin(up), 0. * up), (sin(up), cos(up), 0. * up), (0. * up, 0. * up, 0. * up + 1))
        Y = _rows((cos(ahead), 0. * up, sin(ahead)), (0. * up, 0. * up + 1, 0. * up), (-sin(ahead), 0. * up, cos(ahead)))
        A = self.at + self.C @ Z @ Y @ self.out
        own = _turn(th[:, :3]) @ self.ref                                          # in the chest's axes
        B = self.C @ own
        c, s = cos(th[:, 3:4]), sin(th[:, 3:4])
        u, f, n = B[..., 0], c * B[..., 0] + s * B[..., 1], -s * B[..., 0] + c * B[..., 1]
        E = A + self.la * u
        W = E + self.lb * f
        a, b, r = th[:, 5], th[:, 6], -g * th[:, 4]
        fore = np.stack([cos(b) * cos(a), sin(b), -g * cos(b) * sin(a)], -1)
        m = norm(np.array([0, 1., 0]) - fore * fore[:, 1:2])
        mw = n * cos(r)[:, None] + np.cross(f, n) * sin(r)[:, None]
        Q = np.stack([f, mw, np.cross(f, mw)], -1) @ np.stack([fore, m, np.cross(fore, m)], -1).transpose(0, 2, 1)
        H = np.stack([Q[..., 0], Q[..., 1], Q[..., 2] * g], -1)                      # fingers, thumb side, palm
        x = th[:, 7]
        L = _rows((cos(x), sin(x), 0. * x), (-sin(x), cos(x), 0. * x), (0. * x, 0. * x, 0. * x + 1))
        return dict(A=A, E=E, W=W, H=H, fist=W + H @ self.fist, bar=_each(H @ L, self.bar), own=own)

    def back(self, E, W, H):
        """The ten numbers of an arm that is known by its elbow, wrist and hand: chain() the other way round."""
        g, A = self.g, self.at + self.C @ self.out
        inside = lambda v: np.einsum("nji,nj->ni", self.C, v)
        u, f = norm(E - A), norm(W - E)
        v = flat(f, u)
        own = np.stack([inside(u), inside(v), np.cross(inside(u), inside(v))], -1) @ self.ref.T
        turn, last = np.empty((len(E), 3)), None
        for i, M in enumerate(own):
            a = np.arccos(np.clip((np.trace(M) - 1) / 2, -1, 1))
            axis = norm(np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) + 1e-12)
            turn[i] = min((axis * (a + 2 * np.pi * k) for k in (-1, 0, 1)), key=lambda x: np.linalg.norm(x - (0 if last is None else last)))      # the same turn, written so that it goes on from the frame before
            last = turn[i]
        bend = np.arccos(np.clip(dot(u, f), -1, 1))
        n = -np.sin(bend)[:, None] * u + np.cos(bend)[:, None] * v
        Q = H * [1, 1, g]
        fore = np.einsum("nji,nj->ni", Q, f)
        mw = np.einsum("nij,nj->ni", Q, norm(np.array([0, 1., 0]) - fore * fore[:, 1:2]))
        roll = np.arctan2(dot(mw, np.cross(f, n)), dot(mw, n))
        return np.column_stack([turn, bend, -g * roll, np.arctan2(-g * fore[:, 2], fore[:, 0]), np.arcsin(np.clip(fore[:, 1], -1, 1)), 0 * roll, 0 * roll, 0 * roll])

    def ways(self, th, k):
        """The joints as people measure them (arms.angles): rows of (degrees, easy, possible)."""
        u, v = k["own"][..., 0], k["own"][..., 1]
        q, g = np.degrees(th), self.g
        lifted = np.degrees(np.arccos(np.clip(-u[:, 1], -.9999, .9999)))
        back, across = (np.degrees(np.arcsin(np.clip(x, -.9999, .9999))) for x in (-u[:, 2], -u[:, 0] * g))
        w = flat(swing(u, np.array([0, 0, 1.])), u)
        turned = np.degrees(np.arctan2(dot(np.cross(w, v), u), dot(w, v))) * -g * np.clip((140 - lifted) / 25, 0, 1)
        high = 1 / (1 + np.exp(-(lifted - 50) / 4))
        side = elbow_side(self.la * u * [g, 1, 1], np.einsum("nji,nj->ni", self.C, k["W"] - k["A"]) * [g, 1, 1])
        named = [(side, "elbow, turned out"), (-side, "elbow, turned in"), (q[:, 5], "wrist, toward the palm"), (-q[:, 5], "wrist, toward its back"), (q[:, 6], "wrist, to the little finger's side"), (-q[:, 6], "wrist, to the thumb's side"), (q[:, 4], "forearm, palm turned up"),
                 (-q[:, 4], "forearm, palm turned down"), (q[:, 3], "elbow, bent"), (across, "upper arm, across the chest"), (turned, "upper arm, rolled out"), (-turned, "upper arm, rolled in")]
        rows = [(x, *(np.array(LIMITS[n]) * (self.wrist if n[:5] in ("wrist", "forea") else 1))) for x, n in named] + [(back, 30 - 8 * high, 53 - 9 * high), (self.open - q[:, 3], 0, 9)]
        for x, (a, b, c, d) in ((q[:, 8], EASY["up"]), (q[:, 9], EASY["ahead"])):
            rows += [(x, b, d), (-x, -a, -c)]
        return rows


def _open(A, E, W, own, g):
    """How far the elbow is from its own side: up to 0 inside 0..130 degrees about the line from shoulder to wrist (0 hangs, + out), 1.4 at the worst; 0 for a straight arm and one that hangs. The same reading as checks.inward_elbows, without its jumps."""
    ax, wide = norm(W - A), lambda x, a, b: np.clip((x - a) / (b - a), 0, 1)
    off = E - A - ax * dot(E - A, ax)[:, None]
    down = norm(np.array([0, -1., 0]) + ax * ax[:, 1:2])
    side = np.cross(ax, down) * g
    ahead = np.clip(dot(side, own) / .25 + 4 * np.maximum(-dot(ax, own), 0), -1, 1)[:, None]      # behind the shoulder the two sides change places
    way, up = .42 * down + .91 * side * ahead, wide(ax[:, 1], .4, .6)[:, None]
    way = norm(way * (1 - up) + flat(own, ax) * up)                                # with a raised hand only out against in past the head says anything
    return np.maximum(.42 - dot(norm(off), way), 0) * wide(np.linalg.norm(off, axis=1), .5, 2.5) * (1 - wide(abs(ax[:, 1]), .84, .92)) * wide(np.linalg.norm(W - A, axis=1), 12, 24)


def _pick(v, pick):
    return v[pick] if v.ndim == 2 else v


def _touch(p, a, b):
    """How far points p (n, k, 3) are from the segments a-b (n, 3)."""
    d = b - a
    u = np.clip(((p - a[:, None]) * d[:, None]).sum(-1) / np.maximum((d * d).sum(-1), 1e-9)[:, None], 0, 1)
    return np.sqrt(((p - a[:, None] - d[:, None] * u[..., None]) ** 2).sum(-1) + 1e-9)


def beyond(poses, arms, t, both=None, least=3., collar=4., held=.5):
    """[(side, from, to, cm)]: where the goals ask a hand further from its shoulder than the arm is long. Known before anything is solved, from the goals alone. collar: what the collar bone can add for a moment.
    A place asked for longer than `held` seconds must lie within the arm alone: a collar bone that stays at its end pulls the shoulder out of the sleeve."""
    rig, N, out = poses[0].rig, len(poses), []
    rows = lambda v: np.broadcast_to(np.asarray(v, float), (N, 3))
    way = {s: next((norm(rows(g.where)) for g in a.ways if isinstance(g.what, str)), None) for s, a in arms.items()}
    asks = [(s, g.what, rows(g.where), np.broadcast_to(np.asarray(g.much, float), (N,))) for s, a in arms.items() for g in a.spots]
    if both and way[both[0]] is not None:                                          # the other hand goes where the first one's goals put the haft
        asks += [(both[1], 0, at - way[both[0]] * w + way[both[0]] * np.broadcast_to(np.asarray(both[2], float), (N,))[:, None], np.where(np.broadcast_to(np.asarray(both[3], float), (N,)) > .5, much, 0)) for s, w, at, much in asks if s == both[0] and np.isscalar(w)]
    for s in arms:
        S, far = np.array([p.at_point(rig.chest, rig.pivot[f"upperarm_{s}"]) for p in poses]), np.zeros(N)
        for one, what, at, much in asks:
            if one == s:
                if np.isscalar(what) and way[s] is not None:
                    at, what = at - way[s] * what, 0
                hand = np.linalg.norm(rig.hand[s].fist) + abs(what) if np.isscalar(what) else np.linalg.norm(what)
                far = np.maximum(far, (np.linalg.norm(at - S, axis=1) - hand - rig.upper - rig.fore) * (much > max(.25, .8 * much.max())))      # a contact counts at its own moment, not while its goal still flies by
        runs = lambda on: np.split(on, np.flatnonzero(np.diff(on) > 12) + 1) if len(on) else []
        long = [r for r in runs(np.flatnonzero(far > 0)) if t[r[-1]] - t[r[0]] > held]
        short = [r for r in runs(np.flatnonzero(far > collar + least)) if not any(k[0] <= r[0] <= k[-1] for k in long)]
        out += [(s, float(t[r[0]]), float(t[r[-1]]), float(far[r].max()) - own) for rs, own in ((long, 0), (short, collar)) for r in rs]
    return out


def solve(poses, arms, t, both=None, more=(), rate=60, stages=((5, 30), (10, 20), (22, 20)), smooth=1., clear=2.5, girth=1., start=None, say=True, loop=0.):
    """Fills in the arms. more: ((a, b, thickness), ...), rows a sample: what else arms and weapon must not go through (a shield on the back, another person's trunk).
    stages: (knots a second, rounds). loop: seconds of a loop's cycle; the knots then repeat with it, and its end meets its start. girth: how thick the body is against an average one. start: the "joints" of an earlier solve of the same clip, to go on from.
    Returns {side: [how far off each spot is, cm, a row a sample], "joints": {side: rows}}."""
    N, hop, rig, relu, root = len(poses), max(1, round(RATE / rate)), poses[0].rig, lambda x: np.maximum(x, 0), lambda x: np.sqrt(np.maximum(x, 0))      # a weight like 1 - ease() can end at -1e-16
    pick = np.arange(0, N, hop)
    n, few, ts = len(pick), [poses[i] for i in pick], np.asarray(t)[pick]
    row = lambda v: np.broadcast_to(np.asarray(v, float), (N,))[pick]
    place = lambda v: np.broadcast_to(np.asarray(v, float), (N, 3))[pick]
    names = list(arms)
    side = {s: _Side(s, few, a, pick) for s, a in arms.items()}
    joint = lambda b: np.array([p.at[b] for p in few])
    on_ = lambda b, q: np.array([p.at_point(b, q) for p in few])
    P, tall = rig.pivot, rig.J["head_tip"] - rig.pivot["head"]
    solid = [(joint("pelvis") + [0, 2, 0], joint(rig.chest), 14.5 * girth), (joint(rig.chest), on_(rig.chest, rig.shoulders - [0, 6, 0]), 14. * girth), (on_("head", P["head"] + .1 * tall), on_("head", P["head"] + .62 * tall), 10.5)]
    solid += [(joint(f"thigh_{s}"), joint(f"calf_{s}"), 8.5 * girth) for s in "lr"] + [(joint(f"calf_{s}"), joint(f"foot_{s}"), 6. * girth) for s in "lr"]
    solid += [(place(a), place(b), r) for a, b, r in more]
    G = {s: dict(spots=[(g.what, place(g.where), root(row(g.much)) / 3) for g in a.spots], ways=[(g.what if isinstance(g.what, str) else _pick(norm(np.array(g.what, float)), pick), norm(place(g.where)), root(row(g.much) / .03046)) for g in a.ways],
                 elbow=[(place(g.where), root(row(g.much)) / 3) for g in a.elbow], calm=root(row(a.calm)) / .349, free=root(row(a.free)), still=root(row(a.still) * smooth), collar=np.broadcast_to(np.asarray(a.collar, float), (N, 2))[pick] if len(a.collar) else np.zeros((n, 2))) for s, a in arms.items()}
    if both:
        main, other, slide, hold = both[0], both[1], row(both[2]), row(both[3])
        edges = [_pick(norm(np.array(arms[s].edge, float)), pick) for s in (main, other)] if len(arms[main].edge) and len(arms[other].edge) else []

    def spot(s, k, what):
        return k["fist"] + k["bar"] * what if np.isscalar(what) else k["W"] + k["H"] @ np.array(what, float)

    def alone(s, th):
        """Everything one arm pays for by itself, (sample, term); and its chain."""
        a, w, k, r = arms[s], G[s], side[s].chain(th), []
        for v, easy, most in side[s].ways(th, k):
            r += [relu(v - easy) / (most - easy), math.sqrt(a.strict) * relu(v - most + 2) / 8]
        r.append(relu(np.degrees(np.abs(th[:, 7])) - a.slant) / (3 if a.slant else .3))
        r += list(((th - REST) * WEIGH).T) + [w["calm"] * th[:, 5], w["calm"] * th[:, 6]]
        for what, where, much in w["spots"]:
            r += list(((spot(s, k, what) - where) * much[:, None]).T)
        for what, where, much in w["ways"]:
            r += list((((k["bar"] if isinstance(what, str) else _each(k["H"], what)) - where) * much[:, None]).T)
        for where, much in w["elbow"]:
            r += list(((k["E"] - where) * much[:, None]).T)
        u = k["own"][..., 0]                                                       # the collar bone rises a third of the arm's lift over 30 degrees, and comes ahead a little as the arm reaches
        lifted, reach = np.degrees(np.arccos(np.clip(-u[:, 1], -.9999, .9999))), relu(u[:, 2]) + .6 * relu(-u[:, 0] * side[s].g)
        firm, (up, ahead) = 2. if len(a.collar) else math.sqrt(a.follow) / 4, w["collar"].T
        r += [firm * (np.degrees(th[:, 8]) - up - np.clip((lifted - 30) / 3, 0, 18)), firm * (np.degrees(th[:, 9]) - ahead - (0 if len(a.collar) else 10 * reach))]
        r.append(math.sqrt(a.out) * 2 * _open(k["A"], k["E"], k["W"], side[s].C[..., 0] * side[s].g, side[s].g))
        limb = np.stack([k["E"], (k["E"] + k["W"]) / 2, k["W"]], 1)
        for p, q, thick in solid[:3] + solid[7:]:
            r += list((relu(thick + 4 - _touch(limb, p, q)) / 3).T)
        for lo, hi, thick in a.rod:
            x = k["fist"][:, None] + k["bar"][:, None] * np.linspace(lo, hi, 9)[None, :, None]
            for p, q, wide in solid:
                r += list((relu(wide + thick + clear - _touch(x, p, q)) / 3 * w["free"][:, None]).T)
            r += list((relu(thick + clear - x[..., 1]) / 3 * w["free"][:, None]).T)
        return np.stack(r, 1), k

    def together(ks):
        m, o = ks[main], ks[other]
        h = root(hold)[:, None]
        turned = [(_each(m["H"], edges[0]) - _each(o["H"], edges[1])) * h / root(.0076)] if edges else []
        return np.concatenate([(o["fist"] - m["fist"] - m["bar"] * slide[:, None]) * h / .5, (m["bar"] - o["bar"]) * h / root(.0076), *turned], 1)

    def tip(s, k):
        return k["fist"] + k["bar"] * max((x[1] for x in arms[s].rod), default=0)

    asked = beyond(poses, arms, t, both)
    if say:
        for s, a, b, cm in asked:
            print(f"  note: the {dict(l='left', r='right')[s]} hand is asked {cm:.0f} cm further than its arm reaches, {a:.2f}-{b:.2f} s: step, lean or turn the chest, or everything else bends to get there")
    fast = {s: np.append(SPEEDS[:8], np.radians([arms[s].collar_speed] * 2)) for s in names}
    ways = {s: np.asarray(start[s])[pick] if start is not None else side[s].back(*(np.asarray(v, float)[pick] for v in arms[s].begin)) if len(arms[s].begin) else np.tile(REST, (n, 1)) for s in names}
    D, S = 10, len(names)

    def fit(knots, rounds, ways):
        B = _basis(ts, ts[0], ts[-1], knots)
        K = B.shape[1]
        B1 = np.diff(B, axis=0) * rate
        B2 = np.diff(B1, axis=0) * rate
        B3 = np.diff(B2, axis=0) * rate
        ctl = {s: np.linalg.lstsq(np.vstack([B, 1e-3 * np.eye(K)]), np.vstack([ways[s], 1e-3 * np.tile(REST, (K, 1))]), rcond=None)[0] for s in names}
        stiff = {s: B2.T @ (B2 * (G[s]["still"][1:-1, None] / 120) ** 2) + B3.T @ (B3 * (G[s]["still"][1:-2, None] / 3500) ** 2) for s in names}
        band = [np.argmax(B > 0, 1) + j for j in range(4)]
        near = [B[np.arange(n), np.minimum(b, K - 1)] * (b < K) for b in band]
        band = [np.minimum(b, K - 1) for b in band]
        at = lambda s, d: (names.index(s) * D + d)

        def price(ctl):
            total, ks, th = 0, {}, {s: B @ ctl[s] for s in names}
            for s in names:
                r, ks[s] = alone(s, th[s])
                total += (r ** 2).sum() + (ctl[s] * (stiff[s] @ ctl[s])).sum() + 6 * (relu(np.abs(B1 @ ctl[s]) / fast[s] - .8) ** 2).sum()
                if arms[s].rod:
                    total += (relu(np.linalg.norm(np.diff(tip(s, ks[s]), axis=0), axis=1) * rate / 100 - arms[s].fastest) ** 2).sum() / .49
            return total + ((together(ks) ** 2).sum() if both else 0), th

        cost, th = price(ctl)
        damp, h = 1e-2, 1e-4
        for _ in range(rounds):
            H, g = np.zeros((K, S * D, K, S * D)), np.zeros((K, S * D))

            def add(J, r, a):
                """A residual (sample, term) and its slope by the joints `a` of the same sample, into the normal equations."""
                cols = np.arange(a.start, a.stop)
                gg, gr = np.einsum("nma,nmb->nab", J, J), np.einsum("nma,nm->na", J, r)
                for bi, wi in zip(band, near):
                    np.add.at(g[:, a], bi, wi[:, None] * gr)
                    for bj, wj in zip(band, near):
                        np.add.at(H, (bi[:, None, None], cols[None, :, None], bj[:, None, None], cols[None, None, :]), (wi * wj)[:, None, None] * gg)

            here = {s: alone(s, th[s]) for s in names}
            ks = {s: here[s][1] for s in names}
            both0, Jb = together(ks) if both else None, []
            for s in names:
                r, k = here[s]
                J, Jt, t0, a = np.empty((n, r.shape[1], D)), np.empty((n, 3, D)), tip(s, k), slice(at(s, 0), at(s, 0) + D)
                for d in range(D):
                    q = th[s].copy()
                    q[:, d] += h
                    r1, k1 = alone(s, q)
                    J[..., d], Jt[..., d] = (r1 - r) / h, (tip(s, k1) - t0) / h
                    if both:
                        Jb.append((together({**ks, s: k1}) - both0) / h)
                add(J, r, a)
                g[:, a] += stiff[s] @ ctl[s]
                v = B1 @ ctl[s]
                over = relu(np.abs(v) / fast[s] - .8) * np.sign(v)
                for d in range(D):
                    j = at(s, d)
                    H[:, j, :, j] += stiff[s]
                    act = over[:, d] != 0
                    if act.any():
                        b = B1[act]
                        H[:, j, :, j] += 6 / fast[s][d] ** 2 * b.T @ b
                        g[:, j] += 6 / fast[s][d] * b.T @ over[act, d]
                if arms[s].rod:
                    step = np.diff(t0, axis=0)
                    far = np.linalg.norm(step, axis=1)
                    for i in np.flatnonzero(far * rate / 100 > arms[s].fastest):
                        e = step[i] / far[i] * rate / 100 / .7
                        line = np.zeros((K, S * D))
                        line[:, a] = np.outer(B[i + 1], e @ Jt[i + 1]) - np.outer(B[i], e @ Jt[i])
                        g += line * (far[i] * rate / 100 - arms[s].fastest) / .7
                        H += np.multiply.outer(line, line)
            if both:
                add(np.stack(Jb, -1), both0, slice(0, S * D))
            M, g = H.reshape(K * S * D, -1), g.ravel()
            size, won = np.diag(M).copy() + 1e-6, False
            for _ in range(6):
                go = np.linalg.solve(M + np.diag(damp * size), -g).reshape(K, S * D)
                new = {s: ctl[s] + go[:, at(s, 0):at(s, 0) + D] for s in names}
                now, th1 = price(new)
                if now < cost:
                    won, gain = True, (cost - now) / cost
                    ctl, cost, th, damp = new, now, th1, max(damp / 4, 1e-7)
                    break
                damp *= 6
            if not won or gain < 2e-4:
                break
        if say:
            print(f"  arms, {knots} knots a second: {cost / n:.3f}")
        return ctl, th

    if loop:
        stages = [(max(1, round(knots * loop)) / loop, rounds) for knots, rounds in stages]
    for knots, rounds in stages:
        ctl, ways = fit(knots, rounds, ways)
    full, off = _basis(t, ts[0], ts[-1], stages[-1][0]), {"joints": {}, "beyond": asked, "aside": []}
    for s, a in arms.items():
        th, here = full @ ctl[s], _Side(s, poses, a)
        k, g, deg = here.chain(th), here.g, np.degrees(th)
        for i, p in enumerate(poses):
            p.place(f"clavicle_{s}", p.R[rig.chest] @ rz(g * deg[i, 8]) @ ry(-g * deg[i, 9]))
            p.at[f"upperarm_{s}"] = p.at_point(f"clavicle_{s}", P[f"upperarm_{s}"])
            p.arm(s, k["W"][i], k["E"][i] - k["A"][i], k["H"][i] @ rig.hand[s].own.T)
            p.slant[s] = deg[i, 7]
        off[s] = [np.linalg.norm(spot(s, k, g_.what) - np.broadcast_to(np.asarray(g_.where, float), (N, 3)), axis=1) for g_ in a.spots]
        off["joints"][s] = th
        for g_ in a.ways:
            if isinstance(g_.what, str):
                miss = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", k["bar"], norm(np.broadcast_to(np.asarray(g_.where, float), (N, 3)))), -1, 1)))
                on = np.flatnonzero((miss > 30) & (np.broadcast_to(np.asarray(g_.much, float), (N,)) > .3))
                for r in np.split(on, np.flatnonzero(np.diff(on) > 6) + 1) if len(on) else []:
                    if len(r) >= .15 * RATE:
                        off["aside"].append((s, float(t[r[0]]), float(t[r[-1]]), float(miss[r].max())))
                        if say:
                            print(f"  note: what the {dict(l='left', r='right')[s]} hand holds points up to {miss[r].max():.0f} deg away from what you asked, {t[r[0]]:.2f}-{t[r[-1]]:.2f} s: the floor, the body or the wrist is in the way. Ask for a way that can be done")
    return off
