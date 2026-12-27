"""Finds a hand's way when you only know where it begins and ends: a sword off the back, a bottle from the belt, a haft carried round the head. The solver (flow.solve) follows a way you give it and bends everything else to get
there; if no arm can go that way, no goal weight helps. hand_way() looks for one that an arm can go: joints inside their limits, elbow on its own side, clear of head, trunk, legs and what else is in the way, short and even.

    way = hand_way(rig, "r", first, last, rod=(-14, 78, 3), straight=14)
    p.arms({"r": follow(p, "r", [(way, progress, 0)], rod=((-14, 78, 2.5),))})      # progress: 0 to 1, a number a sample (curves.key): the timing is yours

Everything here is in the chest's axes (left, up, forward; cm) from the middle between the shoulders, as Performance.from_chest takes it, for an upright body. Example: examples/draw/draw.py. Needs only numpy."""
from dataclasses import dataclass

import numpy as np

from .arms import LIMITS, angles, norm
from .flow import Arm, Goal, _open


def best(cost, start, size, rounds=1000, seed=1, many=32):
    """The lowest of cost(rows of guesses) -> a number a row, looked for around `start` with steps of about `size` (CMA-ES: it learns which numbers go together). For anything with 5 to 60 numbers and no slope. (x, cost). Same input, same answer."""
    rng, m, n = np.random.default_rng(seed), np.array(start, float), len(start)
    size = np.broadcast_to(np.asarray(size, float), (n,))
    w = np.log(many / 2 + .5) - np.log(np.arange(1, many // 2 + 1))
    w /= w.sum()
    mu = 1 / (w ** 2).sum()
    cs, cc, c1 = (mu + 2) / (n + mu + 5), 4 / (n + 4), 2 / ((n + 1.3) ** 2 + mu)
    cm = min(1 - c1, 2 * (mu - 2 + 1 / mu) / ((n + 2) ** 2 + mu))
    C, step, ps, pc, won = np.eye(n), .5, np.zeros(n), np.zeros(n), (np.inf, m)
    for i in range(rounds):
        if step < 1e-3:
            break
        if i % 5 == 0:
            root, B = np.linalg.eigh((C + C.T) / 2)
            root = np.sqrt(root.clip(1e-12))
        y = (rng.standard_normal((many, n)) * root) @ B.T
        x = m + step * y * size
        price = cost(x)
        order = np.argsort(price)
        if price[order[0]] < won[0]:
            won = (float(price[order[0]]), x[order[0]].copy())
        y = y[order[:many // 2]]
        go = w @ y
        m = m + step * go * size
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mu) * (B @ ((B.T @ go) / root))
        pc = (1 - cc) * pc + np.sqrt(cc * (2 - cc) * mu) * go
        C = (1 - c1 - cm) * C + c1 * np.outer(pc, pc) + cm * (y.T * w) @ y
        step *= np.exp((np.linalg.norm(ps) / np.sqrt(n) - 1) * cs / (1 + cs))
    return won[1], won[0]


@dataclass
class Way:
    fist: np.ndarray
    bar: np.ndarray
    edge: np.ndarray
    elbow: np.ndarray
    wrist: np.ndarray
    hand: np.ndarray                                    # the hand's axes (fingers, thumb side, palm) as columns
    grip: tuple                                         # bar and edge in the hand's own axes, as they were given
    over: dict                                          # {joint's way: (degrees over what a body can do, progress where)}; empty is what you want. At 0 or 1: change that end pose, no way there can help
    gaps: dict                                          # {what: the least air between it and rod, hand or forearm, cm}
    cost: float

    def at(self, progress):
        """(fist, bar, edge, elbow) rows for a progress of 0 to 1 a sample; even in the room, so your curve alone makes the speed."""
        u = np.linspace(0, 1, len(self.fist))
        rows = lambda v: _read(v, np.clip(progress, 0, 1), u)
        return rows(self.fist), norm(rows(self.bar)), norm(rows(self.edge)), rows(self.elbow)


def _read(v, at, u):
    return np.column_stack([np.interp(at, u, c) for c in v.reshape(len(v), -1).T]).reshape(len(at), *v.shape[1:])


def follow(p, s, parts, much=1.5, **more):
    """The Arm that goes these ways, for Performance.arms({s: follow(...)}). parts: ((Way, progress rows, from second), ...) one after the other; progress runs from 0 to 1 (curves.key), so it alone makes the speed.
    much: how firmly, a number or rows: 6-8 where the hand must be exactly there, at a hilt. more: anything else of Arm (rod, fastest, calm, ...)."""
    kinds = {n: None for n in ("fist", "bar", "edge", "elbow", "wrist", "hand")}
    for way, progress, start in parts:
        u, on = np.linspace(0, 1, len(way.fist)), p.t >= start
        for n in kinds:
            v = _read(getattr(way, n), np.clip(progress, 0, 1), u)
            kinds[n] = v if kinds[n] is None else np.where(on.reshape(-1, *[1] * (v.ndim - 1)), v, kinds[n])
    chest = p.turned("chest", (1, 0, 0)), p.turned("chest", (0, 1, 0)), p.turned("chest", (0, 0, 1))
    C = np.stack(chest, -1)
    hand = np.linalg.svd(kinds["hand"])
    hand, much = C @ hand[0] @ hand[2], np.broadcast_to(np.asarray(much, float), len(p.t))
    bar, edge = parts[0][0].grip
    turned = lambda v: np.einsum("nij,nj->ni", C, norm(v))
    return Arm(spots=[Goal(0, p.from_chest(kinds["fist"]), much)], ways=[Goal("bar", turned(kinds["bar"]), much), Goal(edge, turned(kinds["edge"]), .7 * much)], elbow=[Goal(None, p.from_chest(kinds["elbow"]), 1.)],
               bar=bar, begin=(p.from_chest(kinds["elbow"]), p.from_chest(kinds["wrist"]), hand), **more)


def _spline(knots, u):
    """Rows of weights: a natural cubic spline through values at `knots`, read at u."""
    n, h = len(knots), np.diff(knots)
    A, B = np.eye(n), np.zeros((n, n))
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        B[i, i - 1:i + 2] = 6 / h[i - 1], -6 / h[i - 1] - 6 / h[i], 6 / h[i]
    M = np.linalg.solve(A, B)
    i = np.clip(np.searchsorted(knots, u, "right") - 1, 0, n - 2)
    a, b, e = ((knots[i + 1] - u) / h[i])[:, None], ((u - knots[i]) / h[i])[:, None], np.eye(n)
    return a * e[i] + b * e[i + 1] + ((a ** 3 - a) * M[i] + (b ** 3 - b) * M[i + 1]) * h[i][:, None] ** 2 / 6


def hand_way(rig, s, first, last, bar=(0, 1, 0), rod=(-14, 78, 3.), edge=(1, 0, 0), sides=(), keep=(), via=None, straight=0., girth=1., rounds=1500, seed=1, samples=36):
    """A Way for hand s. first, last: (fist, the way the bar points, the way `edge` looks; None there: the arm chooses how the hand sits round the bar). bar, edge: these two in the hand's own axes, as for flow.Arm. rod: (from, to, thickness) up the bar.
    sides: ((side, up, thickness), ...): points of the held thing beside its line, cm from the fist (a cross guard: (10, 4, 2), (-10, 4, 2)). keep: ((a, b, radius), ...): what else is in the way (a helmet's horn, a shoulder plate,
    a shield on the back). via: your own idea of the way, a list of (fist, bar, edge); without it three points on an arc round the shoulder. straight: the first cm go along the bar itself, as out of a sheath. girth: how thick the
    body is. What touches at the start or the end (a sword on the back does) may touch as much on the way, no more."""
    g, tall = 1 if s == "l" else -1, rig.J["head_tip"] - rig.pivot["head"]
    a, b, S = rig.upper, rig.fore, rig.pivot[f"upperarm_{s}"] - rig.shoulders
    P = {n: rig.pivot[n] - rig.shoulders for n in ("pelvis", "head", rig.chest, "thigh_l", "thigh_r", "foot_l", "foot_r")}
    solid = {"head": (P["head"] + .1 * tall, P["head"] + .62 * tall, 10.5), "chest": (P[rig.chest], np.array([0, -6., 0]), 14 * girth), "belly": (P["pelvis"] + [0, 2, 0], P[rig.chest], 14.5 * girth),
             **{f"leg_{x}": (P[f"thigh_{x}"], P[f"foot_{x}"], 8 * girth) for x in "lr"}, **{f"keep {i}": tuple(k) for i, k in enumerate(keep)}}
    ground = -float(rig.shoulders[1])
    bar, look = norm(np.array(bar, float)), norm(np.array(edge, float))
    square = norm(look - bar * (look @ bar))                                      # a bar that lies aslant is not at right angles to the fingers
    own = np.stack([np.cross(bar, square) * g, bar, square], -1)                  # side, along, edge in the hand's axes; a right hand's own axes are mirrored
    out_ = np.array([g * 1., 0, 0])
    fix = lambda q: np.concatenate([np.asarray(q[0], float) / 10, norm(np.asarray(q[1], float)), norm(np.asarray(q[2], float)), norm(np.array([g * .5, -.8, -.2]))])      # fist in dm, so that all numbers are about 1
    def seat(q):
        """How the hand sits round the bar at one end, if you left that open: the turn and elbow that ask least of the joints."""
        if q[2] is not None:
            return q
        f, y = np.asarray(q[0], float), norm(np.asarray(q[1], float))
        x0 = norm(np.cross(y, [0, 0, 1.] if abs(y[2]) < .8 else [1., 0, 0]))
        z0, turn, round_ = np.cross(x0, y), *(v.ravel() for v in np.meshgrid(np.radians(np.arange(0, 360, 10)), np.radians(np.arange(0, 360, 15))))
        e = np.cos(turn)[:, None] * x0 + np.sin(turn)[:, None] * z0
        R = np.stack([np.cross(np.broadcast_to(y, e.shape), e), np.broadcast_to(y, e.shape), e], -1)
        H = R @ own.T
        w = f - H @ rig.hand[s].fist
        S_ = S + np.clip(w[:, 1:2] + 12, 0, 30) * np.array([-g * .05, .15, 0])
        d = np.linalg.norm(w - S_, axis=-1, keepdims=True)
        ax, dc = (w - S_) / d, d.clip(abs(a - b) + 4, .985 * (a + b))
        p = norm(np.cross(ax, [0, 0, 1.]))
        pole = np.cos(round_)[:, None] * p + np.sin(round_)[:, None] * np.cross(ax, p)
        h = (a * a - b * b + dc * dc) / (2 * dc)
        E = S_ + ax * h + pole * np.sqrt((a * a - h * h).clip(4))
        J = angles(s, np.broadcast_to(np.eye(3), H.shape), S_, E, w, H[..., 0], H[..., 1], H[..., 2])
        cost = 25 * _open(S_, E, w, np.tile([g * 1., 0, 0], (len(H), 1)), g).ravel() ** 2 + 3 * (np.maximum(d[:, 0] - .95 * (a + b), 0) ** 2 + np.maximum(.47 * (a + b) - d[:, 0], 0) ** 2)
        for way, v in J.items():
            if "elbow, turned" not in way:
                easy, most = LIMITS[way]
                cost = cost + np.maximum(v - easy, 0) ** 2 / 100 + np.maximum(v - most + 4, 0) ** 2 / 4
        return q[0], q[1], e[int(np.argmin(cost))]

    free = [q[2] is None for q in (first, last)]                              # an open turn starts at its best and stays free on the way
    first, last = seat(first), seat(last)
    A, Z = fix(first), fix(last)
    if via is None:
        via = []
        for u in (.25, .5, .75):
            q = A * (1 - u) + Z * u
            away = q[:3] * 10 - S
            q = q + np.concatenate([(norm(away + [g * 6, 6, 4]) * max(0, 30 - np.linalg.norm(away)) / 10), np.zeros(9)])
            via.append((q[:3] * 10, q[3:6], q[6:9]))
    guess = np.concatenate([fix(v) for v in via] + [A[9:], Z[9:], [0, 0]])
    n, k = samples, len(via) + 2
    W = _spline(np.linspace(0, 1, k), np.linspace(0, 1, n))
    up, u = np.linspace(rod[0], rod[1], 9), np.linspace(0, 1, samples)[None]

    def lay(x):
        """Guesses -> everything along the way, (guess, sample, ...)."""
        m = len(x)
        keys = np.concatenate([np.tile(A, (m, 1, 1)), x[:, :-8].reshape(m, k - 2, 12), np.tile(Z, (m, 1, 1))], 1)
        keys[:, 0, 9:], keys[:, -1, 9:] = x[:, -8:-5], x[:, -5:-2]
        for i, q, turn in ((0, A, x[:, -2:-1]), (-1, Z, x[:, -1:])):
            if free[i]:
                keys[:, i, 6:9] = np.cos(turn) * q[6:9] + np.sin(turn) * np.cross(q[3:6], q[6:9])
        rows = np.einsum("nk,mkd->mnd", W, keys)
        fist, y, e, pole = rows[..., :3] * 10, norm(rows[..., 3:6]), rows[..., 6:9], rows[..., 9:]
        e = norm(e - y * (e * y).sum(-1, keepdims=True))
        R = np.stack([np.cross(y, e), y, e], -1)
        H = R @ own.T
        w = fist - H @ rig.hand[s].fist
        A_ = S + np.clip(w[..., 1:2] + 12, 0, 30) * np.array([-g * .05, .15, 0])       # the collar bone lifts with a raised hand
        d = np.linalg.norm(w - A_, axis=-1, keepdims=True)
        ax, dc = (w - A_) / d, d.clip(abs(a - b) + 4, .985 * (a + b))
        pole = norm(pole - ax * (pole * ax).sum(-1, keepdims=True))
        h = (a * a - b * b + dc * dc) / (2 * dc)
        return fist, R, H, w, A_, A_ + ax * h + pole * np.sqrt((a * a - h * h).clip(4)), d[..., 0]

    def far(p, one):
        p0, p1, r = one
        v = p1 - p0
        t = np.clip(((p - p0) @ v) / max(v @ v, 1e-9), 0, 1)
        return np.linalg.norm(p - p0 - t[..., None] * v, axis=-1) - r

    def judge(x, tell=False):
        fist, R, H, w, A_, E, d = lay(x)
        m, flat = len(x), lambda v: v.reshape(-1, *v.shape[2:])
        C = np.broadcast_to(np.eye(3), (m * n, 3, 3))
        J, price, over = angles(s, C, flat(A_), flat(E), flat(w), flat(H[..., 0]), flat(H[..., 1]), flat(H[..., 2])), np.zeros(m), {}
        relu = lambda v: np.maximum(v, 0)
        for way, v in J.items():
            if "elbow, turned" in way:
                continue
            easy, most = LIMITS[way]
            v = v.reshape(m, n)
            price += (relu(v - easy) ** 2).mean(1) / 100 + 8 * (relu(v - most + 4) ** 2).mean(1)                 # cheaper, and a short way with a broken wrist wins
            if tell and v.max() > most + 1:
                over[way] = (float(v.max() - most), float(v[0].argmax() / (n - 1)))
        price += 25 * (_open(flat(A_), flat(E), flat(w), np.tile(out_, (m * n, 1)), g).reshape(m, n) ** 2).mean(1)
        price += 3 * (relu(d - .95 * (a + b)) ** 2 + relu(.47 * (a + b) - d) ** 2).mean(1)                 # neither stretched nor folded shut: near its own shoulder a wrist throws the elbow about
        line = fist[:, :, None] + R[:, :, None, :, 1] * up[None, None, :, None]
        beside = [(fist + R[..., 0] * x_ + R[..., 1] * y_)[:, :, None] for x_, y_, _ in sides]
        gaps = {}
        for name, one in solid.items():
            for what, p, thick, air in [("rod", line, rod[2], 2.)] + [("side", q, sides[i][2], 1.) for i, q in enumerate(beside)]:
                free = far(p, one).min(-1) - thick
                need = np.minimum(free[:, :1], air) * (1 - u) + np.minimum(free[:, -1:], air) * u
                price += 2 * (relu(need - free) ** 2).mean(1)
                if tell:
                    gaps[f"{name} - {what}"] = float((free - np.minimum(need, 0)).min())
            if name in ("head", "chest") or name.startswith("keep"):
                arm = np.stack([(E * .6 + w * .4), (E * .25 + w * .75), w], 2)
                free = far(arm, one).min(-1) - 4
                need = np.minimum(1., np.minimum(free[:, :1], free[:, -1:]))
                price += 2 * (relu(need - free) ** 2).mean(1)
                if tell:
                    gaps[f"{name} - arm"] = float(free.min())
        price += 2 * (relu(ground + 3 - line[..., 1].min(-1)) ** 2).mean(1)
        if straight:                                                              # out of the sheath along its own line
            gone = fist - fist[:, :1]
            along = R[:, :1, :, 1]
            aside = gone - along * (gone * along).sum(-1, keepdims=True)
            early = np.linalg.norm(gone, axis=-1) < straight
            price += (early * ((aside ** 2).sum(-1) * .5 + 400 * relu(.99 - (R[..., 1] * along).sum(-1)))).mean(1)
        for v in (w, E):
            price += 3 * (np.diff(v, 3, axis=1) ** 2).sum(-1).mean(1) + .02 * np.linalg.norm(np.diff(v, axis=1), axis=-1).sum(1)
        tip = fist + R[..., 1] * rod[1]
        price += .012 * np.linalg.norm(np.diff(tip, axis=1), axis=-1).sum(1) + 60 * (np.diff(H, 2, axis=1) ** 2).sum((-1, -2)).mean(1) * n
        bend = J["elbow, bent"].reshape(m, n)
        price += .5 * (np.diff(bend, 3, axis=1) ** 2).mean(1)
        return (price, over, gaps, (fist, R, E, w, H)) if tell else price

    # one start always ends in the same dead end, whatever the seed: begin six ways (wide round the outside, in front, over the top, the hand turned either way), go on with the best
    size, tries = np.array(([.7] * 3 + [.35] * 9) * (k - 2) + [.35] * 8), []
    for i, (push, turn) in enumerate((((0, 0, 0), 0), ((g * 10, 0, 0), .8), ((g * 5, 0, 15), -.8), ((0, 0, 15), .8), ((0, 15, 5), -.8), ((g * 10, 10, 10), 0))):
        x = guess.copy()
        x[:-8].reshape(k - 2, 12)[:, :3] += np.array(push) / 10
        x[-2:] = turn * free[0], turn * free[1]
        tries.append(best(judge, x, size, rounds // 12, seed + i))
    x, _ = best(judge, min(tries, key=lambda q: q[1])[0], size * .5, rounds // 2, seed)
    price, over, gaps, (fist, R, E, w, H) = judge(x[None], True)
    size_of = np.linalg.norm(np.diff(fist[0], axis=0), axis=1) * .5 + np.linalg.norm(np.diff(fist[0] + R[0][..., 1] * rod[1] * .6, axis=0), axis=1) * .5
    along = np.concatenate([[0], np.cumsum(size_of)])
    even = lambda v: _read(v, np.linspace(0, along[-1], 4 * n), along)
    return Way(even(fist[0]), norm(even(R[0][..., 1])), norm(even(H[0] @ look)), even(E[0]), even(w[0]), even(H[0]), (tuple(bar), tuple(look)), over, gaps, float(price[0]))
