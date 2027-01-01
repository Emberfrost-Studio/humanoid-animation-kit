"""Several clips one after another as a game plays them: every joint turned from one clip into the next while both run on, the hips carried by the blended speed. Each clip can be clean and the body still snap where two of them meet.
chain() plays, over() lays a swing of the upper body over it, joins() measures each place where two meet; tools/sequence.py prints them."""
import numpy as np

from .blends import _mix
from .checks import hitches, long, tips
from .clip import Clip

ABOVE = {"neck": "chest", "head": "neck", "clavicle": "chest", "upperarm": "clavicle", "forearm": "upperarm", "hand": "forearm", "thigh": "pelvis", "calf": "thigh", "foot": "calf", "toe": "foot"}


def parents(c):
    """The part each part hangs on, by number; -1 for the hips. Always a smaller number."""
    out = []
    for n in c.parts:
        kind, _, end = n.partition("_")
        if n == "pelvis":
            out.append(-1)
        elif kind == "spine":
            out.append(c.part(f"spine_{int(end) - 1}") if end != "1" else c.part("pelvis"))
        elif kind == "neck" and end != "1":
            out.append(c.part(f"neck_{int(end) - 1}"))
        elif n == "head":
            out.append(max((c.part(p) for p in c.parts if p.startswith("neck_")), default=c.part("chest")))
        else:
            out.append(c.part(ABOVE[kind] if kind == "neck" or ABOVE[kind] in ("chest", "pelvis") else f"{ABOVE[kind]}_{end}"))
    return out


def _cut(c, start, seconds, fps, freeze=None):
    """`seconds` of a clip from `start` on, at fps. A loop goes round; anything else stands in its last pose when it is over, or from second `freeze` on."""
    s = start + np.arange(round(seconds * fps) + 1) / fps
    if freeze is not None:
        s = np.minimum(s, freeze)
    if c.loop:
        c = c.repeated(int(s[-1] * c.fps / (len(c) - 1)) + 2)
    out = c._seen(np.clip(s * c.fps, 0, len(c) - 1), lambda q: q - start)
    out.fps, out.loop = fps, False
    return out


def _holder(c, p):
    """The part a prop goes with: the hand that holds it, or the hips for one no hand holds."""
    return c.part(f"hand_{p['hand']}" if p["hand"] else "pelvis")


def _local(c, i, up):
    """One frame as turns and places against the part above; the hips against the world. Weapons against the hand that holds them."""
    A, at = c.A[i], c.at[i]
    R = [A[k] if u < 0 else A[u].T @ A[k] for k, u in enumerate(up)]
    x = [at[k] if u < 0 else A[u].T @ (at[k] - at[u]) for k, u in enumerate(up)]
    held = {}
    for n, p in c.props.items():
        H = _holder(c, p)
        held[n] = A[H].T @ p["R"][i], A[H].T @ (p["at"][i] - at[H])
    return R, x, held, {b: v[i] for b, v in c.fingers.items()}


def _write(like, frames, up, fps, props):
    """A clip from such frames. A weapon a clip does not know stays in the hand as it was."""
    c = Clip()
    c.__dict__.update(like.__dict__)
    c.fps, c.loop, c.events, c.down = fps, False, {}, {}
    c.A, c.at = np.zeros((len(frames), len(up), 3, 3)), np.zeros((len(frames), len(up), 3))
    for i, (R, x, _, _) in enumerate(frames):
        for k, u in enumerate(up):
            c.A[i, k] = R[k] if u < 0 else c.A[i, u] @ R[k]
            c.at[i, k] = x[k] if u < 0 else c.at[i, u] + c.A[i, u] @ x[k]
    c.fingers = {b: np.array([f[3][b] for f in frames]) for b in frames[0][3]}
    c.props = {}
    for n, p in props.items():
        last, H = next(f[2][n] for f in frames if n in f[2]), _holder(c, p)
        R, at = [], []
        for i, f in enumerate(frames):
            last = f[2].get(n, last)
            R.append(c.A[i, H] @ last[0]), at.append(c.at[i, H] + c.A[i, H] @ last[1])
        c.props[n] = {**p, "R": np.array(R), "at": np.array(at)}
    return c


def _blend(a, b, w):
    held = {**a[2], **b[2], **{n: (_mix(a[2][n][0], b[2][n][0], w), a[2][n][1] * (1 - w) + b[2][n][1] * w) for n in a[2] if n in b[2]}}
    fingers = {n: (v := a[3][n] * (1 - w) + b[3][n] * w) / max(np.linalg.norm(v), 1e-9) for n in a[3] if n in b[3]}
    return [_mix(p, q, w) for p, q in zip(a[0], b[0])], [p * (1 - w) + q * w for p, q in zip(a[1], b[1])], held, fingers


def share(n, soft=False):
    """How much of the new clip shows, over the n frames of a fade. Evenly, as engines do by themselves; soft: it starts and stops gently."""
    x = np.linspace(0, 1, n + 1) if n else np.ones(1)
    return x * x * (3 - 2 * x) if soft else x


def chain(parts, fps=60, soft=False, freeze=False, in_place=False):
    """parts: [(clip, from, to, fade)], seconds in the clip's own time and how long the game blends into it. (the whole as one clip, [dict(name, start, stop, own)] where they meet; own: what each clip does there by itself).
    The blend into the next begins at `to`; the old clip runs on under it, or stands still (freeze: a game that stops the action first).
    in_place: every clip plays round one fixed point, as a game does with a man who does not walk; his hips are blended from place to place. Otherwise he is carried on by the blended speed."""
    first = parts[0][0]
    for c, *_ in parts:
        if c.parts != first.parts or c.rig_name != first.rig_name:
            raise ValueError(f"{c.name} was written on another rig ({c.rig_name}) than {first.name} ({first.rig_name}): bring them onto one first")
    up, frames, go, down, meet, props = parents(first), [], [], {"l": [], "r": []}, [], {}
    old = None
    for k, (c, start, to, fade) in enumerate(parts):
        after = parts[k + 1][3] if k + 1 < len(parts) else 0
        n, most = round(fade * fps) if k else 0, round((to - start) * fps)
        if k and most < n:
            raise ValueError(f"{c.name} plays {to - start:.2f} s, shorter than the {fade:.2f} s of the blend into it")
        new = _cut(c, start, to - start + after, fps, to if freeze else None)
        hips, planted = new.place("pelvis"), {s: new.down.get(s, np.zeros(len(new), bool)) for s in "lr"}
        by_itself = jolts(new)
        props.update({m: p for m, p in c.props.items() if m not in props})
        w = share(n, soft) if k else np.ones(0)
        if k:
            meet.append(dict(name=f"{parts[k - 1][0].name} > {c.name}", start=len(frames) / fps, stop=(len(frames) + n) / fps, own=_both(old_jolts, most_old, by_itself, n)))
        for i in range(most + (k + 1 == len(parts))):
            f, speed = _local(new, i, up), (hips[min(i + 1, len(hips) - 1)] - hips[min(i + 1, len(hips) - 1) - 1]) * [1, 0, 1] if len(hips) > 1 else np.zeros(3)
            on = {s: bool(planted[s][i]) for s in "lr"}
            if k and i < n:
                clip, was, base = old
                j = min(base + i, len(clip) - 1)
                f, speed = _blend(_local(clip, j, up), f, w[i]), (1 - w[i]) * was[min(j, len(was) - 1)] + w[i] * speed if len(was) else w[i] * speed
                on = {s: on[s] and bool(old_down[s][j]) for s in "lr"}
            frames.append(f), go.append(speed)
            for s in "lr":
                down[s].append(on[s])
        old, old_down, old_jolts, most_old = (new, np.diff(hips, axis=0) * [1, 0, 1], most), planted, by_itself, most
    whole = _write(first, frames, up, fps, props)
    whole.down, whole.name = {s: np.array(v) for s, v in down.items()}, "sequence"
    if in_place:
        return whole, meet
    x = whole.place("pelvis").copy() * [1, 0, 1]
    way = x[0] + np.vstack([np.zeros(3), np.cumsum(go[:-1], axis=0)]) - x
    whole.at += way[:, None]
    for p in whole.props.values():
        p["at"] = p["at"] + way
    return whole, meet


def over(c, top, start, to, at, fade_in=.15, fade_out=.2, base="spine_1", soft=False, freeze=False):
    """A clip of the upper body laid over c from second `at` on, as a game does with a swing while the legs walk: every part from `base` up. (clip, the two places where it comes and goes)."""
    up, fps = parents(c), c.fps
    n, a, b = round((to - start + fade_out) * fps), round(fade_in * fps), round(fade_out * fps)
    first, mine = round(at * fps), {c.part(base)}
    if first + n >= len(c):
        raise ValueError(f"{top.name} ends after the sequence below it does")
    for k, u in enumerate(up):
        if u in mine:
            mine.add(k)
    new, frames = _cut(top, start, to - start + fade_out, fps, to if freeze else None), [_local(c, i, up) for i in range(len(c))]
    w = np.ones(n + 1)
    w[:a + 1], w[n - b:] = share(a, soft), 1 - share(b, soft)
    for i in range(n + 1):
        f, g = frames[first + i], _local(new, i, up)
        m = _blend(f, g, w[i])
        frames[first + i] = ([m[0][k] if k in mine else f[0][k] for k in range(len(up))], f[1], m[2], m[3])
    out = _write(c, frames, up, fps, {**top.props, **c.props})
    out.down, out.events, out.name = c.down, c.events, c.name
    J, K = jolts(c), jolts(new)
    part = lambda i, m: {p: np.maximum(_around(J[p], first + i, m), _around(K[p], i, m)) for p in J if p in K}
    return out, [dict(name=f"{top.name} comes", start=at, stop=at + a / fps, own=part(0, a)), dict(name=f"{top.name} goes", start=at + (n - b) / fps, stop=at + n / fps, own=part(n - b, b))]


POINTS = {"hips": "pelvis", "head": "head", **{f"{side} {n}": f"{b}_{s}" for s, side in (("l", "left"), ("r", "right")) for n, b in (("elbow", "forearm"), ("hand", "hand"), ("knee", "calf"), ("foot", "foot"))}}


def jolts(c):
    """{point: (frame,) how much its step changes there from one frame to the next, cm at 60 frames a second}. Limbs and a long weapon's tip against the hips, the hips themselves as they are."""
    hips, out = c.place("pelvis"), {}
    far = tips(c)
    for n, x in {**{n: c.place(b) for n, b in POINTS.items()}, **{f"{n} tip": far[f"{n} tip"] for n, p in c.props.items() if long(p)}}.items():
        x = x - (0 if n == "hips" else hips)
        a = np.linalg.norm(np.diff(x, 2, axis=0), axis=1) * (c.fps / 60) ** 2
        out[n] = np.r_[0, a, 0]
    return out


def _around(a, i, n):
    """a from one frame before i to one after i + n, each the most of it and its two neighbours; 0 outside."""
    a = np.pad(a, (3, 3 + max(0, i + n + 6 - len(a))))
    return np.array([a[k - 1:k + 2].max() for k in range(i + 2, i + n + 5)])


def _both(old, i, new, n):
    return {p: np.maximum(_around(old[p], i, n), _around(new[p], 0, n)) for p in new if p in old}


MOST = {"hips": .5, "head": .8}                                # cm; limbs 1.5. Set between joins that are in step (walk into a brisker walk: .1, .1, .7) and ones that are not (half a step off: hands 2.6, knees 2.4, feet 4.8). No director has judged them yet
LIMB, TIP, SLIDE = 1.5, 3., 7.                               # feet: 6 at most where a walk changes its pace in step, from 20 on out of step


def most(point):
    return MOST.get(point, TIP if point.endswith(" tip") else LIMB)


def joins(c, meet):
    """For each place where two clips meet: dict(name, start, stop, jolts=[(point, cm more than either clip does there by itself, second)], hitches as in checks, slide={foot: cm it moves while both clips have it planted}, wrong=how many are over)."""
    out, J, H = [], jolts(c), hitches(c)
    for m in meet:
        i, n = round(m["start"] * c.fps), round((m["stop"] - m["start"]) * c.fps)
        more = {p: _slice(a, i, n) - m["own"][p] for p, a in J.items() if p in m["own"]}
        row = dict(name=m["name"], start=m["start"], stop=m["stop"], slide={})
        row["jolts"] = sorted(((p, float(x.max()), (i - 1 + int(np.argmax(x))) / c.fps) for p, x in more.items()), key=lambda r: -r[1] / most(r[0]))
        row["hitches"] = [h for h in H if m["stop"] > m["start"] and m["start"] - .03 <= h[2] <= m["stop"] + .03]
        for s in "lr":
            a, b = max(0, i - 1), i + n + 1
            on, x, far = c.down.get(s, np.zeros(len(c), bool))[a:b], c.place(f"toe_{s}")[a:b] * [1, 0, 1], 0.
            at = np.flatnonzero(on)
            for r in np.split(at, np.flatnonzero(np.diff(at) > 1) + 1) if len(at) else []:
                far = max(far, float(np.linalg.norm(x[r] - x[r[0]], axis=1).max()))
            row["slide"][s] = far
        row["wrong"] = sum(v > most(p) for p, v, _ in row["jolts"]) + len(row["hitches"]) + sum(v > SLIDE for v in row["slide"].values())
        out.append(row)
    return out


def _slice(a, i, n):
    return np.pad(a, 3)[i + 2:i + n + 5]
