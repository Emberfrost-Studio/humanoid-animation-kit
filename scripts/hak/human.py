"""Real people as the yardstick: joint curves of a step, from any source, their normal range, and where a clip leaves it.

    move = of_bvh("me.bvh")  |  of_table("me.csv")  |  of_clip(Clip.load("walk.npz"))       places of the joints, or straight away their angles
    s = steps(move)                                                                         every step of it: 51 rows from one foot's contact to its next
    figures = summary(s)                                                                    middle and range of every curve; save() and load() keep it as JSON
    against(of_clip(clip), figures)                                                         where in the step the clip is outside, and by how much

Joints by places only, so any skeleton will do, and no bone's rest pose matters. Lengths are in legs (hip to knee to ankle = 1), so any body will do. Both legs count as one: a right step is a left one mirrored."""
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SPOTS = [f"{p}_{s}" for p in ("thigh", "calf", "foot", "toe", "upperarm", "forearm", "hand") for s in "lr"]      # hip, knee, ankle, ball of the foot, shoulder, elbow, wrist
ROWS = 51                                                               # places in a step, 0 = the foot lands, 50 = it lands again
# what is measured, in words: degrees, or (last seven) leg lengths. "ahead" is where he faces, "out" away from the middle, "toward" this leg's side
ANGLES = ("thigh ahead", "thigh out", "knee bent", "foot toes down", "hips turned ahead", "hips dropped", "trunk leans ahead", "trunk leans toward", "shoulders turned ahead", "arm ahead", "arm out", "elbow bent")
LENGTHS = ("hip height", "hips toward", "knee height", "ankle height", "toe height", "ankle ahead of hip", "ankle out of hip")
OF_BVH = {"thigh": "UpLeg|UpperLeg|Thigh|Hip", "calf": "LowLeg|LowerLeg|Leg|Shin|Calf|Knee", "foot": "Foot|Ankle", "toe": "ToeBase|Toe|Ball", "upperarm": "UpperArm|Arm|Shoulder", "forearm": "ForeArm|LowerArm|LowArm|Elbow", "hand": "Hand|Wrist"}


def _euler(kind, d):
    c, s, o, z = np.cos(np.radians(d)), np.sin(np.radians(d)), np.ones(len(d)), np.zeros(len(d))
    rows = dict(X=(o, z, z, z, c, -s, z, s, c), Y=(c, z, s, z, o, z, -s, z, c), Z=(c, -s, z, s, c, z, z, z, o))[kind]
    return np.stack(rows, -1).reshape(-1, 3, 3)


def read_bvh(path):
    """({joint: (frame, 3) its place}, frames a second) of a BVH file, as it stands there."""
    head, body = Path(path).read_text(encoding="utf-8", errors="replace").split("MOTION", 1)
    names, up, offset, channels, stack, now = [], [], [], [], [], None
    for w in (line.split() for line in head.splitlines()):
        if not w:
            continue
        if w[0] in ("ROOT", "JOINT", "End"):
            names.append(" ".join(w[1:]) if w[0] != "End" else names[stack[-1]] + " end"), up.append(stack[-1] if stack else -1), offset.append(np.zeros(3)), channels.append([])
            now = len(names) - 1
        elif w[0] == "{":
            stack.append(now)
        elif w[0] == "}":
            stack.pop()
        elif w[0] == "OFFSET":
            offset[stack[-1]] = np.array(w[1:4], float)
        elif w[0] == "CHANNELS":
            channels[stack[-1]] = w[2:]
    count, step = int(re.search(r"Frames:\s*(\d+)", body)[1]), float(re.search(r"Frame Time:\s*(\S+)", body)[1])
    rows = np.array(body.split("Frame Time:", 1)[1].split()[1:], float).reshape(count, -1)
    if rows.shape[1] != sum(map(len, channels)):
        raise ValueError(f"{path}: {rows.shape[1]} numbers a frame, but the skeleton asks for {sum(map(len, channels))}")
    R, at, k = [], [], 0
    for up_, off, ch in zip(up, offset, channels):
        move, turn = np.tile(off, (count, 1)), np.tile(np.eye(3), (count, 1, 1))
        if any(c.endswith("position") for c in ch):                     # where a joint has places of its own they stand instead of its offset
            move = np.zeros((count, 3))
        for c in ch:
            if c.endswith("position"):
                move[:, "XYZ".index(c[0])] = rows[:, k]
            else:
                turn = turn @ _euler(c[0], rows[:, k])
            k += 1
        at.append(move if up_ < 0 else at[up_] + np.einsum("nij,nj->ni", R[up_], move))
        R.append(turn if up_ < 0 else R[up_] @ turn)
    return dict(zip(names, at)), 1 / step


def guess_names(names):
    """{spot: joint} for the usual ways to name a skeleton. Print it and look: a wrong knee makes wrong figures."""
    out = {}
    for spot, words in OF_BVH.items():
        for s, side in (("l", r"(?:left|l)"), ("r", r"(?:right|r)")):
            for word in words.split("|"):
                hit = [n for n in names if re.fullmatch(rf"(?:.*:)?(?:{side}[_. ]?{word}|{word}[_. ]?{side})", n, re.I) and n not in out.values()]
                if hit:
                    out[f"{spot}_{s}"] = hit[0]
                    break
    return out


def of_bvh(path, names=None, first=0, last=None):
    """first, last: the pictures to use (recordings often begin in a T-pose). names: {"thigh_l": "LeftHip", ...} for joints that are called something unusual; the rest is guessed."""
    at, fps = read_bvh(path)
    names = guess_names(at) | (names or {})
    lost = [s for s in SPOTS if names.get(s) not in at]
    if lost:
        raise ValueError(f"{path}: no joint found for {', '.join(lost)}; say which with names. It has: {', '.join(at)}")
    return SimpleNamespace(fps=fps, at={s: at[names[s]][first:last] for s in SPOTS}, names=names, loop=False)


def of_clip(c):
    return SimpleNamespace(fps=c.fps, at={s: c.place(s) for s in SPOTS}, loop=c.loop)


def of_table(path, visible="l"):
    """The neutral table: a CSV with a head line and a row a picture. Column "second"; then either places, "thigh_l x", "thigh_l y", "thigh_l z" and so on (any unit, y up), or curves by the names in ANGLES and
    LENGTHS with the side behind them, "knee bent l", and the columns "down l", "down r" (1 = that foot is on the floor). A film from the side gives curves of one leg: the others may be missing."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    head, rows = [h.strip().strip('"') for h in lines[0].split(",")], np.array([[float(x) if x.strip() else np.nan for x in r.split(",")] for r in lines[1:] if r.strip()])
    col = dict(zip(head, rows.T))
    fps = 1 / np.median(np.diff(col["second"]))
    if f"thigh_{visible} x" in col:
        return SimpleNamespace(fps=fps, at={s: np.column_stack([col[f"{s} {a}"] for a in "xyz"]) for s in SPOTS}, loop=False)
    known = {f"{n} {s}" for n in ANGLES + LENGTHS for s in "lr"} | {"second", "down l", "down r", "speed"}
    if set(col) - known:
        raise ValueError(f"{path}: unknown columns {sorted(set(col) - known)}; known are {sorted(known)}")
    return SimpleNamespace(fps=fps, curves={s: {n: col[f"{n} {s}"] for n in ANGLES + LENGTHS if f"{n} {s}" in col} for s in "lr"}, down={s: col[f"down {s}"] > .5 for s in "lr" if f"down {s}" in col}, speed=col.get("speed"), loop=False)


def _soft(x, n):
    """Smoothing over about n rows, without lag."""
    if n < .3:
        return x
    k = np.exp(-.5 * (np.arange(-int(3 * n) - 1, int(3 * n) + 2) / n) ** 2)
    pad = len(k) // 2
    full = np.concatenate([2 * x[:1] - x[pad:0:-1], x, 2 * x[-1:] - x[-2:-pad - 2:-1]]) if len(x) > pad + 1 else np.concatenate([np.repeat(x[:1], pad, 0), x, np.repeat(x[-1:], pad, 0)])
    return np.apply_along_axis(lambda c: np.convolve(c, k / k.sum(), "valid"), 0, full)


def _finer(m, fps=120):
    """The places at 120 a second, on smooth ways between the pictures: a landing falls between two pictures, and a whole picture is 3 % of a step."""
    n = len(m.at["thigh_l"])
    x = np.arange(0, n - 1 + 1e-9, m.fps / fps)
    i = np.minimum(x.astype(int), n - 2)
    s = (x - i)[:, None]

    def way(v):
        g = np.gradient(v, axis=0)
        return (1 + 2 * s) * (1 - s) ** 2 * v[i] + s * (1 - s) ** 2 * g[i] + s * s * (3 - 2 * s) * v[i + 1] + s * s * (s - 1) * g[i + 1]
    return SimpleNamespace(fps=fps, at={k: way(v) for k, v in m.at.items()})


def _curves(m):
    """All curves for both sides, a row a picture; the way he goes; which foot is down."""
    m = _finer(m)
    P, up = m.at, np.array([0, 1., 0])
    leg = np.median([np.linalg.norm(P[f"thigh_{s}"] - P[f"calf_{s}"], axis=1) + np.linalg.norm(P[f"calf_{s}"] - P[f"foot_{s}"], axis=1) for s in "lr"])
    P = {n: v / leg for n, v in P.items()}
    floor = min(np.percentile(P[f"toe_{s}"][:, 1], 5) for s in "lr")
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
    flat = lambda v: v * [1, 0, 1]
    hips, chest = (P["thigh_l"] + P["thigh_r"]) / 2, (P["upperarm_l"] + P["upperarm_r"]) / 2
    left = unit(flat(_soft(unit(flat(P["thigh_l"] - P["thigh_r"])), .5 * m.fps)))                 # the way he faces, without the turn of each step
    front = np.cross(left, up)
    dot = lambda a, b: np.einsum("ij,ij->i", a, b)
    deg = lambda y, x: np.degrees(np.arctan2(y, x))
    way = flat(np.gradient(_soft(hips, .25 * m.fps), axis=0)) * m.fps
    middle = _soft(hips, .4 * m.fps)
    out, down = {}, {}
    for s, g in (("l", 1), ("r", -1)):
        side, T, K, A, B = g * left, *(P[f"{n}_{s}"] for n in ("thigh", "calf", "foot", "toe"))
        thigh, shin, foot, line = K - T, A - K, B - A, P[f"thigh_{s}"] - hips
        arm, fore, across, trunk = P[f"forearm_{s}"] - P[f"upperarm_{s}"], P[f"hand_{s}"] - P[f"forearm_{s}"], P[f"upperarm_{s}"] - chest, chest - hips
        bend = lambda a, b: np.degrees(np.arccos(np.clip(dot(unit(a), unit(b)), -1, 1)))
        c = {"thigh ahead": deg(dot(thigh, front), -thigh[:, 1]), "thigh out": deg(dot(thigh, side), np.hypot(thigh[:, 1], dot(thigh, front))), "knee bent": bend(thigh, shin), "foot toes down": deg(-foot[:, 1], np.linalg.norm(flat(foot), axis=1)),
             "hips turned ahead": deg(dot(line, front), dot(line, side)), "hips dropped": deg(-line[:, 1], dot(line, side)), "trunk leans ahead": deg(dot(trunk, front), trunk[:, 1]), "trunk leans toward": deg(dot(trunk, side), trunk[:, 1]),
             "shoulders turned ahead": deg(dot(across, front), dot(across, side)), "arm ahead": deg(dot(arm, front), -arm[:, 1]), "arm out": deg(dot(arm, side), np.hypot(arm[:, 1], dot(arm, front))), "elbow bent": bend(arm, fore),
             "hip height": T[:, 1] - floor, "hips toward": dot(hips - middle, side), "knee height": K[:, 1] - floor, "ankle height": A[:, 1] - floor, "toe height": B[:, 1] - floor, "ankle ahead of hip": dot(A - T, front), "ankle out of hip": dot(A - T, side)}
        speed = np.linalg.norm(way, axis=1)
        slow = np.minimum(*(np.linalg.norm(np.gradient(_soft(v, .008 * m.fps), axis=0), axis=1) * m.fps for v in (A, B)))
        out[s], down[s] = c, slow < .15 + .3 * speed                    # one end of the foot nearly rests. A foot that slides a little, as in most game clips, still counts as down
        both = A[:, 1] + B[:, 1]
        c["foot toes down"] = c["foot toes down"] - np.median(c["foot toes down"][both <= np.percentile(both, 12)])       # 0 = the sole lies flat, whatever the skeleton's toe joint
    return out, down, way, front, leg, m.fps


def steps(m):
    """Every full step of both legs: [{curve: 51 values}, ...] with "seconds", "lifts" (share of the step at which the foot leaves), "speed" and "sideways" (legs a second; ahead and toward this leg's side)."""
    if m.loop and getattr(m, "at", None):                               # a loop is played four times, or its seam would be lost
        go = (m.at["thigh_l"][-1] + m.at["thigh_r"][-1] - m.at["thigh_l"][0] - m.at["thigh_r"][0]) / 2 * [1, 0, 1]
        m = SimpleNamespace(fps=m.fps, loop=False, at={n: np.concatenate([v[:-1] + go * k for k in range(4)] + [v[-1:] + go * 3]) for n, v in m.at.items()})
    if getattr(m, "at", None):
        curves, down, way, front, leg, fps = _curves(m)
        ahead, left = np.einsum("ij,ij->i", way, front), np.einsum("ij,ij->i", way, np.cross([0, 1., 0], front))
    else:
        curves, down, leg, fps, front = m.curves, m.down, None, m.fps, None
        ahead = m.speed if m.speed is not None else np.full(len(next(iter(down.values()))), np.nan)
        left = np.zeros(len(ahead))
    found = []
    for s, g in (("l", 1), ("r", -1)):
        if s not in down:
            continue
        d, short = down[s].copy(), max(1, round(.09 * fps))
        for value in (False, True):                                     # gaps and flickers under .09 s are none
            edge = np.flatnonzero(np.diff(np.r_[2, d.astype(int), 2]))
            for a, b in zip(edge, edge[1:]):
                if b - a <= short and d[a] == value and a > 0 and b < len(d):
                    d[a:b] = not value
        on, off = np.flatnonzero(~d[:-1] & d[1:]) + 1, np.flatnonzero(d[:-1] & ~d[1:]) + 1
        for a, b in zip(on, on[1:]):
            lift = off[(off > a) & (off < b)]
            if len(lift) != 1 or not .3 < (b - a) / fps < 2.5:
                continue
            x = np.linspace(a, b, ROWS)
            one = {n: np.interp(x, np.arange(len(v)), v) for n, v in curves[s].items()}
            if any(np.isnan(v).any() for v in one.values()):            # the camera lost him
                continue
            found.append(one | {"seconds": (b - a) / fps, "lifts": (lift[0] - a) / (b - a), "speed": float(np.mean(ahead[a:b])), "sideways": float(g * np.mean(left[a:b])), "leg": leg, "side": s, "at": a / fps, "turns": abs(float(np.degrees(np.arctan2(np.cross(front[b], front[a])[1], front[a] @ front[b])))) if front is not None else 0.})
    if found:                                                           # starting, stopping and stumbling steps are not what he usually does
        found = [f for f in found if f["turns"] < 60] or found          # people measured in a room walk in curves: left and right bends cancel, sharp turns are out
        T, V = (np.array([f[k] for f in found]) for k in ("seconds", "speed"))
        keep = (np.abs(T / np.median(T) - 1) < .2) & ~(np.abs(V - np.median(V)) > .2 * max(abs(np.median(V)), .5))
        found = [f for f, k in zip(found, keep) if k]
    return found


def rate(v, seconds):
    """How fast a curve of one step goes, a second."""
    return np.gradient(np.concatenate([v[:-1], v[:-1], v]), axis=0)[ROWS - 1:2 * ROWS - 1] * (ROWS - 1) / seconds


def summary(found, low=5, high=95):
    """Middle and range over many steps: {"steps", "seconds", "lifts", "speed", "sideways", "curves": {name: {"middle", "low", "high"}}, "rates": the same for how fast each goes, a second}."""
    if not found:
        raise ValueError("no full step found: he must walk at least two steps in a row in one direction, and his feet must rest on the floor in between; feet that slide all the way never do")
    three = lambda rows: {k: np.round(np.percentile(rows, q, axis=0), 3).tolist() for k, q in (("middle", 50), ("low", low), ("high", high))}
    names = [n for n in ANGLES + LENGTHS if all(n in f for f in found)]
    return {"steps": len(found), **{k: three([f[k] for f in found]) for k in ("seconds", "lifts", "speed", "sideways")}, "curves": {n: three([f[n] for f in found]) for n in names}, "rates": {n: three([rate(f[n], f["seconds"]) for f in found]) for n in names}}


def save(path, sets):
    """sets: {"walk": summary(...), ...}."""
    Path(path).write_text(json.dumps({"sets": sets}, separators=(",", ":")), encoding="utf-8")


def load(path=Path(__file__).with_name("ranges.json")):
    """Without a path: the ordinary ranges that come with the kit, for a walk ahead at three paces, a jog, backward, and sideways for the leg in front and the leg behind. Guides, not laws: a style may leave them on purpose."""
    return json.loads(Path(path).read_text(encoding="utf-8"))["sets"]


def _whole(row):
    """A range given at fewer places in the step, read at all of them."""
    return np.interp(np.linspace(0, 1, ROWS), np.linspace(0, 1, len(row)), row)


def detour(f):
    """How many degrees the thigh turns in the air beyond the way from where the foot leaves to where it lands. Nearly nothing in people who walk (under 30 in 95 of 100 steps, 5-15 as a rule); a leg that kicks, or goes "wild", has 40 and more."""
    i = math.ceil(f["lifts"] * (ROWS - 1))
    v = np.column_stack([f["thigh ahead"], f["thigh out"]])[i:]
    return float(np.linalg.norm(np.diff(v, axis=0), axis=1).sum() - np.linalg.norm(v[-1] - v[0]))


def nearest(sets, found):
    """The name of the set whose speed, ahead and toward this leg's side, is closest to these steps. Going sideways the leg in front and the leg behind do different things: measure and compare them apart."""
    v = [np.median([f[k] for f in found]) for k in ("speed", "sideways")]
    return min(sets, key=lambda n: math.dist(v, (sets[n]["speed"]["middle"], sets[n]["sideways"]["middle"])))


def against(move, figures, room=5., room_length=.02, room_rate=.15):
    """[(how far outside in shares of the room, curve, leg, from, to, worst value, the nearest value people have there)] worst first; from and to in % of the step.
    room, room_length: degrees and legs that a clip may be outside the measured range (a few steps of one person are not all people); room_rate: the share of the curve's fastest rate."""
    out = []
    for s in "lr":
        mine = [f for f in steps(move) if f["side"] == s]
        if not mine:
            continue
        for kind in ("curves", "rates"):
            for n, r in figures[kind].items():
                if n not in mine[0]:
                    continue
                v = np.median([f[n] if kind == "curves" else rate(f[n], f["seconds"]) for f in mine], axis=0)
                low, high = _whole(r["low"]), _whole(r["high"])
                spare = (room if n in ANGLES else room_length) if kind == "curves" else max(room_rate * max(abs(low).max(), abs(high).max()), 40 if n in ANGLES else .2)
                over = np.maximum(v - high, low - v) / spare
                edge = np.flatnonzero(np.diff(np.r_[0, (over > 1).astype(int), 0]))
                for a, b in zip(edge[::2], edge[1::2]):
                    i = a + int(np.argmax(over[a:b]))
                    out.append((float(over[i]), n + (", a second" if kind == "rates" else ""), s, a * 100 / (ROWS - 1), (b - 1) * 100 / (ROWS - 1), float(v[i]), float(high[i] if v[i] > high[i] else low[i])))
    return sorted(out, reverse=True)
