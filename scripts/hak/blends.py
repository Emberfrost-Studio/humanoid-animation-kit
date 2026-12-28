"""What a game makes between two clips. After a swing no clip plays: the engine turns every bone straight from the pose it stopped in to the idle's, and a two-bone solve then puts the second hand back on the handle.
Both clips can be clean and the arm still snap on the way. way_back() plays that way, checks of it are in worst(); tools/check.py --back prints them."""
import numpy as np

from .arms import norm
from .body import about

FOLDED = 1e-9


def _mix(A, B, w):
    """Two turns as an engine blends them, w of B: the short way, straight through."""
    from .body import matrix, quaternion
    a, b = quaternion(A), quaternion(B)
    b = -b if a @ b < 0 else b
    q = a + (b - a) * w
    return matrix(q / np.linalg.norm(q))


def _onto(u, v, share=1.):
    """The turn that brings direction u onto v, or a share of it."""
    axis = np.cross(u, v)
    much = np.degrees(np.arctan2(np.linalg.norm(axis), u @ v))
    return np.eye(3) if much < 1e-5 else about(norm(axis), much * share)


def two_bone(a, b, c, target):
    """(elbow, wrist, cm the target lies out of reach): the arm a-b-c bent in its own plane until it is long enough, then swung onto the target. What engines call two-bone IK, without a pole."""
    upper, fore, far = np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(target - a)
    d = np.clip(far, abs(upper - fore) + 1e-3, upper + fore - 1e-3)
    u, v = norm(c - a), (b - a) - norm(c - a) * ((b - a) @ norm(c - a))
    v = v / np.linalg.norm(v) if np.linalg.norm(v) > FOLDED else norm(np.cross(u, [0, 0, 1.]))
    along = (upper ** 2 + d ** 2 - fore ** 2) / (2 * d)
    S = _onto(u, norm(target - a))
    return a + S @ (u * along + v * np.sqrt(max(upper ** 2 - along ** 2, 0))), a + S @ (u * d), max(far - upper - fore, 0.)


def _pose(c, i, weapon):
    """One frame's arms as turns against their parents, and the weapon in either hand."""
    out = {}
    for s in "lr":
        up = "chest"
        for b in ("clavicle", "upperarm", "forearm", "hand"):
            n = f"{b}_{s}"
            P = c.axes(up)[i]
            out[n] = P.T @ c.axes(n)[i], P.T @ (c.place(n)[i] - c.place(up)[i])
            up = n
        H, p = c.axes(up)[i], c.props[weapon]
        out[f"weapon_{s}"] = H.T @ p["R"][i], H.T @ (p["at"][i] - c.place(up)[i])
    return out


def course(n, seconds, drift=0., late=0., low=False):
    """When what counts on the way home, for steps 0..n: (seconds the clip's own motion runs on, share of the low pose, share of the idle). Without anything: a stopped pose faded evenly, what engines do by themselves.
    drift .1: the swing goes on in its own direction and dies away in about that time. late 1.35: the way home starts gently and late (1 is an even ease). low: by another pose first, there after 62% of the time, on to the idle from 30%."""
    x = np.arange(n + 1) / n
    soft = lambda y, late: (y := np.clip(y, 0, 1) ** late) * y * (3 - 2 * y)
    on = drift * (1 - np.exp(-x * seconds / drift)) if drift else x * 0
    return on, soft(x / .62, 1.15) if low else x * 0, soft((x - .3) / .7, 1.) if low else soft(x, late) if late else x


HOME = dict(drift=.1, late=1.35)                               # picked beside the stopped and evenly faded pose, for swings that hit nothing


def _between(A, B, w):
    return {k: (_mix(A[k][0], B[k][0], w), A[k][1] * (1 - w) + B[k][1] * w) for k in A}


def _on_the_way(get, c, idle, frame, n, seconds, how):
    """get(clip, frame) blended along course(), step by step. how: drift, late, low (a second of c, or None)."""
    frame, low, end = frame % len(c), how.get("low"), get(idle, 0)
    by = None if low is None else get(c, round(low * c.fps))
    for on, l, w in zip(*course(n, seconds, how.get("drift", 0.), how.get("late", 0.), low is not None)):
        f = min(frame + on * c.fps, len(c) - 1)
        P = _between(get(c, int(f)), get(c, min(int(f) + 1, len(c) - 1)), f % 1) if f % 1 else get(c, int(f))
        yield _between(_between(P, by, l) if l else P, end, w)


def way_back(c, idle, weapon, frame=-1, seconds=.9, fps=60, lead=None, meet=False, let_go=False, nearer=None, turn=.6, half=.5, **how):
    """The way from one frame of c to the first of idle as a game plays it, in the chest's own space. lead: the hand the weapon is fastened to. Rows of elbow_l, hand_l, elbow_r, hand_r, bend_l, bend_r (degrees, 180 = straight), far (cm out of reach), off (cm a hand is from its place on the handle), weapon and points (where it is and where it points).
    how: drift, late, low as in course(), low as a second of c: **HOME for a swing that hit nothing.
    meet: both hands go to the handle instead of only the second one: the handle turns `turn` of the way to the line through both blended palms, the leading palm goes `half` the way, and neither hand gets further from its shoulder than the blend has it.
    nearer: degrees, 155 say: the second arm never opens further than that, or than the blend has it. The leading hand brings the handle nearer by just that much, its direction kept. Where the blend begins with the hand on the handle that is nothing yet, so it needs no easing in.
    let_go: the second hand leaves the handle, follows the plain blend and takes hold where it arrives: for a change of grip (regrip)."""
    lead = lead or c.props[weapon]["hand"]
    other = "r" if lead == "l" else "l"
    n, rows = round(seconds * fps), {k: [] for k in ("elbow_l", "hand_l", "elbow_r", "hand_r", "bend_l", "bend_r", "far", "off", "weapon", "points")}
    for mixed in _on_the_way(lambda x, i: _pose(x, i, weapon), c, idle, frame, n, seconds, how):
        R, at = {}, {}
        for s in "lr":
            T, p = np.eye(3), np.zeros(3)
            for b in ("clavicle", "upperarm", "forearm", "hand", "weapon"):
                k = f"{b}_{s}"
                p, T = p + T @ mixed[k][1], T @ mixed[k][0]
                R[k], at[k] = T, p
        W, O, V, Q = R[f"weapon_{lead}"], at[f"weapon_{lead}"], R[f"weapon_{other}"], at[f"weapon_{other}"]
        hands, grip = {s: at[f"hand_{s}"] for s in "lr"}, mixed[f"weapon_{other}"]
        far = gone = 0.
        if let_go:
            want = {}
        elif meet:
            low, high = (hands[lead] - O) @ W[:, 1], (hands[other] - Q) @ V[:, 1]        # where on the handle each blended palm is
            m, o = O + W[:, 1] * low, Q + V[:, 1] * high
            apart = high - low
            T = _onto(W[:, 1], norm((o - m) * np.sign(apart)), turn) if abs(apart) > 5 and np.linalg.norm(o - m) > 5 else np.eye(3)
            W2 = T @ W
            along = W2[:, 1] * apart
            mine = T @ (hands[lead] - m)                                               # from the handle's line to each wrist
            his = along + W2 @ (V.T @ (hands[other] - o))
            m = m + half * (o - along - m)
            for _ in range(3):
                for off, s in ((his, other), (mine, lead)):
                    u, most = m + off - at[f"upperarm_{s}"], np.linalg.norm(hands[s] - at[f"upperarm_{s}"])
                    m = m - u * max(0, 1 - most / np.linalg.norm(u))
            want = {lead: m + mine, other: m + his}
            O, W = m - W2[:, 1] * low, W2
        else:
            want = {other: O - (W @ grip[0].T) @ grip[1]}
            if nearer:
                a, b, h = at[f"upperarm_{other}"], at[f"forearm_{other}"], hands[other]
                upper, fore = np.linalg.norm(b - a), np.linalg.norm(h - b)
                reach = max(np.sqrt(upper ** 2 + fore ** 2 - 2 * upper * fore * np.cos(np.radians(nearer))), np.linalg.norm(h - a))
                move = np.zeros(3)
                for _ in range(3):
                    for start, s, most in ((want[other], other, reach), (hands[lead], lead, np.linalg.norm(hands[lead] - at[f"upperarm_{lead}"]))):
                        u = start + move - at[f"upperarm_{s}"]
                        move = move - u * max(0, 1 - most / np.linalg.norm(u))
                want, O = {other: want[other] + move, lead: hands[lead] + move}, O + move
        for s in "lr":
            a, b, h = at[f"upperarm_{s}"], at[f"forearm_{s}"], hands[s]
            if s in want:
                b, h, short = two_bone(a, b, h, want[s])
                far, gone = max(far, short), max(gone, np.linalg.norm(h - want[s]))
            rows[f"elbow_{s}"].append(b), rows[f"hand_{s}"].append(h)
            rows[f"bend_{s}"].append(np.degrees(np.arccos(np.clip(norm(a - b) @ norm(h - b), -1, 1))))
        rows["far"].append(far), rows["off"].append(gone), rows["weapon"].append(O), rows["points"].append(W)
    return {k: np.array(v) for k, v in rows.items()}


def home(c, idle, weapon, frame=-1, seconds=.9, fps=60, eye=(.02, .07), scale=88., since=.15, **how):
    """The way home of a swing that hit nothing, as the player sees it: (degrees the blade comes near the middle of the view after it has left it, the same in the idle, the slowest its tip gets before the way home, cm a second).
    Turned down: 16 and 26 degrees ("the blade shouldn't be going back to the center") and 8 cm a second (a dead stop first). Picked: 33 to 51 degrees and 14 cm a second and more. eye: metres ahead and up from the head bone."""
    from .checks import tips
    frame, p = frame % len(c), c.props[weapon]
    out = p["R"][0].T @ (tips(c)[f"{weapon} tip"][0] - p["at"][0])

    def head(x, i):
        C = x.axes("chest")[i]
        return {"chest": (C, C.T @ (x.place("head")[i] - x.place("chest")[i])), "room": (np.eye(3), x.place("chest")[i])}

    way, blade, room = way_back(c, idle, weapon, frame, seconds, fps, **how), [], []
    course_ = {k: v for k, v in how.items() if k in ("drift", "late", "low")}
    lift = np.array([0, eye[1], eye[0]]) * scale
    for H, O, W in zip(_on_the_way(head, c, idle, frame, len(way["far"]) - 1, seconds, course_), way["weapon"], way["points"]):
        C, h = H["chest"]
        line = np.array([C @ (O + W @ out * s - h) for s in np.linspace(.55, 1, 20)])
        blade.append(line - lift), room.append(H["room"][1] + C @ (O + W @ out))
    off = lambda L: np.degrees(np.arccos(np.clip(L[:, 2] / np.linalg.norm(L, axis=1), -1, 1))).min()
    seen = np.array([off(L) for L in blade])
    gone = np.flatnonzero(seen > 30)
    hits = [s for n, s in c.events.items() if n.startswith("hit") and s * c.fps < frame]
    before = tips(c)[f"{weapon} tip"][min(frame, round((max(hits, default=frame / c.fps) + since) * c.fps)):frame + 1]
    v = np.linalg.norm(np.diff(room, axis=0), axis=1) * fps
    v = np.concatenate([np.linalg.norm(np.diff(before, axis=0), axis=1) * c.fps, v[:max(1, int(np.argmax(v[len(v) // 4:])) + len(v) // 4)]])
    return float(seen[gone[0]:].min() if len(gone) else seen.min()), float(seen[-1]), float(v.min())


def hand_over(c, frame, action, opens, weapon, full, speeds=(1., 1.5, 2.), scales=True, fps=60, lead=None):
    """The next action cutting into a hanging pose, frame of c. opens: the second of `action` at which it can hit or stop something. full: seconds until it has the arms to itself. scales: does that time shrink with the action's speed, as it must.
    {speed: (cm the weapon's tip still is from where the action alone has it when the window opens, the tip's largest step in one frame, cm)}. The first has to be 0 for every speed, and for early and late presses (try several frames):
    a block counted as up while the sword was still a metre away."""
    from .checks import tips
    lead, p = lead or c.props[weapon]["hand"], c.props[weapon]
    out = p["R"][0].T @ (tips(c)[f"{weapon} tip"][0] - p["at"][0])

    def tip(P):
        T, at = np.eye(3), np.zeros(3)
        for b in ("clavicle", "upperarm", "forearm", "hand", "weapon"):
            R, x = P[f"{b}_{lead}"]
            at, T = at + T @ x, T @ R
        return at + T @ out

    start, found = _pose(c, frame, weapon), {}
    for v in speeds:
        lasts = full / v if scales else full
        t = np.append(np.arange(0, opens / v, 1 / fps), opens / v)
        own = [_pose(action, min(round(s * v * action.fps), len(action) - 1), weapon) for s in t]
        way = [tip(_between(start, P, min(1., s / lasts))) for s, P in zip(t, own)]
        found[v] = float(np.linalg.norm(way[-1] - tip(own[-1]))), float(np.linalg.norm(np.diff(way, axis=0), axis=1).max())
    return found


def slides(c, idle, weapon, frame=-1, lead=None):
    """How far, cm, the second hand's place along the handle differs between the two poses. From about 30 on a solve of one arm alone is not enough: use meet."""
    lead = lead or c.props[weapon]["hand"]
    other = "r" if lead == "l" else "l"
    where = [(x.place(f"hand_{other}")[i] - x.props[weapon]["at"][i]) @ x.props[weapon]["R"][i][:, 1] for x, i in ((c, frame), (idle, 0))]
    return float(abs(where[0] - where[1]))


def regrip(c, idle, weapon, frame=-1, lead=None):
    """Degrees the handle's own line tips over in the second hand between the two poses; a fist that only rolls round the handle does not count (that alone reaches 176 in good swings). Over about 90 it is no slide along the handle but a change of grip, from a blade to a hilt say:
    blended, the hand's place on the weapon swings through a wide arc no arm can follow, and sharing the way makes it worse. Let the hand go: way_back(let_go=True)."""
    k = f"weapon_{'r' if (lead or c.props[weapon]['hand']) == 'l' else 'l'}"
    a, b = _pose(c, frame, weapon)[k][0][:, 1], _pose(idle, 0, weapon)[k][0][:, 1]
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def worst(way, fps=60):
    """{what: (value, limit)}: an elbow's cm a frame at 60, its hardest change between two frames (no limit, for comparing), the straightest an arm gets, how far the handle is out of reach, and how far a hand comes off it."""
    v = {s: np.linalg.norm(np.diff(way[f"elbow_{s}"], axis=0), axis=1) * fps / 60 for s in "lr"}
    d = {s: np.linalg.norm(np.diff(way[f"elbow_{s}"], 2, axis=0), axis=1) * fps / 60 for s in "lr"}
    ends = max(way[f"bend_{s}"][i] for s in "lr" for i in (0, -1))
    return {"elbow, cm a frame": (max(x.max() for x in v.values()), 2.), "its change between two frames": (max(x.max() for x in d.values()), None),
            "straightest arm, degrees": (max(way[f"bend_{s}"].max() for s in "lr"), max(165., ends + 1)), "handle out of reach, cm": (way["far"].max(), .05), "a hand off the handle, cm": (way["off"].max(), .05)}
