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


def way_back(c, idle, weapon, frame=-1, seconds=.9, fps=60, lead=None, meet=False, let_go=False, nearer=None, turn=.6, half=.5):
    """The way from one frame of c to the first of idle as a game plays it, in the chest's own space. lead: the hand the weapon is fastened to. Rows of elbow_l, hand_l, elbow_r, hand_r, bend_l, bend_r (degrees, 180 = straight), far (cm out of reach), off (cm a hand is from its place on the handle).
    meet: both hands go to the handle instead of only the second one: the handle turns `turn` of the way to the line through both blended palms, the leading palm goes `half` the way, and neither hand gets further from its shoulder than the blend has it.
    nearer: degrees, 155 say: the second arm never opens further than that, or than the blend has it. The leading hand brings the handle nearer by just that much, its direction kept. Where the blend begins with the hand on the handle that is nothing yet, so it needs no easing in.
    let_go: the second hand leaves the handle, follows the plain blend and takes hold where it arrives: for a change of grip (regrip)."""
    lead = lead or c.props[weapon]["hand"]
    other = "r" if lead == "l" else "l"
    A, B = _pose(c, frame, weapon), _pose(idle, 0, weapon)
    n, rows = round(seconds * fps), {k: [] for k in ("elbow_l", "hand_l", "elbow_r", "hand_r", "bend_l", "bend_r", "far", "off")}
    for w in np.arange(n + 1) / n:
        mixed = {k: (_mix(A[k][0], B[k][0], w), A[k][1] * (1 - w) + B[k][1] * w) for k in A}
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
                want = {other: want[other] + move, lead: hands[lead] + move}
        for s in "lr":
            a, b, h = at[f"upperarm_{s}"], at[f"forearm_{s}"], hands[s]
            if s in want:
                b, h, short = two_bone(a, b, h, want[s])
                far, gone = max(far, short), max(gone, np.linalg.norm(h - want[s]))
            rows[f"elbow_{s}"].append(b), rows[f"hand_{s}"].append(h)
            rows[f"bend_{s}"].append(np.degrees(np.arccos(np.clip(norm(a - b) @ norm(h - b), -1, 1))))
        rows["far"].append(far), rows["off"].append(gone)
    return {k: np.array(v) for k, v in rows.items()}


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
