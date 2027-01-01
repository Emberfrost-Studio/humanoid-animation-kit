"""Numbers for a finished clip (clip.Clip). They find what the eye misses in stills: joints no body has, pops, sliding feet, dead stops, arms that never rest.
A clip that passes can still look bad; a clip that fails always does. tools/check.py prints them."""
import numpy as np

from .arms import LIMITS as ARM
from .arms import angles as arm_angles
from .arms import around, dot, flat, norm, swing

# joint, way: (without strain, at all), degrees
LIMITS = ARM | {"neck, turned": (62, 82), "neck, down": (45, 62), "neck, up": (45, 68), "neck, tilted": (30, 45), "back, turned": (38, 55), "back, bent": (65, 90), "back, arched": (22, 38), "back, tilted": (22, 38),
                "hip, bent": (105, 128), "hip, back": (22, 38), "hip, apart": (38, 55), "hip, across": (22, 36), "hip, rolled": (38, 58), "knee, bent": (135, 152), "ankle, toes up": (26, 42), "ankle, toes down": (50, 66)}
SPEED = {"wrist": 1500, "forearm": 1500, "elbow": 1300, "upper arm": 1300, "neck": 800, "back": 500, "hip": 900, "knee": 1200, "ankle": 1100}      # degrees a second against the parent


def joints(c):
    """{(joint, side): {way: degrees, a frame each}}."""
    out = {}

    def tilt(name, low, high, down, up):
        q = np.einsum("nji,njk->nik", c.axes(low), c.axes(high))
        yaw, pitch, roll = np.degrees(np.arctan2(q[:, 0, 2], q[:, 2, 2])), np.degrees(np.arcsin(np.clip(-q[:, 1, 2], -1, 1))), np.degrees(np.arctan2(q[:, 1, 0], q[:, 1, 1]))
        out[name, ""] = {f"{name}, turned": abs(yaw), f"{name}, {down}": pitch, f"{name}, {up}": -pitch, f"{name}, tilted": abs(roll)}
    tilt("neck", "chest", "head", "down", "up")
    tilt("back", "pelvis", "chest", "bent", "arched")
    inside = lambda b, v: np.einsum("nji,nj->ni", c.axes(b), v)
    for s, g in (("l", 1), ("r", -1)):
        H = c.own(s)
        ways = arm_angles(s, c.axes("chest"), c.place(f"upperarm_{s}"), c.place(f"forearm_{s}"), c.place(f"hand_{s}"), H[..., 0], H[..., 1], H[..., 2])
        ways["wrist, toward its back"] = ways["wrist, toward its back"] - 22 * (c.place(f"hand_{s}")[:, 1] < 9)      # a palm that carries the body on the floor is pushed farther back
        for way, v in ways.items():
            out.setdefault((way.split(",")[0], s), {})[way] = v
        a, e, w = (c.place(f"{n}_{s}") for n in ("thigh", "calf", "foot"))
        u, f = norm(e - a), norm(w - e)
        cu, d, bend = inside("pelvis", u), inside("pelvis", f), np.degrees(np.arccos(np.clip(dot(u, f), -1, 1)))
        fore, side = np.degrees(np.arctan2(cu[:, 2], -cu[:, 1])), np.degrees(np.arcsin(np.clip(cu[:, 0] * g, -1, 1)))
        roll = np.where(bend > 25, around(cu, flat(swing(cu, np.array([0, 0, -1.])), cu), flat(d, cu)) * g, 0)
        out["hip", s] = {"hip, bent": fore, "hip, back": -fore, "hip, apart": side, "hip, across": -side, "hip, rolled": abs(roll)}
        out["knee", s] = {"knee, bent": bend}
        toe = c.axes(f"foot_{s}")[..., 1]                       # the way the foot points
        lift = 90 - np.degrees(np.arccos(np.clip(dot(toe, -f), -1, 1)))
        out["ankle", s] = {"ankle, toes up": lift, "ankle, toes down": -lift}
    return out


def turn_speeds(c):
    """{(joint, side): degrees a second against its parent}."""
    chain, out = {("neck", ""): ("chest", "head"), ("back", ""): ("pelvis", "chest")}, {}
    for s in "lr":
        chain |= {("wrist", s): (f"forearm_{s}", f"hand_{s}"), ("elbow", s): (f"upperarm_{s}", f"forearm_{s}"), ("upper arm", s): ("chest", f"upperarm_{s}"), ("hip", s): ("pelvis", f"thigh_{s}"), ("knee", s): (f"thigh_{s}", f"calf_{s}"), ("ankle", s): (f"calf_{s}", f"foot_{s}")}
    for name, (a, b) in chain.items():
        q = np.einsum("nji,njk->nik", c.axes(a), c.axes(b))
        step = np.einsum("nji,njk->nik", q[:-1], q[1:])
        out[name] = np.degrees(np.arccos(np.clip((np.trace(step, axis1=1, axis2=2) - 1) / 2, -1, 1))) * c.fps
    return out


def spans(mask, fps, gap=3):
    on = np.flatnonzero(mask)
    return [f"{r[0] / fps:.2f}-{r[-1] / fps:.2f}" for r in np.split(on, np.flatnonzero(np.diff(on) > gap) + 1)] if len(on) else []


def furthest(c):
    """{way or "joint, speed": the most this clip asks of it, either side}: what an approved clip allows the next one (joint_report's `like`)."""
    out = {}
    for ways in joints(c).values():
        for way, v in ways.items():
            out[way] = max(out.get(way, -180), float(v.max()))
    for (joint, _), v in turn_speeds(c).items():
        out[f"{joint}, speed"] = max(out.get(f"{joint}, speed", 0), float(v.max()))
    return out


def struck(hit, t):
    """Is second t (a number or a row) inside one of the times [(from, to), ...] in which he is thrown about?"""
    return np.any([(np.asarray(t) >= a) & (np.asarray(t) <= b) for a, b in hit or [(1, 0)]], axis=0)


def aimed(c):
    """Degrees between hips and chest, on the average, in a walk: over 40 the chest is held to where he aims while the hips go where he walks. 0 for anything that stays on the spot."""
    go = (c.place("pelvis")[-1] - c.place("pelvis")[0])[[0, 2]]
    if np.linalg.norm(go) < 30:
        return 0.
    a, b = ((c.axes(n)[..., 2] * [1, 0, 1]).mean(0) for n in ("pelvis", "chest"))
    return float(np.degrees(np.arccos(np.clip(norm(a) @ norm(b), -1, 1))))


def joint_report(c, hit=None, every=False, like=None):
    """[(hard?, text)]. hit: (from, to) seconds in which something throws him about; his joints may be whipped faster then. like: furthest() of a clip people approved: only what goes further than that is hard.
    A game's blow may ask more of a wrist than a real one gives, but there is a point where it looks insane, and an approved clip says where."""
    like = like or {}
    over = 3                                                       # a strike may pass a limit by this much for a moment; more is hard
    calm = ~struck(hit, c.t)
    rows = []
    for (_, s), ways in joints(c).items():
        for way, v in ways.items():
            easy, most = LIMITS[way]
            most = max(most, round(like.get(way, -180)))
            v = np.where(calm, v, -180)
            i = int(np.argmax(v))
            if v[i] > easy or every:
                rows.append((v[i] > most + over, v[i] - most, f"{way:<36}{dict(l='left', r='right').get(s, ''):<6}{v[i]:4.0f} deg at {c.t[i]:5.2f} s  (easy to {easy}, at most {most})  {', '.join(spans(v > (most if v[i] > most else easy), c.fps)[:6])}"))
    for (joint, s), v in turn_speeds(c).items():
        v = np.where(calm[1:] & calm[:-1], v, 0)
        i, most = int(np.argmax(v)), max(SPEED[joint], round(like.get(f"{joint}, speed", 0)))
        if v[i] > most or every:
            rows.append((v[i] > most, (v[i] - most) / 20, f"{joint + ', speed':<36}{dict(l='left', r='right').get(s, ''):<6}{v[i]:4.0f} deg/s at {c.t[i]:5.2f} s  (at most {most})"))
    return [(h, x) for h, _, x in sorted(rows, key=lambda r: (not r[0], -r[1]))]


def long(p):
    """Is this prop a weapon on a handle? "double axe" counts as an axe."""
    return p["kind"].endswith(("sword", "axe", "mace", "staff"))


def tips(c):
    """The points whose motion people watch: {name: (frame, 3)}; a held weapon's far end with them."""
    out = {n: c.place(b) for n, b in (("head", "head"), ("hips", "pelvis"), ("left hand", "hand_l"), ("right hand", "hand_r"), ("left foot", "foot_l"), ("right foot", "foot_r"))}
    for n, p in c.props.items():
        out[n + (" tip" if long(p) else "")] = p["at"] + (p["R"][:, :, 1] * p["size"][0] if long(p) else 0)
    return out


def leader(c):
    """The name (in tips) of what strikes: the weapon's far end, or the faster of two empty hands."""
    x = tips(c)
    return next((n for n in x if n.endswith(" tip")), None) or max(("left hand", "right hand"), key=lambda n: np.linalg.norm(np.diff(x[n], axis=0), axis=1).max())


def motion(c):
    """{name: dict(fastest cm a frame, when, jump: the largest change of that between two frames, when)} at the clip's rate."""
    out = {}
    for n, x in tips(c).items():
        if c.loop:
            go = x[-1] - x[0]
            x = np.vstack([x, x[1:4] + go])
        v = np.diff(x, axis=0)
        speed, a = np.linalg.norm(v, axis=1), np.linalg.norm(np.diff(v, axis=0), axis=1)
        i, j = int(np.argmax(speed)), int(np.argmax(a)) if len(a) else 0
        out[n] = dict(fastest=float(speed[i]), when=i / c.fps, metres=float(speed[i] * c.fps / 100), jump=float(a[j]) if len(a) else 0., jumps_at=(j + 1) / c.fps)
    return out


def pops(c, hit=None, ratio=6, least=1.0):
    """Single frames where a point changes speed far more than it does around them: [(name, second, cm)]. A hit is allowed one; anything else is a mistake."""
    out = []
    for n, x in tips(c).items():
        a = np.linalg.norm(np.diff(x, 2, axis=0), axis=1)
        for i in range(len(a)):
            if struck(hit, (i + 1) / c.fps):
                continue
            near = np.r_[a[max(0, i - 4):max(0, i - 1)], a[i + 2:i + 5]]
            if a[i] > least and len(near) and a[i] > ratio * max(np.median(a), 1e-3) and a[i] > 3 * max(near.mean(), .05):
                out.append((n, (i + 1) / c.fps, float(a[i])))
    return out


def snaps(c, hit=None, least=4., ratio=3.):
    """[(side, second, degrees)]: single frames in which an upper arm turns far more than just before and after. The hand may go on evenly while the elbow jumps round the line from shoulder to wrist: `pops` looks at hands and sees nothing."""
    out = []
    for s in "lr":
        A = c.axes(f"upperarm_{s}")
        d = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", A[:-1], A[1:]) - 1) / 2, -1, 1)))
        for i in range(len(d)):
            near = np.r_[d[max(0, i - 4):max(0, i - 1)], d[i + 2:i + 5]]
            if d[i] > least and len(near) and d[i] > ratio * near.max() and d[i] >= d[max(0, i - 1):i + 2].max() and not struck(hit, (i + 1) / c.fps):
                out.append((s, (i + 1) / c.fps, float(d[i])))
    return out


def hitches(c, hit=None, least=40, within=.14):
    """[(joint, side, second, degrees a second)]: a knee, elbow or wrist that is braked and goes on again (or gets a push) in the middle of one movement. Too small and too short to see as a jump in `pops`,
    but the eye calls it popping. A smooth movement speeds up once and slows down once. The number is how much speed it loses and gets back. A hit is allowed one."""
    out, L = [], {}
    bend = lambda u, f: np.degrees(np.arccos(np.clip(dot(norm(u), norm(f)), -1, 1)))
    for s in "lr":
        P = {n: c.place(f"{n}_{s}") for n in ("thigh", "calf", "foot", "upperarm", "forearm", "hand")}
        L["knee", s] = bend(P["calf"] - P["thigh"], P["foot"] - P["calf"])
        L["elbow", s] = bend(P["forearm"] - P["upperarm"], P["hand"] - P["forearm"])
        L["wrist", s] = bend(P["hand"] - P["forearm"], c.own(s)[..., 1])
    for (joint, s), x in L.items():
        if c.loop:
            x, first = np.concatenate([x[:-1]] * 3), len(x) - 1
        else:
            first = 0
        v = np.diff(x) * c.fps
        turns = [i for i in range(1, len(v) - 1) if (v[i] - v[i - 1]) * (v[i + 1] - v[i]) < 0]
        while len(turns) > 3:                                              # take out the smallest swing of the speed that lies between two larger ones, again and again
            size = abs(np.diff(v[turns]))
            i = 1 + int(np.argmin(size[1:-1]))
            a, b = turns[i], turns[i + 1]
            at = ((a + b) / 2 + .5 - first) / c.fps
            turned = v[a] * v[b] < 0 and max(abs(x[a + 1:b + 2] - x[a]).max(), abs(x[turns[i - 1]:b + 2] - x[b]).max()) > 6      # it really goes the other way, like a runner's knee as he lands
            if size[i] >= least and not turned and (b - a) / c.fps <= within and 0 <= at < (len(c) - c.loop) / c.fps and not struck(hit, at):
                out.append((joint, s, at, float(size[i])))
            del turns[i:i + 2]
    return sorted(out, key=lambda r: -r[3])


def feet(c, rig=None, hit=None):
    """{foot: dict(slide: cm a planted foot creeps in one stand, sink: cm the sole goes under the floor, held: seconds planted)}. rig: for the sole's shape. hit: (from, to), a time in which he is thrown about and his feet may be dragged."""
    out = {}
    for s in "lr":
        foot, toe, A, B = c.place(f"foot_{s}"), c.place(f"toe_{s}"), c.axes(f"foot_{s}"), c.axes(f"toe_{s}")
        down = c.down.get(s)
        if down is None:
            down = toe[:, 1] < np.percentile(toe[:, 1], 10) + .6
        slide, at = 0., 0.
        on = np.flatnonzero(down)
        for r in np.split(on, np.flatnonzero(np.diff(on) > 1) + 1) if len(on) else []:
            # a rolling foot turns about its toes or its heel; the ball is the point that may not move while both sole ends are down
            flat_ = [i for i in r if abs(A[i][1, 1]) < .06 and not struck(hit, i / c.fps)]
            if len(flat_) > 1:
                far = np.linalg.norm((toe[flat_] - toe[flat_[0]])[:, [0, 2]], axis=1).max()
                if far > slide:
                    slide, at = float(far), flat_[0] / c.fps
        sink = 0.
        if rig is not None:
            ends = [foot + A[..., 1] * rig.heel[2] - A[..., 0] * rig.sole, toe - B[..., 0] * (rig.sole + rig.ball[1]), toe + B[..., 1] * rig.toe_length - B[..., 0] * (rig.sole + rig.ball[1])]
            sink = float(max(0, -min(e[:, 1].min() for e in ends)))
        out[s] = dict(slide=slide, at=at, sink=sink, planted=float(np.mean(down)))
    return out


def leg_swing(c):
    """(what, value, limit) for legs that whip: how fast the hip swings, deg/s, and how far each knee rises and falls, cm. Meant for walks, crouched walks and runs, at the speed they are played at.
    The limits lie between twelve walks that a director threw out as "legs going wild" (hip 579-934 on the character he saw; knee 17-25 standing, 38-49 crouched) and ten he kept (up to 545; 12; 32)."""
    hips = (c.place("thigh_l") + c.place("thigh_r")) / 2
    leg = np.linalg.norm(c.place("thigh_l")[0] - c.place("calf_l")[0]) + np.linalg.norm(c.place("calf_l")[0] - c.place("foot_l")[0])
    speed = np.linalg.norm((hips[-1] - hips[0])[[0, 2]]) / (len(c) - 1) * c.fps
    rise = 35 if hips[:, 1].mean() < .8 * leg else 30 if speed > 300 else 14              # crouched, a run, a walk
    out = [("hip swings, deg/s", max(float(v.max()) for (j, _), v in turn_speeds(c).items() if j == "hip"), 560)]
    return out + [(f"{n} knee rises, cm", float(np.ptp(c.place(f"calf_{s}")[:, 1])), rise) for s, n in (("l", "left"), ("r", "right"))]


def landings(c):
    """{foot: [shares of the clip, 0-1, at which it comes down]}. Clips that a game blends must land each foot at the same share, or the mix slides both feet and sounds off the beat."""
    out = {}
    for s in "lr":
        d = np.asarray(c.down[s], bool)
        d = d[:-1] if c.loop else d
        out[s] = (np.flatnonzero(d & ~(np.roll(d, 1) if c.loop else np.append(True, d[:-1]))) / len(d)).round(3).tolist()
    return out


def rest_share(c, slow=.5):
    """{hand: share of the clip its speed against the chest is under `slow` m/s}. A fighter's weapon hand rests about 45 % of a fight; the one that looked "crazy" rested 6 %."""
    out = {}
    for s in "lr":
        x = np.einsum("nji,nj->ni", c.axes("chest"), c.place(f"hand_{s}") - c.place("chest"))
        v = np.linalg.norm(np.diff(x, axis=0), axis=1) * c.fps / 100
        out[s] = float((v < slow).mean())
    return out


def pulled_shoulders(c, ahead=22, seconds=.3):
    """[(side, from, to, degrees)]: a collar bone held at its end ahead, so that the arm is a little longer. The joints allow it and the hand arrives, but the shoulder comes out of sleeve and armour.
    A reach that was turned down stood 31 ahead for 2.8 s; blows, walks and poses people kept pass 22 for .07 s at most. How far up says nothing: a liked chop over the head has 33."""
    out = []
    for s, g in (("l", 1), ("r", -1)):
        v = np.einsum("nji,nj->ni", c.axes("chest"), c.axes(f"clavicle_{s}")[..., 0] * g)
        a = np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))
        on = np.flatnonzero(a > ahead)
        for r in np.split(on, np.flatnonzero(np.diff(on) > 2) + 1) if len(on) else []:
            if (r[-1] - r[0]) / c.fps >= seconds:
                out.append((s, r[0] / c.fps, r[-1] / c.fps, float(a[r].max())))
    return out


def odd_elbows(c, inward=32, outward=45, seconds=.3, slow=.7):
    """[(side, from, to, degrees)]: an arm that rests, or waits, with its elbow stuck out sideways or tucked in front of the breastbone. In a blow that may pass for a moment; held, it is the first thing people call broken."""
    out, J = [], joints(c)
    for s in "lr":
        x = np.einsum("nji,nj->ni", c.axes("chest"), c.place(f"hand_{s}") - c.place("chest"))
        calm = np.linalg.norm(np.gradient(x, axis=0), axis=1) * c.fps / 100 < slow
        v = J["elbow", s]["elbow, turned out"]
        for bad in (v > outward, v < -inward):
            on = np.flatnonzero(bad & calm)
            for r in np.split(on, np.flatnonzero(np.diff(on) > 2) + 1) if len(on) else []:
                if (r[-1] - r[0]) / c.fps >= seconds:
                    out.append((s, r[0] / c.fps, r[-1] / c.fps, float(v[r][np.argmax(abs(v[r]))])))
    return out


def inward_elbows(c, low=-10, high=155, straight=168):
    """{side: (least, most, [(from, to)])}: the elbow's turn about the line from shoulder to wrist, in every frame, blows too. 0 hangs straight down, + is out to its own side, 180 straight up, - is in, in front of
    the body. Under `low` or over `high` it points the wrong way. An arm straighter than `straight`, or one that hangs, has no side. With both hands on one handle this is the first thing people call broken."""
    out = {}
    for s, g in (("l", 1), ("r", -1)):
        S, E, H = (c.place(f"{n}_{s}") for n in ("upperarm", "forearm", "hand"))
        ax = norm(H - S)
        flat_ = lambda v: v - ax * dot(v, ax)[:, None]
        off, down = flat_(E - S), flat_(np.tile([0, -1., 0], (len(S), 1)))
        turn = np.degrees(np.arctan2(dot(np.cross(down, off), ax), dot(down, off))) * g
        own = c.axes("chest")[..., 0] * g                          # toward the arm's own side
        across = dot(np.cross(ax, down), own * g)
        behind, high_ = across < 0, ax[:, 1] > .5
        turn = np.where(behind, -turn, turn)                       # a hand behind the shoulder (a sword drawn from the back) swaps the two sides
        turn = np.where(high_, np.where(dot(norm(off), own) < -.35, -90., 90.), turn)      # a raised hand: "down" says nothing any more, only an elbow that points in past the head is wrong
        sure = np.degrees(np.arccos(np.clip(dot(norm(S - E), norm(H - E)), -1, 1))) <= straight
        sure &= ~((abs(across) < .2) & (dot(ax, own) > .3) & ~high_)      # nor one straight out to the side, a hand drawn back beside the shoulder: out and in change places there
        sure &= abs(ax[:, 1]) < .90                                # an arm that hangs (within 26 degrees) has no side either: its elbow points back, as in a walk
        on = np.flatnonzero(sure & ((turn < low) | (turn > high)))
        runs = np.split(on, np.flatnonzero(np.diff(on) > 2) + 1) if len(on) else []
        out[s] = (*((float(turn[sure].min()), float(turn[sure].max())) if sure.any() else (0., 0.)), [(r[0] / c.fps, r[-1] / c.fps) for r in runs])
    return out


def both_hold(c, rig, near=5.):
    """A row a frame: both fists are on the same handle."""
    out = np.zeros(len(c), bool)
    for p in c.props.values():
        on = np.ones(len(c), bool)
        for s in "lr":
            d = c.place(f"hand_{s}") + c.own(s) @ rig.hand[s].fist - p["at"]
            up = dot(d, p["R"][:, :, 1])
            on &= (np.linalg.norm(d - p["R"][:, :, 1] * up[:, None], axis=1) < near) & (up > -p["size"][1]) & (up < p["size"][0])
        out |= on
    return out


def open_hands(c, rig, near=2.5, seconds=.3):
    """[(side, prop, from, to)]: a handle lies in the fist's place and the fingers are not closed round it. In a whole-body picture nobody sees it; close up everybody does."""
    out = []
    for n, p in c.props.items():
        if not long(p):
            continue
        length, back = p["size"][:2]
        for s in "lr":
            tip = c.fingers.get(f"middle_2_{s}")
            d = c.place(f"hand_{s}") + c.own(s) @ rig.hand[s].fist - p["at"]
            up = dot(d, p["R"][:, :, 1])
            on = (np.linalg.norm(d - p["R"][:, :, 1] * up[:, None], axis=1) < near) & (up > -back) & (up < (11 if p["kind"].endswith("sword") else length - 20))
            bad = np.flatnonzero(on & (True if tip is None else tip[:, 0] > -.2))      # a closed finger's middle bone points back to the wrist
            for r in np.split(bad, np.flatnonzero(np.diff(bad) > 2) + 1) if len(bad) else []:
                if (r[-1] - r[0]) / c.fps >= seconds:
                    out.append((s, n, r[0] / c.fps, r[-1] / c.fps))
    return out


def empty_grips(c, rig, near=4.5, seconds=.1):
    """[(side, prop, what is wrong, from, to)]: the handle's line against the palm's bones and the fingers, in every frame. Closed fingers alone prove nothing: a handle can run through the back
    of the hand, or pass in front of the fingertips, while the fist is shut. In a real hold it lies 1.6-4.5 cm out of the palm's bones and the fingers go round it. grip_check.py measures the skin."""
    out = []
    for s in "lr":
        J, H, four = rig.J, rig.hand[s], ("index", "middle", "ring", "pinky")
        if any(f"{f}_{i}_{s}" not in J or f"{f}_{i}_{s}" not in c.fingers for f in four for i in (1, 2, 3)):
            continue
        size, knuckle = H.length / 9.5, {f: H.own.T @ (J[f"{f}_1_{s}"] - rig.pivot[f"hand_{s}"]) for f in four}
        out_of = norm(np.cross(np.mean(list(knuckle.values()), 0), knuckle["index"] - knuckle["pinky"]))
        out_of = out_of * (1 if out_of[2] > 0 else -1)
        for n, p in c.props.items():
            if not long(p):
                continue
            own = np.swapaxes(c.own(s), 1, 2)
            o, d = np.einsum("fij,fj->fi", own, p["at"] - c.place(f"hand_{s}")), np.einsum("fij,fj->fi", own, p["R"][:, :, 1])
            deep, round_, tips_ = [], [], []
            for f in four:
                joints = [np.tile(knuckle[f], (len(o), 1))]
                for i in (1, 2, 3):
                    end = J.get(f"{f}_{i + 1}_{s}", J.get(f"{f}_tip_{s}"))
                    joints.append(joints[-1] + c.fingers[f"{f}_{i}_{s}"] * (np.linalg.norm(end - J[f"{f}_{i}_{s}"]) if end is not None else 2.3 * size))
                beside = o + d * dot(knuckle[f] - o, d)[:, None]
                e = norm(np.cross(d, [0, 0, 1.]))
                way = np.unwrap([np.arctan2(dot(j - o, np.cross(d, e)), dot(j - o, e)) for j in joints], axis=0)
                deep.append(beside @ out_of / size), round_.append(np.degrees(abs(way[-1] - way[0]))), tips_.append(np.linalg.norm(joints[2] - o - d * dot(joints[2] - o, d)[:, None], axis=1) / size)
            deep, round_, tips_ = (np.median(x, axis=0) for x in (deep, round_, tips_))
            palm = np.mean(list(knuckle.values()), 0) * .6 + out_of * 2.5 * size
            up = dot(palm - o, d)
            on = (np.linalg.norm(palm - o - d * up[:, None], axis=1) < near * size) & (up > -p["size"][1]) & (up < (11 if p["kind"].endswith("sword") else p["size"][0])) & (round_ > 60) & (abs(d[:, 1]) > .64)      # held across the fingers: a lantern that hangs from the hand is no grip
            for what, bad in (("runs through the hand itself", deep < 1.6), ("lies away from the palm", deep > 4.5), ("lies away from the fingers", tips_ > 4.2)):
                bad = np.flatnonzero(on & bad)
                for r in np.split(bad, np.flatnonzero(np.diff(bad) > 2) + 1) if len(bad) else []:
                    if (r[-1] - r[0]) / c.fps >= seconds:
                        out.append((s, n, what, r[0] / c.fps, r[-1] / c.fps))
    return out


def blows(c):
    """For every event whose name begins with "hit": how the blow is built. [(name, {what: number})]. Good blows (measured on ones people liked): the weapon's peak is 5-7 times the wind-up's
    speed; hand, chest and weapon are fastest within 2-3 frames of the hit; the weapon keeps at least a third of its speed just after it and turns 60 degrees or more past it."""
    out, x, J = [], tips(c), joints(c)
    weapon = next((n for n in x if n.endswith(" tip")), None)
    speed = lambda p: np.linalg.norm(np.gradient(p, axis=0), axis=1) * c.fps / 100
    hand = next((dict(l="left hand", r="right hand").get(p["hand"]) for p in c.props.values() if p["hand"]), None) or max(("left hand", "right hand"), key=lambda n: speed(x[n]).max())
    q = np.einsum("nji,njk->nik", c.axes("chest")[:-1], c.axes("chest")[1:])
    chest = np.append(np.degrees(np.arccos(np.clip((np.trace(q, axis1=1, axis2=2) - 1) / 2, -1, 1))) * c.fps, 0)
    main = speed(x[weapon or hand])
    for n, s in c.events.items():
        if not n.startswith("hit"):
            continue
        i, near = round(s * c.fps), lambda v, a, b: (max(0, round((s - a) * c.fps)), min(len(c), round((s + b) * c.fps) + 1))
        a, b = near(0, .15, .15)
        w0, w1 = near(0, .55, -.15)
        peak = lambda v: (a + int(np.argmax(v[a:b]))) / c.fps - s
        row = {"speed at the hit, m/s": main[i], "peak, m/s": main[a:b].max(), "peak against wind-up": main[a:b].max() / max(np.median(main[w0:w1]), .05) if w1 > w0 else 0., "slowest before it (the hang), m/s": main[w0:a + 1].min(),
               "weapon peaks, s after the hit": peak(main), "hand peaks": peak(speed(x[hand])), "chest peaks": peak(chest), "speed 0.05 s after it, m/s": main[min(len(c) - 1, i + round(.05 * c.fps))], "chest turns at, deg/s": chest[a:b].max()}
        if weapon:
            along = c.props[weapon[:-4]]["R"][:, :, 1]
            row["at the hit still, % of its peak"] = 100 * row["speed at the hit, m/s"] / max(row["peak, m/s"], .05)
            go = np.gradient(x[weapon], axis=0)[i]
            if abs(dot(go, along[i])) < .8 * np.linalg.norm(go):                    # a thrust may stop, a cut goes through
                row["runs on in the 0.1 s after it, cm"] = float(np.linalg.norm(np.diff(x[weapon][i:i + round(.1 * c.fps) + 1], axis=0), axis=1).sum())
                row["of what its peak would do, %"] = 100 * row["runs on in the 0.1 s after it, cm"] / (max(row["peak, m/s"], .05) * 10)
            e = min(len(c) - 1, i + round(.2 * c.fps))
            row["weapon turns past it in 0.2 s, deg"] = float(np.degrees(np.arccos(np.clip(dot(along[i:e], along[i + 1:e + 1]), -1, 1))).sum())
        came = [k / c.fps - s for d in c.down.values() for k in np.flatnonzero(d[1:] & ~d[:-1]) + 1 if abs(k / c.fps - s) < .5]
        if came:
            row["the foot of the step lands, s after the hit"] = min(came, key=abs)
        s_ = "lr"[hand.startswith("right")]
        for f, word in (("l", "left"), ("r", "right")):
            row[f"{word} knee bent, deg"] = J["knee", f]["knee, bent"][i]
        out.append((n, {**row, "arm's length at the hit, %": 100 * np.linalg.norm(c.place(f"hand_{s_}") - c.place(f"upperarm_{s_}"), axis=1)[i] / (np.linalg.norm(c.place(f"forearm_{s_}")[i] - c.place(f"upperarm_{s_}")[i]) + np.linalg.norm(c.place(f"hand_{s_}")[i] - c.place(f"forearm_{s_}")[i]))}))
    return out


def frozen(c, still=1., seconds=.12):
    """[(from, to)]: hands, chest and weapon all stand still (under `still` cm a second) in the middle of a clip. A held pose that is one pose repeated looks like a stopped film: a body settles, sinks on ever slower, breathes,
    and its parts neither stop nor start together. Before the first motion and after the last one nothing is said."""
    x = [v for n, v in tips(c).items() if "hand" in n or n.endswith(" tip")] + [(c.place("upperarm_l") + c.place("upperarm_r")) / 2]
    v = np.max([np.linalg.norm(np.diff(p, axis=0), axis=1) for p in x], axis=0) * c.fps
    on, moves = np.flatnonzero(v < still), np.flatnonzero(v > 10 * still)
    runs = np.split(on, np.flatnonzero(np.diff(on) > 1) + 1) if len(on) and len(moves) else []
    return [(r[0] / c.fps, (r[-1] + 1) / c.fps) for r in runs if len(r) / c.fps > seconds and moves[0] < r[0] and moves[-1] > r[-1]]


def on_screen(c, ahead=.02, up=.07, fov=80., scale=88., before=.12, after=.10):
    """For every event that begins with "hit": the way of the weapon's head as the player sees it, from an eye `ahead`, `up` metres from the head bone that looks straight on (as render.py --eye).
    [(name, degrees of the stroke against level, how far it leaves a straight line, % of half the picture's height, how often it wiggles)]. A curve in the room can be straight on the screen, and only the screen counts for a player."""
    x = tips(c); weapon = next((n for n in x if n.endswith(" tip")), None)
    if not weapon:
        return []
    seen, out = x[weapon] - c.place("head") - np.array([0, up, ahead]) * scale, []
    for n, s in c.events.items():
        a, b = max(0, round((s - before) * c.fps)), min(len(c), round((s + after) * c.fps) + 1)
        p = seen[a:b] if n.startswith("hit") else seen[:0]
        p = p[p[:, 2] > 15]
        p = p[:, :2] / p[:, 2:] / np.tan(np.radians(fov / 2))
        p = p[(abs(p[:, 0]) < 1.78) & (abs(p[:, 1]) < 1)]
        if len(p) < 4 or np.linalg.norm(np.ptp(p, axis=0)) < .7:                    # a thrust is a point on the screen, not a stroke
            continue
        way = np.linalg.svd(p - p.mean(0))[2][0]
        off = (p - p.mean(0)) @ np.array([-way[1], way[0]])
        turns = np.diff(off)[abs(np.diff(off)) > .003]
        out.append((n, float(np.degrees(np.arctan2(abs(way[1]), abs(way[0])))), float(100 * (off.max() - off.min())), int((np.diff(np.sign(turns)) != 0).sum())))
    return out


def gathers(c, s, eye=(.02, .07), fov=80., scale=88.):
    """A hand that sinks, gathers and rises (a spell, a throw, a drink): how far it drops under where it began (real cm), how fast it rises at most (m/s), how long it is out of the player's picture (s).
    Play the clip at its SHORTEST length first: a rise that is calm over two seconds can shoot up in half a second."""
    hand, head = c.place(f"hand_{s}"), c.place("head")
    y = hand[:, 1] / scale
    seen = hand - head - np.array([0, eye[1], eye[0]]) * scale
    away = np.degrees(np.arctan2(abs(seen[:, 1]), np.maximum(seen[:, 2], 1e-6))) > fov / 2
    return float(100 * (y[0] - y.min())), float(max(0, np.diff(y).max()) * c.fps), float(away.sum() / c.fps)


def strays(c, most=35., slow=3., within=.25):
    """[(event, second, degrees)]: how far the weapon leaves the plane of its own stroke while it still runs out after a cut (faster than `slow` m/s, and .2 s at least). A cut goes on the way it came: a chop ends low in front of
    him, a slanted cut low on the other side. A blade that swings aside there makes no sense to anybody. Blows people liked: 1 to 14, the kit's combo 27."""
    x = tips(c); weapon = next((n for n in x if n.endswith(" tip")), None)
    if not weapon:
        return []
    along, go, out = c.props[weapon[:-4]]["R"][:, :, 1], np.gradient(x[weapon], axis=0), []
    speed = np.linalg.norm(go, axis=1) * c.fps / 100
    for n, s in c.events.items():
        i = round(s * c.fps)
        if not n.startswith("hit") or i >= len(c) or abs(dot(norm(go[i]), along[i])) > .8:      # a thrust has no plane
            continue
        plane, far = norm(np.cross(along[i], go[i])), []
        for j in range(i + 1, min(len(c), i + round(within * c.fps) + 1)):
            if speed[j] < slow and j > i + round(.2 * c.fps):
                break
            far.append((abs(np.degrees(np.arcsin(np.clip(along[j] @ plane, -1, 1)))), j / c.fps))
        if far and max(far)[0] > most:
            out.append((n, float(max(far)[1]), float(max(far)[0])))
    return out


def hops(c, least=1.2, slow=3., within=.8):
    """[(event, second, from m/s, to m/s)]: after a hit the weapon's head may only lose speed until it is slow (`slow` m/s) or the next hit's wind-up has begun. Pushed on again by more than `least` it hops, and people see a pop
    where no single frame jumps. The usual cause: a condition let go by a weight INSIDE a repeated solve, which lets go all at once at the end. Solve first, then blend the whole correction out once."""
    x = tips(c); weapon = next((n for n in x if n.endswith(" tip")), None)
    if not weapon:
        return []
    v = np.linalg.norm(np.diff(x[weapon], axis=0), axis=1) * c.fps / 100
    hits, out = sorted((s, n) for n, s in c.events.items() if n.startswith("hit")), []
    for k, (s, n) in enumerate(hits):
        a, b = round((s + .05) * c.fps), round(min([s + within] + [q - .25 for q, _ in hits[k + 1:k + 2]]) * c.fps)
        low = np.inf
        for i in range(a, min(b, len(v))):
            if v[i] < slow:
                break
            low = min(low, v[i])
            if v[i] > low + least:
                j = i + int(np.argmax(v[i:min(b, len(v), i + round(.1 * c.fps) + 1)]))
                out.append((n, i / c.fps, float(low), float(v[j])))
                break
    return out


def run_outs(c, within=.8, slow=1.5, near=12.):
    """[(event, side, {joint: speed gained again}, fastest turn of the fist round the handle, degrees it turned, how far the arm straightens after the hit, how far it folds back within .33 s)] for every arm that holds the
    weapon, from the hit until the weapon is slower than `slow` m/s, the fist from .05 s after the hit for all of `within`: it may go on turning on a weapon that lies still. Speeds in degrees a frame at 60 frames a second. The weapon's path can be smooth and the arm behind it still pop: "the right wrist still pops on the follow
    through". There wrist, forearm and upper arm ALL gained speed again (1.3, 1.2 and 1.7); one or two of them alone nobody minded."""
    def turning(R):
        q = np.einsum("nji,njk->nik", R[:-1], R[1:])
        return np.degrees(np.arccos(np.clip((np.trace(q, axis1=1, axis2=2) - 1) / 2, -1, 1))) * c.fps / 60
    x = tips(c); weapon = next((n for n in x if n.endswith(" tip")), None)
    if not weapon:
        return []
    prop, v, out = c.props[weapon[:-4]], np.linalg.norm(np.diff(x[weapon], axis=0), axis=1) * c.fps / 100, []
    hits = sorted((s, n) for n, s in c.events.items() if n.startswith("hit"))
    for i, (s, n) in enumerate(hits):
        a, end = round(s * c.fps) + 1, round(min([s + within] + [q - .25 for q, _ in hits[i + 1:i + 2]]) * c.fps)
        end = min(end, len(v))
        b = max(next((j for j in range(a, end) if v[j] < slow), end), a + 2)
        for side in "lr":
            hand = c.place(f"hand_{side}")
            if np.linalg.norm(np.cross(hand - prop["at"], prop["R"][:, :, 1]), axis=1)[a:end + 1].max() > near or end < a + round(.05 * c.fps) + 2:
                continue
            R = {k: c.axes(f"{k}_{side}") for k in ("upperarm", "forearm", "hand")}
            speeds = {"wrist": turning(np.einsum("nji,njk->nik", R["forearm"], R["hand"])), "forearm": turning(R["forearm"]), "upper arm": turning(R["upperarm"])}
            again = {k: float((w[a:b] - np.minimum.accumulate(w[a:b])).max()) for k, w in speeds.items()}
            fist = turning(np.einsum("nji,njk->nik", R["hand"], prop["R"]))[a + round(.05 * c.fps):end]
            u, f = norm(c.place(f"forearm_{side}") - c.place(f"upperarm_{side}")), norm(hand - c.place(f"forearm_{side}"))
            bend = np.degrees(np.arccos(np.clip(dot(u, f), -1, 1)))
            least = a + int(bend[a:b].argmin())
            out.append((n, side, again, float(fist.max()), float(fist.sum() * 60 / c.fps), float(bend[a] - bend[least]), float(bend[least:least + round(.33 * c.fps) + 1].max() - bend[least])))
    return out


def jerks_home(c, least=160., near=.15, after=.35):
    """[(part, side, second, deg/s)]: an upper arm or forearm that bursts and brakes again within `near` s on the way back from the last hit. No single frame jumps, but the eye calls it an elbow popping.
    Two versions people turned down: 181 and 188; clips they liked: up to 146."""
    hits, out, w = [s for n, s in c.events.items() if "hit" in n], [], int(round(near * c.fps))
    if not hits:
        return out
    chest = c.axes("chest")
    for s in "lr":
        for part in ("upperarm", "forearm"):
            R = np.einsum("nji,njk->nik", chest, c.axes(f"{part}_{s}"))
            v = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", R[:-1], R[1:]) - 1) / 2, -1, 1))) * c.fps
            for i in range(max(w, int((max(hits) + after) * c.fps)), len(v) - w):
                burst = v[i] - max(v[i - w:i].min(), v[i + 1:i + w + 1].min())
                if v[i] == v[i - w:i + w + 1].max() and burst > least:
                    out.append((part, s, (i + .5) / c.fps, float(burst)))
    return out


def cut_seconds(c):
    """[(hit, s)]: how long each cut takes from half its top speed to the hit. Over .15 s people call the swing slow, however good the wind-up is."""
    out = []
    for tip in [p["at"] + p["R"][:, :, 1] * p["size"][0] for p in list(c.props.values())[:1] if p["kind"] != "ball"] if c.props else [tips(c)[leader(c)]]:
        v = np.r_[0, np.linalg.norm(np.diff(tip, axis=0), axis=1)]
        for k, s in c.events.items():
            h = min(int(round(s * c.fps)), len(v) - 1)
            if "hit" in k and h > 2:
                a = max(0, h - int(.8 * c.fps))
                top = a + int(np.argmax(v[a:h + 2]))
                slow = [i for i in range(a, top) if v[i] < v[top] / 2]
                out.append((k, (h - (slow[-1] if slow else a)) / c.fps))
    return out


def restarts(c, least=.7, slow=3., apart=.6, before=1.5):
    """A wind-up is one move: from its start (`before` seconds before the first hit at most) to the hang the weapon's head, or an empty hand (then .4 m/s count), speeds up once and slows down once. A raise that stuttered was
    missed in sampled frames and seen at once in motion. Between two hits the weapon's head may rest where the blow has run out and once more in the hang before the next, no more, and the two not close together. [(first hit, second hit, [(second, m/s) of every slowest point])]
    where it slows down and is pushed on again, by at least `least` m/s, more often than that or within `apart` seconds: that reads as choppy. Above `slow` m/s it is no rest."""
    what, hits, out = leader(c), sorted(s for n, s in c.events.items() if n.startswith("hit")), []
    least = least if what.endswith(" tip") else .4
    v = np.linalg.norm(np.gradient(tips(c)[what], axis=0), axis=1) * c.fps / 100
    for a, b in zip([max(0, s - before) for s in hits[:1]] + hits, hits):
        rests, low, high, falling = [], None, v[round(a * c.fps)], True
        for i in range(round(a * c.fps), round(b * c.fps) + 1):
            if falling:
                low = i if low is None or v[i] < v[low] else low
                if v[i] > v[low] + least:
                    rests += [(low / c.fps, float(v[low]))] if v[low] < slow else []
                    falling, high = False, v[i]
            else:
                high = max(high, v[i])
                if v[i] < high - least:
                    falling, low = True, i
        if len(rests) > 2 or a in hits and any(q - p < apart for (p, _), (q, _) in zip(rests, rests[1:])):
            out.append((a, b, rests))
    return out


def across(c, fast=3.):
    """[(hit, degrees, degrees)] of the weapon's head or the hand, seen from his own hips: how far its way at the hit points off the line he looks along (a jab under 35, a thrust 10, cuts 50 to 80), and the sharpest corner of the way
    in a thirtieth of a second while it is faster than `fast` m/s (one arc: a hand 35, a weapon 30 to 60)."""
    p, every, out = tips(c)[leader(c)] - c.place("pelvis"), max(1, round(c.fps / 30)), []
    apart = lambda a, b: np.degrees(np.arccos(np.clip(dot(norm(a), norm(b)), -1, 1)))
    for n, s in c.events.items():
        h = round(s * c.fps)
        if n.startswith("hit") and h < len(c):
            a, b = (int(np.clip(h + round(x * c.fps), 0, len(c) - 1)) for x in (-.07, .04))
            step = np.diff(p[max(0, h - round(.5 * c.fps)):h + round(.2 * c.fps) + 1:every], axis=0)
            quick = np.linalg.norm(step, axis=1) * c.fps / every / 100 > fast
            out.append((n, float(apart(p[b] - p[a], c.axes("head")[h, :, 2] * [1, 0, 1])), float((apart(step[:-1], step[1:]) * (quick[:-1] & quick[1:])).max())))
    return out


def seen_by(c, other, ahead=.02, up=.07, fov=80., scale=88., before=.25):
    """What the one who is struck sees of it, looking level the way his head faces: [(hit, % of the last `before` seconds in which the hand or the weapon's head is in his picture, degrees it is under his eyes at the hit)]."""
    n, out = min(len(c), len(other)), []
    front = norm(other.axes("head")[:n, :, 2] * [1, 0, 1])
    d = tips(c)[leader(c)][:n] - other.place("head")[:n] - (front * ahead + [0, up, 0]) * scale
    deep, wide = dot(d, front), abs(dot(d, np.cross([0, 1., 0], front)))
    most = np.tan(np.radians(fov / 2)) * np.maximum(deep, 0)
    seen = (abs(d[:, 1]) < most) & (wide < 1.78 * most)
    for name, s in c.events.items():
        h = round(s * c.fps)
        if name.startswith("hit") and h < n:
            out.append((name, float(100 * seen[max(0, h - round(before * c.fps)):h + 1].mean()), float(np.degrees(np.arctan2(-d[h, 1], np.hypot(deep, wide)[h])))))
    return out


def ready_arms(c):
    """{side: (degrees the forearm points ahead of straight down, on average, share of the time the hand rests on the other arm or its own thigh)}. A free hand held ahead of him reads as "ready to fight", however low it is."""
    out, tip = {}, {s: c.place(f"hand_{s}") + c.own(s)[..., 0] * 9 for s in "lr"}

    def off(p, a, b):
        d = b - a
        return np.linalg.norm(p - a - d * np.clip(dot(p - a, d) / dot(d, d), 0, 1)[:, None], axis=1)
    for s, o in ("lr", "rl"):
        f = np.einsum("nji,nj->ni", c.axes("pelvis"), c.place(f"hand_{s}") - c.place(f"forearm_{s}"))
        ahead = np.degrees(np.arctan2(f[:, 2], -f[:, 1]))
        in_front = np.einsum("nji,nj->ni", c.axes("pelvis"), tip[s] - c.place(f"thigh_{s}"))[:, 2] > 8
        rests = (off(tip[s], c.place(f"forearm_{o}"), tip[o]) < 14) | (in_front & (off(tip[s], c.place(f"thigh_{s}"), c.place(f"calf_{s}")) < 18))
        out[s] = float(ahead[~rests].mean()) if (~rests).any() else 0., float(rests.mean())
    return out


def meant(c, what):
    """[(what, value, least, most, unit)] for a clip that is meant to be a "swipe", a "reaction", a "death", a "limp" or a "calm" stand: what makes it one. None: no limit on that side."""
    if what == "swipe":                                        # a claw or a fist that is to rake sideways, and shoots straight at the target first, is a jab
        return [row for n, way, corner in across(c) for row in ((f"{n}: goes across the line he looks along", way, 45, None, "deg"), (f"{n}: sharpest corner in the strike", corner, None, 70 if leader(c).endswith(" tip") else 45, "deg in 1/30 s"))]
    if what == "reaction":                                     # a blow that straightens a crooked creature turns it into another one
        lean = np.degrees(np.arccos(np.clip(c.axes("chest")[:, 1, 1], -1, 1))) * np.sign(c.axes("chest")[:, 2, 1])
        return [("of his own stoop is left at the least", float(100 * lean.min() / lean[0]), 50, None, "%")] if lean[0] > 15 else []
    if what == "calm":                                         # "arms are in combat position ready to fight": forearms 28 and 22 degrees ahead with nothing under the hands; 3 and 2 read as relaxed
        return [(f"{dict(l='left', r='right')[s]} forearm points ahead with the hand in the air", v, None, 15, "deg") for s, (v, rests) in ready_arms(c).items()]
    if what == "limp":
        land, down = landings(c), {s: np.asarray(c.down[s][:-1], bool) for s in "lr"}
        if not c.loop or any(len(v) != 1 for v in land.values()):
            raise ValueError("a limp is judged on a loop of two steps")
        step = (land["r"][0] - land["l"][0]) % 1
        y = c.place("pelvis")[:-1, 1]
        low = [y[down[s] & ~down[o]].mean() if (down[s] & ~down[o]).any() else y[down[s]].min() for s, o in ("lr", "rl")]      # while it carries him alone
        return [("the longer step, share of the cycle", 100 * max(step, 1 - step), 58, None, "%"), ("one foot is down shorter than the other, by", 100 * abs(down["l"].mean() - down["r"].mean()), 10, None, "% of the cycle"),
                ("the hips ride lower on one leg, by", float(abs(low[0] - low[1])), 1, None, "cm")]
    tail = c.at[-round(.3 * c.fps) - 1:]                          # a death: he comes to rest, and lies as a body lies
    out = [("fastest point in the last .3 s", float(np.linalg.norm(np.diff(tail, axis=0), axis=-1).max() * c.fps), None, 2, "cm/s"), ("deepest joint under the floor", float(max(0, -c.at[..., 1].min())), None, 0, "cm")]
    out += [("nearly still before he lies, seconds", b - a, None, .25, "s") for a, b in frozen(c, 8, .25)]
    for s, n in (("l", "left"), ("r", "right")):
        own = c.own(s)[-1]
        chain = [c.fingers[f"middle_{i}_{s}"][-1] * much for i, much in ((1, 4.5), (2, 2.8), (3, 2.2)) if f"middle_{i}_{s}" in c.fingers] or [np.array([9.5, 0, 0])]
        tip, wrist = (c.place(f"hand_{s}")[-1] + own @ (np.sum(chain, axis=0) + [9.4, 0, 0]))[1], c.place(f"hand_{s}")[-1, 1]
        out += [(f"{n} fingertips under the floor", float(max(0, -tip)), None, 1, "cm")] + ([(f"{n} wrist stands over its fingertips on the floor", float(wrist - tip), None, 5, "cm")] if tip < 3 else [])
    return out


def seam(c, other=None, leave=()):
    """How far the last frame is from its own first, or from the first of another clip that follows it: (cm, without the level travel; degrees). leave: how the names of parts begin that do not count."""
    o = other or c
    both = [n for n in c.parts if n in o.parts and not n.startswith(tuple(leave))]
    i, j = [o.parts.index(n) for n in both], [c.parts.index(n) for n in both]
    P, Z = o.at[0, i] - o.at[0, 0] * [1, 0, 1], c.at[-1, j] - c.at[-1, 0] * [1, 0, 1]
    q = np.einsum("pji,pjk->pik", o.A[0, i], c.A[-1, j])
    for n in o.props if other else ():
        if n in c.props:                                       # the weapon must lie the same way, too
            P, Z = np.vstack([P, o.props[n]["at"][0] - o.at[0, 0] * [1, 0, 1]]), np.vstack([Z, c.props[n]["at"][-1] - c.at[-1, 0] * [1, 0, 1]])
            q = np.concatenate([q, (o.props[n]["R"][0].T @ c.props[n]["R"][-1])[None]])
    return float(np.linalg.norm(P - Z, axis=1).max()), float(np.degrees(np.arccos(np.clip((np.trace(q, axis1=1, axis2=2) - 1) / 2, -1, 1))).max())


def changed(c, old, since):
    """From `since` seconds of c to its end against the same number of last frames of the clip it was made from: (cm, degrees, second of the worst place, what). For a clip of which only the part before that was to change."""
    n = len(c) - round(since * c.fps)
    if c.fps != old.fps or not 0 < n <= min(len(c), len(old)):
        raise ValueError(f"nothing to compare: {n} frames from {since} s on, {len(old)} in the old clip, {c.fps} and {old.fps} frames a second")
    if set(c.parts) != set(old.parts) or set(c.props) != set(old.props) or set(c.fingers) != set(old.fingers):
        raise ValueError("the two clips do not have the same parts, props and fingers")
    turn = lambda A, B: np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", A, B) - 1) / 2, -1, 1)))
    rows = [(np.linalg.norm(c.place(p)[-n:] - old.place(p)[-n:], axis=1), turn(c.axes(p)[-n:], old.axes(p)[-n:]), p) for p in c.parts]
    rows += [(np.linalg.norm(p["at"][-n:] - old.props[k]["at"][-n:], axis=1), turn(p["R"][-n:], old.props[k]["R"][-n:]), k) for k, p in c.props.items()]
    rows += [(np.zeros(n), 2 * np.degrees(np.arccos(np.clip(abs((v[-n:] * old.fingers[b][-n:]).sum(-1)), 0, 1))).reshape(n, -1).max(1), b) for b, v in c.fingers.items()]
    cm, deg, what = max(rows, key=lambda r: max(r[0].max() / .1, r[1].max() / .5))
    i = int(np.argmax(np.maximum(cm / .1, deg / .5)))
    return float(max(r[0].max() for r in rows)), float(max(r[1].max() for r in rows)), (len(c) - n + i) / c.fps, what


USUAL = {"thigh ahead": (20, 16, 8, -2, -12, -20, -15, 2, 16, 22), "knee bent": (4, 17, 16, 9, 6, 11, 36, 60, 45, 12), "ankle, toes up": (0, -4, 3, 6, 9, 7, -16, -8, 0, 1)}


def gait(c):
    """One loop of a walk at each tenth of the cycle from the left heel's landing: {joint: (his degrees, a usual healthy adult's at an easy pace)}. A stylised walk may differ; know where and why."""
    at = np.flatnonzero(~np.roll(c.down["l"][:-1], 1) & c.down["l"][:-1]) if "l" in c.down else []
    n, first = len(c) - 1, int(at[0]) if len(at) else 0
    k = (first + np.arange(10) * n / 10).round().astype(int) % n
    ahead = norm(c.axes("pelvis")[..., 2].mean(0) * [1, 0, 1])
    lean = lambda a, b: (lambda v: np.degrees(np.arctan2(v @ ahead, -v[:, 1])))(c.place(b) - c.place(a))[k]
    thigh, shin, J = lean("thigh_l", "calf_l"), lean("calf_l", "foot_l"), joints(c)
    return {n_: (his, USUAL[n_]) for n_, his in (("thigh ahead", thigh), ("knee bent", thigh - shin), ("ankle, toes up", J["ankle", "l"]["ankle, toes up"][k]))}


def alive(c, aimed=False):
    """[(what, value, least, unit)] for a walk that travels: how far apart the ankles pass each other, and whether chest, head and shoulders live. A walk with perfect legs under a still upper body looks dead, and feet on one
    line look like a rope walk. aimed: a game holds chest and head to where the player aims. If they never turn at all then, the shoulders and the rise and fall are all there is, and they are judged instead."""
    c = c.repeated(2) if c.loop else c
    P, two = c.place, lambda v: float(np.ptp(v))
    go = norm((P("pelvis")[-1] - P("pelvis")[0]) * [1, 0, 1])
    side = np.cross([0, 1., 0], go)
    apart = P("foot_l") - P("foot_r")
    ahead, pelvis = apart @ go, float(np.median(np.linalg.norm(P("thigh_l") - P("thigh_r"), axis=1)))
    passing = np.flatnonzero(np.sign(ahead[1:]) != np.sign(ahead[:-1]))
    out = [("ankles apart as they pass", float(np.abs(apart @ side)[passing].min()), .62 * pelvis, "cm")] if len(passing) else []
    turns = {}
    for b in ("chest", "head"):
        r = np.stack([side, [0, 1., 0], go]) @ c.axes(b)
        turns[b] = [two(np.degrees(v)) for v in (np.unwrap(np.arctan2(r[:, 0, 2], r[:, 2, 2])), np.arcsin(np.clip(-r[:, 1, 2], -1, 1)), np.arctan2(r[:, 1, 0], r[:, 1, 1]))]
    if aimed and max(turns["chest"] + turns["head"]) < .1:
        both = (P("upperarm_l") + P("upperarm_r"))[:, 1] / 2 - P("chest")[:, 1]
        return out + [("chest and head are pinned; both shoulders dip", two(both), .5, "cm"), ("chest and head are pinned; he rises and falls", two(P("head")[:, 1]), 1.5, "cm")]
    return out + [("chest turns", turns["chest"][0], 5, "deg"), ("chest nods and leans", float(np.hypot(*turns["chest"][1:])), 3.5, "deg"), ("head turns, nods and leans", float(np.linalg.norm(turns["head"])), 3.5, "deg")]


def loose(c):
    """[(what, value, least, unit)] for the free arms of a walk: how far the hand turns against its forearm in the direction of the swing, as a share of the forearm's own swing (3-6 %: upper arm, forearm and hand are one stiff
    piece), and how much the two elbows differ (exact mirrors look like a machine). Nothing for arms that hold something or hardly swing."""
    c = c.repeated(2) if c.loop else c
    go = norm(c.axes("chest")[..., 2].mean(0) * [1, 0, 1])                    # arms swing with the chest, whichever way he walks
    ahead = lambda v: np.degrees(np.unwrap(np.arctan2(v @ go, -v[:, 1])))
    held, share, bent = "".join(p["hand"] for p in c.props.values()), [], []
    for s in "lr":
        fore = c.place(f"hand_{s}") - c.place(f"forearm_{s}")
        swing = np.ptp(ahead(fore))
        if s in held or swing < 20:
            continue
        share.append(100 * np.ptp(ahead(c.own(s)[..., 0]) - ahead(fore)) / swing)
        upper = norm(c.place(f"forearm_{s}") - c.place(f"upperarm_{s}"))
        bend = np.degrees(np.arccos(np.clip((upper * norm(fore)).sum(1), -1, 1)))
        bent.append((bend.min(), bend.max()))
    out = [("hand turns against its forearm, share of the swing", float(np.mean(share)), 8, "%")] if share else []
    return out + [("elbows differ, left and right", float(np.abs(np.subtract(*bent)).sum()), 1.5, "deg")] if len(bent) == 2 else out


def arms_along(c):
    """[(what, cm, least, unit)] for free arms in a walk that goes sideways of the chest: how far the hands swing across the chest, against their shoulders. Arms go along the way he walks; if they only swing ahead and back,
    he strafes with the arms of somebody walking straight on. People have 5 to 12 cm in an ordinary sidestep. Nothing for a walk within 20 degrees of straight ahead or back, and for arms that hold something."""
    c = c.repeated(2) if c.loop else c
    face, go = norm((c.axes("chest")[..., 2] * [1, 0, 1]).mean(0)), (c.place("pelvis")[-1] - c.place("pelvis")[0]) * [1, 0, 1]
    side = np.cross([0, 1., 0], face)
    share, held = abs(norm(go) @ side), "".join(p["hand"] for p in c.props.values())
    swing = [float(np.ptp((c.place(f"hand_{s}") - c.place(f"upperarm_{s}")) @ side)) for s in "lr" if s not in held]
    return [("hands swing sideways, the way he goes", float(np.mean(swing)), float(5 * share), "cm")] if swing and share > .34 else []


def head_sways(c):
    """(cm the head goes from side to side, the most) in a walk that travels. People do 5 to 9, but on a game character that reads as too much. A head that is pinned upright by an aim rig only slides, and that shows from 1.5."""
    c = c.repeated(2) if c.loop else c
    head, way = c.place("head"), (c.place("pelvis")[-1] - c.place("pelvis")[0]) * [1, 0, 1]
    side = np.ptp((head - np.linspace(0, 1, len(head))[:, None] * way) @ np.cross([0, 1., 0], norm(way)))
    pinned = np.ptp(c.axes("head"), axis=0).max() < .002
    return float(side), 1. if pinned else 5.


def walk(c):
    """What people judge a walk by: step length and width, the knee as the heel lands, elbow and upper arm range, bob and sway."""
    J, out = joints(c), {}
    face = c.axes("pelvis")[..., 2]
    ahead = norm((c.place("pelvis")[-1] - c.place("pelvis")[0]) * [1, 0, 1]) if np.linalg.norm((c.place("pelvis")[-1] - c.place("pelvis")[0])[[0, 2]]) > 5 else norm(face.mean(0) * [1, 0, 1])
    side = np.cross([0, 1., 0], ahead)
    apart = c.place("foot_l") - c.place("foot_r")
    out["step length, cm"] = float(np.abs(apart @ ahead).max())
    both = c.down["l"] & c.down["r"] if len(c.down) == 2 else np.abs(apart @ ahead) > .9 * np.abs(apart @ ahead).max()
    out["feet apart sideways, cm"] = float(np.abs((apart @ side)[both]).mean()) if both.any() else 0.
    for s, n in (("l", "left"), ("r", "right")):
        u = norm(c.place(f"forearm_{s}") - c.place(f"upperarm_{s}"))
        swing_ = np.degrees(np.arctan2(u @ ahead, -u[:, 1]))
        e, k = J["elbow", s]["elbow, bent"], J["knee", s]["knee, bent"]
        out[f"{n} upper arm swings, deg"] = (float(swing_.min()), float(swing_.max()))
        out[f"{n} elbow, deg"] = (float(e.min()), float(e.max()))
        out[f"{n} knee, deg"] = (float(k.min()), float(k.max()))
    between = apart @ ahead
    for s, n, g in (("l", "left", 1), ("r", "right", -1)):          # as the other foot swings past this one: a leg that stays bent here is a sneak, not a walk
        k, near = J["knee", s]["knee, bent"], np.abs(between) < 6
        near &= c.down.get(s, near) & ~c.down.get("r" if s == "l" else "l", ~near)
        if near.any():
            out[f"{n} knee as the other passes, deg"] = float(k[near].min())
    for s, n, q in (("l", "left", "r"), ("r", "right", "l")):       # the push: a rear foot that is only picked up makes him trudge, though every joint is fine
        if len(c.down) < 2:
            break
        off, on = np.flatnonzero(c.down[s][:-1] & ~c.down[s][1:]), np.flatnonzero(~c.down[q][:-1] & c.down[q][1:]) + 1
        if len(off) and face.mean(0) @ ahead > 0:                   # walking backward he leaves over the heel
            out[f"{n} heel up as its toes leave, deg"] = float(-np.degrees(np.arcsin(np.clip(c.axes(f"foot_{s}")[off, 1, 1], -1, 1))).min())
        if len(on):
            out[f"{n} knee as the other heel lands, deg"] = float(J["knee", s]["knee, bent"][on].max())
    if c.loop:                                                      # arm against the opposite leg, by the slowest wave of each
        wave = lambda b, a: np.angle(np.fft.rfft((lambda u: np.arctan2(u @ ahead, -u[:, 1]))(norm(c.place(b) - c.place(a)))[:-1])[1])
        late = np.degrees(wave("calf_l", "thigh_l") - wave("forearm_r", "upperarm_r"))
        out["right arm behind the left leg, % of a cycle"] = float((late + 180) % 360 - 180) / 3.6
    out["hips rise and fall, cm"], out["hips sway, cm"] = float(np.ptp(c.place("pelvis")[:, 1])), float(np.ptp(c.place("pelvis") @ side))
    return out
