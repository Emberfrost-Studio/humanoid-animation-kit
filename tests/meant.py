"""What a clip is meant to be (check.py --as), a turn the game makes, a wind-up in jerks, and what the other one sees: a good clip passes each, the fault people named does not.

    python meant.py punch.npz swipe.npz walk.npz limp.npz throw_victim.npz"""
import copy
import sys
from pathlib import Path
from types import SimpleNamespace as N

import numpy as np

kit = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(kit / "scripts"), str(kit / "scripts" / "tools")]
from check import hangs                                        # noqa: E402
from hak import checks                                         # noqa: E402
from hak.arms import norm                                      # noqa: E402
from hak.body import ry                                        # noqa: E402
from hak.clip import Clip                                      # noqa: E402

punch, swipe, walk, limp, victim = (Clip.load(p) for p in sys.argv[1:])
wrong = lambda c, what: [n for n, v, least, most, _ in checks.meant(c, what) if least is not None and v < least or most is not None and v > most]


def with_hand(c, move):
    """The clip with its right hand's place changed: move(place, second)."""
    c = copy.deepcopy(c)
    k = c.parts.index("hand_r")
    c.at[:, k] = move(c.at[:, k], c.t[:, None])
    return c


# a jab is no swipe; nor is a hand that shoots at the target first and then goes sideways
assert not wrong(swipe, "swipe") and wrong(punch, "swipe"), checks.across(punch)
h = swipe.events["hit"]
ways = [(h - .2, -45, 60, -20), (h - .1, -40, 60, 0), (h, -35, 50, 60), (h + .1, 30, 40, 60), (h + .2, 45, 30, 40)]
hook = with_hand(swipe, lambda at, t: swipe.place("pelvis") * [1, 0, 1] + np.column_stack([np.interp(t[:, 0], [w[0] for w in ways], [w[k] for w in ways]) for k in (1, 2, 3)]) + [0, 60, 0])
assert any("corner" in n for n in wrong(hook, "swipe")), checks.across(hook)

# an empty hand's wind-up is one move, and its strike is quick
slow_on = lambda c, a, b, much: with_hand(c, lambda at, t: np.column_stack([np.interp(t[:, 0] + much * np.sin(2 * np.pi * np.clip((t[:, 0] - a) / (b - a), 0, 1) * 3), c.t, at[:, k]) for k in range(3)]))
assert checks.restarts(slow_on(swipe, .05, .5, .03)) and not checks.restarts(swipe) and not checks.restarts(punch), "a raise that stutters"
assert checks.cut_seconds(swipe)[0][1] < .15 < checks.cut_seconds(swipe.timed((h - .3, h + .1, .5, .03)))[0][1], "a slow strike"

# what the struck one sees, standing opposite: with room between them the claw is in his picture, nose to nose it passes under his eyes, behind his back he sees nothing


def opposite(away, back=(-1., 1, -1)):
    man, back = copy.deepcopy(walk), np.diag(back)
    man.at, man.A = np.tile(walk.at[0] @ back + [0, 0, away], (len(swipe), 1, 1)), np.tile(back @ walk.A[0], (len(swipe), 1, 1, 1))
    return checks.seen_by(swipe, man)[0]


near, far, away = opposite(75), opposite(150), opposite(75, (1., 1, 1))
assert near[2] > 45 > 30 > far[2] and far[1] == 100 and away[1] < 30, (near, far, away)

# a crooked creature that a blow straightens
bow = lambda *deg: N(axes=lambda n: np.array([[[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]] for a in np.radians(deg)]))
assert not wrong(bow(33, 26, 20, 33), "reaction") and wrong(bow(33, 10, -2, 33), "reaction") and not wrong(bow(4, -8, 4), "reaction"), "stoop"

# a calm stand does not hold its hands ready; hands laid together may be ahead of him


def standing(ahead, apart=62.):
    """Straight legs, both forearms so many degrees ahead, the knuckles so far apart."""
    c, a = copy.deepcopy(walk), np.radians(ahead)
    c.at, c.A = np.repeat(walk.at[:1], 5, 0), np.tile(np.eye(3), (5, len(walk.parts), 1, 1))
    for s, g in (("l", 1), ("r", -1)):
        elbow, hand, wrist = c.parts.index(f"forearm_{s}"), c.parts.index(f"hand_{s}"), np.array([0, -np.cos(a), np.sin(a)])
        c.at[:, c.parts.index(f"calf_{s}")] = c.at[:, c.parts.index(f"thigh_{s}")] - [0, 42, 0]
        c.at[:, hand] = c.at[:, c.parts.index("pelvis")] + [g * apart / 2, -5, 25 * np.sin(a)] - wrist * 9
        c.at[:, elbow] = c.at[:, hand] - wrist * 26
        c.A[:, hand] = np.column_stack([wrist, np.cross([g, 0, 0], wrist), [g, 0, 0]]) @ c.hand[s].T
    return c


assert not wrong(standing(4), "calm") and len(wrong(standing(28), "calm")) == 2 and not wrong(standing(28, 8), "calm"), checks.ready_arms(standing(28))

# an elbow that jumps round the line from shoulder to wrist while the hand goes on
rolled, k, a = copy.deepcopy(walk), walk.parts.index("upperarm_r"), np.radians(11)
rolled.A[15:, k] = rolled.A[15:, k] @ np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
assert [s for s, *_ in checks.snaps(rolled)] == ["r"] and not checks.pops(rolled) and not any(map(checks.snaps, (walk, swipe, punch))), checks.snaps(rolled)

# a shoulder pulled out of its sleeve to make the arm longer; the joints allow it, so nothing else sees it
pulled = copy.deepcopy(walk)
pulled.A[:, pulled.parts.index("clavicle_l")] = pulled.axes("chest") @ ry(-30)
assert [x[0] for x in checks.pulled_shoulders(pulled)] == ["l"] and not any(map(checks.pulled_shoulders, (walk, swipe, punch))), checks.pulled_shoulders(pulled)

# even steps are no limp
assert not wrong(limp, "limp") and len(wrong(walk, "limp")) == 3, checks.meant(limp, "limp")

# the dead lie and are still
assert "fastest point in the last .3 s" in wrong(victim, "death"), "the simulation still creeps"
dead = victim.comes_to_rest()
assert wrong(dead, "death") == ["right wrist stands over its fingertips on the floor"] and [n for n, *_ in hangs(dead)] == ["forearm_r"], "an arm that stands on its fingertips"
arm = [dead.parts.index(f"{n}_r") for n in ("upperarm", "forearm", "hand")]
for i, high in enumerate((4.5, 3, 3)):                         # shoulder, elbow, wrist: turned until elbow, wrist and knuckles are so high; what hangs on it comes along
    k, p, R = arm[i:], dead.at[-1].copy(), dead.A[-1].copy()
    v = p[arm[i + 1]] - p[k[0]] if i < 2 else dead.own("r")[-1, :, 0] * 9
    down = high - p[k[0], 1]
    a, b = norm(v), norm(norm(v * [1, 0, 1]) * np.sqrt(v @ v - down ** 2) + [0, down, 0])
    K = np.outer(b, a) - np.outer(a, b)
    turn = np.eye(3) + K + K @ K / (1 + a @ b)
    dead.at[90:, k], dead.A[90:, k] = p[k[0]] + (p[k] - p[k[0]]) @ turn.T, turn @ R[k]
assert not wrong(dead, "death") and not hangs(dead), (wrong(dead, "death"), hangs(dead))
still = copy.deepcopy(victim)                                  # on the way down everything stops for a third of a second
i = np.sort(np.r_[np.arange(len(still)), np.full(11, round(2.6 * still.fps))])
still.at, still.A = still.at[i], still.A[i]
assert any("nearly still" in n for n in wrong(still, "death")) and not any("nearly still" in n for n in wrong(victim, "death")), "a fall that stops"
dead.at[-1, dead.parts.index("hand_r"), 1] = -2
assert "deepest joint under the floor" in wrong(dead, "death")

# the game turns him: feet planted in the world pass, feet planted in the clip are dragged about
clip = swipe.turned(-90, 0, .63)
creeps = lambda c: max(f["slide"] for f in checks.feet(c).values())
assert creeps(clip.turned(90, 0, .63)) < .1 < 5 < creeps(swipe.turned(90, 0, .63)) and abs(clip.turned(90, 0, .63).A - swipe.A).max() < 1e-9, creeps(clip.turned(90, 0, .63))
print("all of them seen, and quiet on the good clips")
