"""A sword drawn from the back, over the shoulder, into a one-handed guard. Nobody wrote the hand's way: it is searched.

    python draw.py rig.json out/draw.npz

What it shows: hak.search.hand_way finds how a hand gets from one place to another with a long thing in it; you give the two ends and the timing. And a thing that hangs on the body until a hand takes it."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from hak.arms import norm                                      # noqa: E402
from hak.body import Rig                                       # noqa: E402
from hak.curves import clock, ease, key                        # noqa: E402
from hak.flow import Arm, Goal                                 # noqa: E402
from hak.gait import Plant, Stand                              # noqa: E402
from hak.hands import HOLD, grip                               # noqa: E402
from hak.performance import Performance                        # noqa: E402
from hak.search import follow, hand_way                                # noqa: E402

rig = Rig(sys.argv[1])
GRAB, PULL, GUARD, END = .56, .66, 1.50, 2.30                  # the hand closes, the sword starts to move, it is in guard, the end
t = clock(-.6, END + .6)
BAR, LENGTH, BACK, SIDES = (.36, .93, 0), 78, 14, ((9, 5, 1.5), (-9, 5, 1.5))      # how it lies in the hand; cm before and behind the fist; the guard's two ends

# ---- the two ends, from the chest: (fist, where the blade points, how the hand sits round the grip: None, the arm knows best)
HILT, SLUNG = (-22, 24, -13), (.45, -.88, -.08)                # hilt behind the right shoulder, point at the left hip
empty, ready = ((-17, -24, 30), (.15, .85, .50), None), ((-15, -27, 34), (.10, .80, .58), None)      # both hands are up before him; and the guard he ends in
out = hand_way(rig, "r", (HILT, SLUNG, None), ready, bar=BAR, rod=(-BACK, LENGTH, 2.5), sides=SIDES, straight=14)
hilt = (out.fist[0], out.bar[0], out.edge[0])
reach = hand_way(rig, "r", empty, hilt, bar=BAR, rod=(-3, 3, 2))      # the empty hand: a short rod
print("joints over their limits on the way:", reach.over | out.over or "none")

# ---- the body goes with the arm: it turns away to let the hand get behind the shoulder, and comes back with the blade
feet = Stand(rig, [Plant("l", -9, 11, 12, 10), Plant("r", -9, -13, -20, -34)], ((-.6, .5), (.1, .5), (GRAB - .1, .38), (PULL + .1, .36), (GUARD - .1, .56), (END, .5)), t)
hips = key(t, .05, (0, -12, 2, 0), (GRAB - .05, -17, 2, 0), (PULL + .10, -18, 2, 0), (GUARD - .20, -9, 3, 0), (END, -12, 3, 0))
chest = key(t, .045, (0, -14, 4, 0), (GRAB - .08, -24, 3, 3), (PULL + .08, -26, 1, 3), (GUARD - .22, -8, 5, -1), (GUARD + .15, -15, 5, 0), (END, -16, 5, 0))
head = key(t, .06, (0, -3, 2, 0), (GRAB, -6, 5, 2), (PULL + .2, -5, 3, 1), (GUARD, -2, 3, 0), (END, -3, 3, 0))
p = Performance(rig, t, feet, hips, rig.sole + key(t, .05, (0, 74), (GRAB, 74.5), (PULL + .15, 75), (GUARD, 72.5), (END, 72)), chest, head, ahead=2)

# ---- the timing is one curve for each way: it leaves slowly, is quick in the middle, arrives slowly
going, coming = key(t, .03, (0, 0), (.10, .03), (GRAB - .16, .90), (GRAB - .03, 1)), key(t, .035, (PULL, 0), (PULL + .14, .10), (GUARD - .42, .62), (GUARD - .14, .95), (GUARD + .10, 1))
firm = 1.5 + 6 * ease(t, GRAB - .12, GRAB - .02) * (1 - ease(t, PULL + .15, PULL + .4))      # exactly at the hilt while it is still in the sheath
off = p.arms({"r": follow(p, "r", [(reach, going, -9), (out, coming, GRAB)], firm, rod=((-BACK, LENGTH, 2.5),), free=ease(t, PULL, PULL + .2), fastest=30),
              "l": Arm(spots=[Goal((0, 0, 0), p.from_chest(key(t, .06, (0, 14, -24, 27), (GRAB, 12, -17, 31), (GUARD - .3, 17, -25, 26), (GUARD, 18, -28, 25), (END, 17, -27, 25))), .6)], elbow=[Goal(None, p.from_chest((25, -25, 3)), .3)], calm=1.)})
p.fingers("r", (0, "relaxed", 0), (GRAB - .20, "open", .16), (GRAB - .02, grip("r", HOLD), .12))
at, R = p.held("sword", "r", length=LENGTH, back=BACK)

# ---- until the hand has it, the sword hangs on the back
i = int(np.argmin(abs(t - PULL)))
side = np.cross(hilt[1], norm(hilt[2] - hilt[1] * np.dot(hilt[1], hilt[2])))
slung = np.stack([p.turned("chest", v) for v in (side, hilt[1], np.cross(side, hilt[1]))], -1)
there = p.from_chest(hilt[0])
print(f"hand and hilt when it pulls: {np.linalg.norm(at[i] - there[i]):.1f} cm, {np.degrees(np.arccos(np.clip((np.trace(slung[i].T @ R[i]) - 1) / 2, -1, 1))):.0f} degrees apart")
held = ease(t, PULL - .06, PULL + .06)                         # it changes over in a tenth of a second, so that not even those millimetres jump
u, _, v = np.linalg.svd(slung * (1 - held)[:, None, None] + R * held[:, None, None])
p.props["sword"]["at"], p.props["sword"]["R"] = there * (1 - held)[:, None] + at * held[:, None], u @ v
p.save(sys.argv[2], fps=60, start=0, end=END, name="draw", events={"takes it": GRAB, "pulls": PULL, "in guard": GUARD})
