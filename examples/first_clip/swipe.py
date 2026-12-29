"""A rake with an empty hand: a claw, a slap, a creature's paw. The blow a first try turns into a jab.

    python swipe.py rig.json out/swipe.npz

The arm opens in the wind-up and stays open; hips, chest and shoulder carry it round. Its way is one arc about the shoulder on ONE clock, wind-up, strike and run-out: no key at the target, or the hand shoots at it first."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from hak.body import Rig                                       # noqa: E402
from hak.curves import clock, key                              # noqa: E402
from hak.flow import Arm, Goal                                 # noqa: E402
from hak.gait import Plant, Stand                              # noqa: E402
from hak.performance import Performance                        # noqa: E402

rig = Rig(sys.argv[1])
SET, HIT, BACK, END = .55, .92, 2.4, 2.8                      # the hand is up and hangs from SET on, creeping; then it goes; back in his guard; end
t = clock(-.6, END + .6)
feet = Stand(rig, [Plant("r", -9, -12, -18, -32, heel=((0, 8), (HIT - .25, 6), (HIT + .05, 34), (HIT + .5, 26), (END, 8))), Plant("l", -9, 11, 8, 10, off=HIT - .32), Plant("l", HIT - .06, 13, 30, 12, off=1.68), Plant("l", 1.98, 11, 8, 10)],
             ((-.6, .5), (.12, .5), (HIT - .34, 0), (HIT - .06, 0), (HIT + .14, .85), (HIT + .45, .85), (1.66, 0), (1.98, 0), (END, .5)), t)
hips = key(t, .03, (0, -14, 5, 0), (SET, -36, 2, 0), (HIT - .20, -40, 2, 0), (HIT + .02, 14, 9, 0), (HIT + .20, 30, 12, 0), (HIT + .5, 32, 13, 0), (BACK, -14, 5, 0))
chest = key(t, .03, (0, -16, 12, 0), (SET + .02, -56, 6, -5), (HIT - .17, -62, 6, -6), (HIT + .05, 24, 17, 3), (HIT + .24, 48, 24, 5), (HIT + .55, 54, 26, 5), (BACK, -16, 12, 0))
head = key(t, .05, (0, 0, 8, 0), (SET, 0, 4, -3), (HIT, 0, 8, 2), (HIT + .4, 12, 14, 3), (BACK, 0, 8, 0))
height = rig.sole + key(t, .04, (0, 73), (SET, 72), (HIT, 69), (HIT + .4, 66), (BACK, 73))
p = Performance(rig, t, feet, hips, height, chest, head, ahead=3.5)

# the arm's line seen from the chest: degrees to his right, degrees up, and shoulder to wrist in cm
way = key(t, .025, (0, 8, -62, 41), (SET, 74, 16, 47), (HIT - .145, 82, 19, 48), (HIT + .075, -24, -19, 49), (HIT + .32, -42, -40, 48), (HIT + .7, -46, -46, 46), (BACK, 8, -62, 41))
yaw, up = np.radians(way[:, 0]), np.radians(way[:, 1])
line = np.column_stack([-np.sin(yaw) * np.cos(up), np.sin(up), np.cos(yaw) * np.cos(up)])
right = p.from_chest([-17, 0, 0] + line * way[:, 2:])
left = key(t, .05, (0, 4, 44), (SET, 30, 62), (HIT, -14, 50), (HIT + .3, -24, 42), (BACK, 4, 44))      # the other arm swings against it: degrees ahead, bend of the elbow
palm = p.turned("chest", key(t, .04, (0, .5, -.5, -.5), (SET, .55, -.45, .7), (HIT, .8, -.5, -.1), (HIT + .4, .5, -.5, -.6), (BACK, .5, -.5, -.5)))
p.arms({"r": Arm(spots=[Goal((0, 0, 0), right, 1.5)], ways=[Goal((0, 0, 1), palm, .5)], calm=1.), "l": p.hanging("l", left[:, 0], left[:, 1], out=16)})
p.fingers("r", (0, "relaxed", 0), (.10, "claw", .25), (HIT + .5, "relaxed", .6)), p.fingers("l", (0, "relaxed", 0))
p.save(sys.argv[2], fps=30, start=0, end=END, name="swipe", events={"hit": HIT})
