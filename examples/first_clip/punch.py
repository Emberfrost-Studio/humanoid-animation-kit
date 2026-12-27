"""The smallest whole clip: one straight punch with the rear hand. Copy this file to start your own.

    python punch.py rig.json out/punch.npz"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from hak.body import Rig                                       # noqa: E402
from hak.curves import clock, ease, key, pulse                 # noqa: E402
from hak.flow import Arm, Goal                                 # noqa: E402
from hak.gait import Plant, Stand                              # noqa: E402
from hak.performance import Performance                        # noqa: E402

rig = Rig(sys.argv[1])
HIT, END = .60, 1.6
t = clock(-.6, END + .6)                                       # always some time before and after

# feet: which, down since, x, z, yaw. Then the share of the weight on the LEFT foot
feet = Stand(rig, [Plant("l", -9, 11, 12, 8), Plant("r", -9, -12, -20, -35, heel=((0, 14), (HIT - .2, 10), (HIT, 38), (HIT + .3, 26), (END, 14)), swivel=((HIT - .15, 0), (HIT, 22), (HIT + .3, 16), (END, 0)))],
             ((-.6, .5), (HIT - .2, .25), (HIT, .72), (HIT + .3, .62), (END, .5)), t)
# trunk: second, yaw, pitch, roll
hips = key(t, .025, (0, -22, 3, 0), (HIT - .17, -38, 1, 0), (HIT, 8, 7, 0), (HIT + .10, 17, 8, 0), (END, -22, 3, 0))
chest = key(t, .025, (0, -28, 8, 0), (HIT - .15, -50, 5, -2), (HIT, 14, 13, 1), (HIT + .10, 32, 15, 2), (END, -28, 8, 0))
head = key(t, .05, (0, -3, 6, 0), (HIT, 0, 9, 0), (END, -3, 6, 0))
height = rig.sole + key(t, .03, (0, 72), (HIT - .17, 70), (HIT, 68), (END, 72))
p = Performance(rig, t, feet, hips, height, chest, head, ahead=3.5)

# arms: the wrists' paths, seen from between the shoulders (left, up, ahead); and exactly at HIT the knuckles go through the target
KNUCKLES = (9, 0, 0)                                           # in the hand's own axes: along the fingers, thumb side, palm
right = p.from_chest(key(t, .02, (0, -9, 3, 26), (HIT - .17, -16, -2, 19), (HIT - .10, -16, -2, 20), (HIT - .03, -11, 0, 32), (HIT + .05, -7, 1, 51), (HIT + .16, -9, 1, 38), (HIT + .32, -9, 3, 27), (END, -9, 3, 26)))
left = p.from_chest(key(t, .04, (0, 10, 3, 30), (HIT - .15, 8, 4, 33), (HIT, 11, 4, 20), (HIT + .15, 11, 4, 19), (END, 10, 3, 30)))
# and the elbows: down, in front of the ribs. Without a goal of their own they float up to the side. The striking one is let go while the fist flies
low_r = p.from_chest(key(t, .03, (0, -21, -23, 6), (HIT - .15, -24, -20, -12), (HIT + .30, -21, -23, 6), (END, -21, -23, 6)))
low_l = p.from_chest(key(t, .04, (0, 20, -23, 10), (HIT, 21, -24, 2), (END, 20, -23, 10)))
target = np.array([-1, 136., 74.])
strike = ease(t, HIT - .10, HIT - .03) * (1 - ease(t, HIT + .06, HIT + .20))
ahead, up = (0, 0, 1.), (0, 1., 0)
off = p.arms({"r": Arm(spots=[Goal((0, 0, 0), right, .5), Goal(KNUCKLES, target + np.outer(t - HIT, (0, 0, 500)), pulse(t, HIT, 100))], elbow=[Goal(None, low_r, .5 * (1 - strike))], ways=[Goal((1, 0, 0), ahead, 2 * strike), Goal((0, 1, 0), up, .2 * (1 - strike))], calm=1., strict=10),
              "l": Arm(spots=[Goal((0, 0, 0), left, .5)], elbow=[Goal(None, low_l, .5)], ways=[Goal((0, 1, 0), up, .2)], calm=1.)})
print(f"the fist passes {off['r'][1][np.argmin(abs(t - HIT))]:.1f} cm from the target")
for s in "lr":
    p.fingers(s, (0, "fist", 0))
p.save(sys.argv[2], fps=30, start=0, end=END, name="punch", events={"hit": HIT})
