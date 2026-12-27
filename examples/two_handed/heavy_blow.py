"""One heavy blow with a long weapon in both hands, and the pose he ends in: overhead, down, held, then he rises and stands tall.

    python heavy_blow.py rig.json out/heavy_blow.npz

What it shows: two hands on one haft (both=), a slow wind-up against a short burst, one long rest, a last pose that stands high and wide and still breathes."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from hak.arms import norm                                      # noqa: E402
from hak.body import Rig                                       # noqa: E402
from hak.curves import clock, ease, key, pulse                 # noqa: E402
from hak.flow import Arm, Goal                                 # noqa: E402
from hak.gait import Plant, Stand                              # noqa: E402
from hak.hands import grip                                     # noqa: E402
from hak.performance import Performance                        # noqa: E402

rig = Rig(sys.argv[1])
HIT, RISE, TALL, END = 1.30, 2.05, 2.95, 4.6                   # 1.3 s up to the blow, .75 s in which nothing new happens, .9 s to stand up, 1.6 s of stillness
t = clock(-.6, END + .6)

feet = Stand(rig, [Plant("l", -9, 12, 10, 12, off=.62), Plant("l", HIT - .09, 13, 46, 10, land=-16, clear=9),
                   Plant("r", -9, -13, -22, -38, off=RISE + .40, leave=46, peel=.3, heel=((HIT - .35, 0), (HIT + .02, 34), (RISE, 36), (RISE + .3, 46))), Plant("r", RISE + .82, -17, 16, -34)],
             ((-.6, .5), (.10, .5), (.50, .06), (.62, 0), (HIT - .09, 0), (HIT + .05, .74), (RISE, .72), (RISE + .38, 1), (RISE + .82, 1), (TALL + .25, .5), (END + .6, .5)), t)      # he rises forward, over the foot he stepped on: from a long stance nobody gets up backward, the legs are too short for it
breath = np.sin(2 * np.pi * (t - TALL) / 3.4) * ease(t, TALL - .3, TALL + .3)       # 3.4 s a breath; he is out of breath
hips = key(t, .035, (0, -18, 3, 0), (.55, -26, 0, 0), (HIT - .28, -28, -4, 0), (HIT, -4, 10, 0), (HIT + .16, 2, 14, 0), (RISE, 0, 13, 0), (TALL, -12, 1, 0), (END, -12, 1, 0))
chest = key(t, .03, (0, -26, 7, 0), (.55, -36, 0, -3), (HIT - .30, -34, -13, -4), (HIT - .16, -26, -10, -3), (HIT, -2, 26, 0), (HIT + .15, 6, 35, 2), (RISE, 5, 33, 2), (TALL - .1, -16, -4, 0), (END, -16, -3, 0)) + np.outer(breath, (0, -2.6, 0))
head = key(t, .06, (0, -4, 4, 0), (.6, -4, 0, 0), (HIT - .2, -2, 0, 0), (HIT + .05, 0, 14, 0), (HIT + .25, 2, 18, 0), (RISE + .1, 2, 15, 0), (TALL - .05, 14, -4, 0), (END, 16, -4, 0)) + np.outer(breath, (0, -1.4, 0))
height = rig.sole + key(t, .04, (0, 72), (.5, 71), (HIT - .3, 74), (HIT - .02, 62), (HIT + .14, 60), (RISE, 59.5), (RISE + .38, 62.5), (RISE + .75, 74), (TALL + .15, 77.2), (END, 77.4)) + .45 * breath
p = Performance(rig, t, feet, hips, height, chest, head, ahead=3)

# the right hand leads near the head of the haft; the left holds its lower end, HANDS cm further back. Written as: where the right fist is (from the chest), and the way the haft points
HANDS = -24
fist = p.from_chest(key(t, .025, (0, -8, -36, 30), (.55, -20, -14, 22), (HIT - .30, -13, 24, 7), (HIT - .17, -11, 26, 14), (HIT - .06, -3, 6, 46), (HIT, -2, -20, 47), (HIT + .12, -7, -28, 48), (HIT + .3, -7, -29, 48), (RISE, -7, -28.5, 48), (RISE + .45, -16, -32, 38), (TALL, -20, -27, 27), (END, -20, -27.5, 27)))
haft = norm(key(t, .025, (0, .30, .74, .60), (.55, -.20, .94, -.10), (HIT - .30, -.10, .20, -.97), (HIT - .17, -.08, .35, -.93), (HIT - .07, 0, .92, .38), (HIT, 0, .16, .98), (HIT + .12, .04, -.42, .90), (HIT + .3, .04, -.46, .89), (RISE, .04, -.46, .89), (RISE + .45, .10, .20, .97), (TALL + .05, .40, .88, .25), (END, .42, .88, .22)))
mark, down = np.array([1, 104., 156.]), np.array([0, -1900., 150.])      # where the head of the weapon lands, and how fast it goes through it
struck = ease(t, HIT - .10, HIT - .03) * (1 - ease(t, HIT + .06, HIT + .2))
open_ = 2 * ease(t, HIT - .15, HIT + .05) * (1 - ease(t, RISE + .1, RISE + .5))      # bent over the haft the left elbow folds in before the belly unless it is told where to be
off = p.arms({"r": Arm(spots=[Goal(0, fist, .6), Goal(78, mark + np.outer(t - HIT, down), pulse(t, HIT, 100))], ways=[Goal("bar", haft, .6), Goal((1, 0, 0), np.tile((0, -1., 0), (len(t), 1)), 1.2 * struck)], bar=(.42, .91, 0), rod=((-34, 96, 3),), calm=.4, strict=30),
              "l": Arm(bar=(.36, .93, 0), calm=.4, strict=30, elbow=[Goal(None, p.elbow_out("l", fist + haft * HANDS, 60), open_)])}, both=("r", "l", HANDS, 1.))
print("the blow lands", f"{off['r'][1][np.argmin(abs(t - HIT))]:.1f} cm from its mark; the hands leave the haft by at most {max(np.max(x) for x in off['l']) if len(off['l']) else 0:.1f} cm")
for s in "lr":
    p.fingers(s, (0, grip(s, (5.2, 4.0, 4.6, 6.6)), 0))
p.held("sword", "r", length=98, back=38, width=5.5, bar=(.42, .91, 0))
p.save(sys.argv[2], fps=30, start=0, end=END, name="heavy_blow", events={"hit 1": HIT, "rises": RISE, "stands": TALL})
