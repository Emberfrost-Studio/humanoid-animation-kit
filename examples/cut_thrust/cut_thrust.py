"""Heavy one-handed sword, 90 cm over all: a steep cut down from the right shoulder, a lunging thrust at chest height, on through into guard.

    python cut_thrust.py rig.json out/cut_thrust.npz [body]        body: arms hanging, to look at feet, weight and trunk first

A thrust is one pose slid along the blade's own line: creep back 3 cm, then 70 cm in .15 s. Written by an AI agent that had nothing but this kit, in its first hour with it."""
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
body = len(sys.argv) > 3
A, B, END = 1.00, 2.22, 3.60                                   # the cut lands, the point lands, in guard again
t = clock(-.6, END + .6)
cm = rig.scale / 100                                           # kit cm in a real one
TIP, POMMEL, EDGE = 77 * cm, 13 * cm, 50 * cm                  # 90 cm over all, measured from the middle of the fist

# feet: right steps through under the cut, left gathers behind it, right lunges on, left walks through into the guard
plants = [Plant("l", -9, 10, 10, 8, off=A + .34, peel=.25, leave=34, swivel=((A - .3, 0), (A + .15, -14)), heel=((A - .15, 0), (A + .05, 36), (A + .2, 34))),
          Plant("l", B - .54, 11, 25, 34, land=12, clear=3, off=B + .38, leave=50, peel=.26, swivel=((B - .2, 0), (B + .12, -30)), heel=((B - .20, 0), (B, 46), (B + .3, 50))),
          Plant("r", -9, -13, -26, -38, off=A - .42, peel=.22),
          Plant("r", A - .10, -11, 60, -10, land=-13, off=B - .36, leave=5, peel=.12),
          Plant("r", B - .08, -17.2, 101.8, -18, land=-13, clear=4, swivel=((B + .5, 0), (B + 1.1, -20))),
          Plant("l", B + .86, 10, 140, 8, land=-10)]
share = ((-.6, .5), (0, .5), (A - .60, .35), (A - .44, 1), (A - .10, 1), (A + .05, .15), (A + .20, .10), (A + .30, 0), (B - .54, 0), (B - .38, 1), (B - .08, 1), (B + .02, .16), (B + .16, .10), (B + .34, 0), (B + .86, 0), (B + 1.15, .63))
feet = Stand(rig, plants, share, t)

# (yaw, pitch, roll): coil to the right, crunch down over the front foot, gather and coil again, drive the right shoulder forward
hips = key(t, .025, (0, -14, 3, 0), (A - .32, -34, 0, 0), (A - .19, -35, 0, 0), (A - .04, 4, 7, 0), (A + .10, 20, 10, 0), (A + .32, 21, 8, 0), (B - .52, -8, 4, 0), (B - .30, -30, 2, 0), (B - .19, -30, 2, 0), (B - .04, 6, 5, 0), (B + .10, 20, 6, 0), (B + .40, 17, 5, 0), (END, -14, 3, 0))
chest = key(t, .02, (0, -24, 6, 0), (A - .29, -56, -6, -5), (A - .13, -55, -7, -5), (A - .005, 0, 14, 3), (A + .12, 34, 27, 7), (A + .34, 36, 24, 6), (B - .48, -14, 11, 1), (B - .28, -52, 4, 2), (B - .12, -52, 4, 2), (B + .015, 12, 10, 0), (B + .13, 40, 15, -2), (B + .42, 30, 12, -2), (END, -24, 6, 0))
head = key(t, .05, (0, -4, 3, 0), (A - .2, -9, 0, 0), (A + .02, -1, 9, 1), (A + .16, 6, 13, 2), (A + .4, 5, 9, 0), (B - .2, -8, 4, 0), (B + .04, 2, 5, 0), (B + .4, 3, 5, 0), (END, -4, 3, 0))
height = rig.sole + key(t, .03, (0, 71), (A - .28, 73.5), (A - .14, 73.5), (A + .03, 68.5), (A + .20, 65.5), (A + .42, 66), (B - .46, 70), (B - .24, 69), (B + .02, 68.5), (B + .20, 64), (B + .38, 58.5), (B + .90, 70), (END, 71))
p = Performance(rig, t, feet, hips, height, chest, head, ahead=key(t, .05, (0, 4), (B - .24, 4), (B, -4), (B + .16, 0), (B + .5, 4)))
at = lambda s: int(np.argmin(abs(t - s)))
if body:
    q = p.from_chest((0, 0, 0))
    for n, s in (("guard", 0), ("hang", A - .15), ("hit 1", A), ("low", A + .25), ("gather", B - .5), ("coil", B - .2), ("hit 2", B), ("+.12", B + .12)):
        print(n, "shoulders' middle", q[at(s)].round(0), "right shoulder", p.poses[at(s)].at["upperarm_r"].round(0))
    p.save(sys.argv[2], fps=60, start=0, end=END, name="body")
    sys.exit()

# the two contacts. The cut goes through its mark at `cut` cm/s; the thrust slides one pose along the blade's own line D: creep back 3 cm, then 70 in .15 s, on past the mark
MARK1, cut = np.array([-6, 125., 141.]), np.array([800, -1800, 320.])
MARK2, D = np.array([-4, 114., 202.]), norm(np.array([.06, .14, .99]))
line = MARK2 + np.outer(key(t, .012, (B - .40, -73), (B - .14, -73.5), (B - .09, -63), (B - .045, -36), (B, 0), (B + .025, 17), (B + .08, 21), (B + .26, 15), (B + .5, 0)), D)
on_line = ease(t, B - .36, B - .22) * (1 - ease(t, B + .14, B + .34))

# the wrist from the middle between the shoulders, in the chest's axes; the blade in the world. One path: up behind the right shoulder, down past the left hip, round low past the belly to the right ribs, out
wrist = key(t, .02, (0, -19, -27, 29), (A - .44, -35, -2, 20), (A - .28, -33, 22, 9), (A - .115, -31, 25, 5), (A - .04, -23, 17, 33), (A, -10, -1, 49), (A + .05, -4, -18, 44), (A + .14, 6, -34, 30), (A + .36, 6, -36, 26),
                         (B - .52, -8, -35, 25), (B - .34, -20, -28, 15), (B - .17, -21, -26, 11), (B, -24, -15, 46), (B + .12, -38, -10, 39), (B + .28, -36, -13, 37), (B + .60, -26, -24, 31), (END, -19, -27, 29))
GUARD = (.10, .82, .56)
blade = norm(key(t, .02, (0, *GUARD), (A - .44, -.05, .95, .05), (A - .28, -.12, .60, -.78), (A - .115, -.14, .34, -.92), (A - .045, -.10, .88, .20), (A, .08, .30, .95), (A + .05, .46, -.70, .55), (A + .11, .74, -.66, .10), (A + .36, .54, -.36, .76),
                 (B - .52, .18, -.02, .98), (B - .34, *D), (B + .2, *D), (B + .55, .08, .42, .90), (END, *GUARD)))
# from the cut into the thrust's coil: the blade runs out in the cut's own line, low beside his left leg, and sinks there; then one draw back in front of the belly into the hang.
# Not further round than this: there the wrist ends, and the arm would roll over and throw the blade aside. Written in the room, not from the chest: the chest turns on the way and would push the weapon on again
wrist, hung = p.from_chest(wrist), at(B - .17)
low = key(t, .05, (A + .02, *wrist[at(A + .02)], *blade[at(A + .02)]), (A + .07, 12, 90, 80, .32, -.50, .80), (A + .14, 20, 87, 70, .38, -.64, .66), (A + .32, 21, 85, 66, .39, -.68, .62), (A + .44, 20, 85, 66, .37, -.68, .63),
          (A + .72, 2, 87, 82, .24, -.42, .87), (B - .17, *wrist[hung], *blade[hung]), (B, *wrist[hung], *blade[hung]))
over = (ease(t, A + .03, A + .09) * (1 - ease(t, B - .20, B - .12)))[:, None]
wrist, blade = wrist + (low[:, :3] - wrist) * over, norm(blade + (low[:, 3:] - blade) * over)
elbow = p.from_chest((24, -25, 2))                              # guard: the free elbow hangs, or the solver leaves it up in the air
free = p.from_chest(key(t, .05, (0, 15, -27, 27), (A - .18, 18, -12, 37), (A + .04, 27, -30, 6), (A + .30, 27, -31, 9), (A + .52, 26, -26, 22), (B - .22, 17, -14, 35), (B + .05, 34, -22, -4), (B + .32, 32, -25, 0), (END, 15, -27, 27)))
running = ease(t, A, A + .05) * (1 - ease(t, B - .36, B - .18))      # held closer to the asked way while the weapon runs out
strike = ease(t, A - .07, A - .02) * (1 - ease(t, A + .04, A + .12))
GRIP = (.36, .93, 0)
arms = {"r": Arm(spots=[Goal((0, 0, 0), wrist, .5 + running), Goal(EDGE, MARK1 + np.outer(t - A, cut), pulse(t, A, 100)), Goal(TIP, line, 4 * on_line + pulse(t, B, 100))],
                 ways=[Goal("bar", blade, .5 + 1.5 * on_line + 1.5 * running), Goal((1, 0, 0), norm(cut), 2 * strike)], bar=GRIP, rod=((-POMMEL, TIP, 2.5),), calm=.3, strict=20, fastest=30,
                 elbow=[Goal(None, p.elbow_out("r", wrist, 16), .9 * ease(t, A + .10, A + .25) * (1 - ease(t, B - .40, B - .22)))]),
        "l": Arm(spots=[Goal((0, 0, 0), free, .5)], elbow=[Goal(None, elbow, .6 * (1 - ease(t, A - .7, A - .3) + ease(t, B + .5, B + 1.1)))], calm=1.)}
how = dict(stages=((5, 30), (10, 15), (22, 20)))
p.arms(arms, **how)
sword, R = p.held("sword", "r", length=TIP, back=POMMEL, width=5, bar=GRIP)
print(f"balance was off by {p.balance(sword + R[:, :, 1] * 25, .03):.1f} cm")          # he leans away from 2.4 kg held out; then the arms again
off = p.arms(arms, **how)
print(f"cut misses its mark by {off['r'][1][at(A)]:.1f} cm, thrust by {off['r'][2][at(B)]:.1f} cm")
p.fingers("r", (0, grip("r", (5.6, 4.1, 4.7, 6.5)), 0))
p.fingers("l", (0, "relaxed", 0))
p.held("sword", "r", length=TIP, back=POMMEL, width=5, bar=GRIP)
p.save(sys.argv[2], fps=60, start=0, end=END, name="cut_thrust",
       events={"hit 1 cut": A, "hit 2 thrust": B, "window 1 opens": A - .06, "window 1 closes": A + .08, "window 2 opens": B - .08, "window 2 closes": B + .10, "may chain from": A + .10, "may chain until": A + .40})
