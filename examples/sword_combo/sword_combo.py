"""Two sword cuts that chain: a forehand from the right shoulder, a backhand from the left, back to guard. One-handed, right hand.

    python sword_combo.py rig.json out/combo.npz

Read it from top to bottom: clock, feet, trunk, sword hand, free hand. That is also the order to write one in."""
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

# 1. The clock. Every other number hangs on these, so a blow can be moved without touching anything else
A, B, END = .72, 1.46, 2.8                                     # first hit, second hit, back in guard
t = clock(-.6, END + .6)                                       # some time before and after: the balance needs it

# 2. Feet. The leading foot lands a tenth of a second before each hit
plants = [Plant("l", -9, 10, 10, 8, off=B + .46, leave=48, peel=.3, swivel=((A - .3, 0), (A + .15, -22), (B - .25, -22), (B + .1, 10)), heel=((A - .15, 0), (A + .05, 38), (B - .34, 30), (B - .14, 30), (B + .06, 50), (B + .5, 58))),
          Plant("r", -9, -13, -26, -38, off=A - .40, peel=.2),
          Plant("r", A - .10, -11, 64, -8, off=B - .42, land=-14),
          Plant("r", B - .10, -12, 84, -12, land=-8, clear=3, swivel=((B + .3, 0), (B + .95, -26))),
          Plant("l", B + .92, 10, 118, 8, land=-12)]                      # and he walks through into the same guard, a step farther on: nobody jumps back from a lunge
share = ((-.6, .5), (0, .5), (A - .56, .35), (A - .42, 1), (A - .10, 1), (A + .05, .12), (A + .2, .22), (B - .60, .38), (B - .44, 1), (B - .10, 1), (B + .05, .12), (B + .28, .10), (B + .44, 0), (B + .92, 0), (B + 1.25, .5))
feet = Stand(rig, plants, share, t)

# 3. Hips, chest, head: (yaw, pitch, roll). The coil slows into a hang, then everything unwinds from the hips up, the chest .025 s behind them, the arm behind that; the head stays on the target
hips = key(t, .025, (0, -14, 3, 0), (A - .26, -34, 0, 0), (A - .17, -34, 1, 0), (A - .04, 8, 6, 0), (A + .1, 26, 8, 0), (B - .3, 32, 5, 0), (B - .2, 31, 5, 0), (B - .04, 0, 7, 0), (B + .1, -20, 6, 0), (B + .36, -22, 5, 0), (END, -14, 3, 0))
chest = key(t, .02, (0, -24, 6, 0), (A - .215, -62, -3, -3), (A - .115, -60, -2, -3), (A - .015, 2, 13, 2), (A + .115, 46, 20, 4), (B - .255, 60, 10, 4), (B - .145, 57, 9, 3), (B - .015, 0, 13, 0), (B + .115, -44, 11, -3), (B + .385, -42, 9, -2), (END, -24, 6, 0))
head = key(t, .05, (0, -4, 3, 0), (A - .18, -10, 1, 0), (A + .02, -2, 7, 0), (A + .16, 8, 9, 0), (B - .18, 10, 6, 0), (B + .02, 0, 7, 0), (B + .16, -9, 6, 0), (END, -4, 3, 0))
height = rig.sole + key(t, .03, (0, 71), (A - .24, 72), (A - .12, 71), (A + .03, 68.5), (A + .16, 68), (B - .22, 69), (B + .03, 66), (B + .20, 63.5), (B + .46, 61.5), (B + .80, 70), (END, 71))
p = Performance(rig, t, feet, hips, height, chest, head, ahead=4)

# 4. The sword hand: where the wrist is, seen from the chest (left, up, ahead of the middle between the shoulders), and where the blade points in the world.
# One round path: the end of the first cut is already the wind-up of the second. Two marks near each other are a hang, never a stop
wrist = p.from_chest(key(t, .02, (0, -19, -27, 29), (A - .22, -36, 6, -2), (A - .11, -38, 9, -3), (A, -7, -8, 47), (A + .13, 8, -25, 30), (B - .26, 19, -10, 27), (B - .13, 17, -2, 25), (B, -14, -8, 48), (B + .13, -43, -20, 24), (B + .40, -40, -32, 18), (END, -19, -27, 29)))
blade = norm(key(t, .02, (0, .10, .82, .56), (A - .24, -.10, .80, -.60), (A - .10, -.45, .45, -.77), (A - .04, -.92, .20, .10), (A, -.30, .10, .95), (A + .05, .85, -.25, .45), (A + .14, .78, -.45, -.30), (B - .28, .60, .40, -.65), (B - .11, .55, .50, -.70), (B - .04, .92, .22, .20), (B, .26, .12, .95), (B + .05, -.88, -.08, .42), (B + .15, -.85, -.15, -.45), (B + .42, -.55, .30, -.20), (END, .10, .82, .56)))

# the two contacts: this point of the blade is exactly here at that moment, AND STILL MOVING: a goal that stands still would stop the blade dead
EDGE = 62                                                      # cm up the blade from the fist
target = np.array([-4, 120., 152.])
through = lambda at, speed: target + np.outer(t - at, speed)
cut_a, cut_b = (1700, -650, 0), (-1750, -150, 0)               # cm/s
strike = lambda at: ease(t, at - .07, at - .02) * (1 - ease(t, at + .04, at + .12))
edge = np.where((t < (A + B) / 2)[:, None], norm(np.array(cut_a, float)), norm(np.array(cut_b, float)))      # the cutting edge leads
GRIP = (.36, .93, 0)                                           # the handle lies a little aslant in the palm (toward the fingers), as people hold a sword: saves the wrist 20 degrees

# 5. The free hand: up in guard, pulled back as the sword goes out, never forgotten
free = p.from_chest(key(t, .05, (0, 15, -27, 27), (A - .16, 17, -16, 33), (A + .04, 27, -30, 6), (A + .18, 27, -32, 2), (B - .15, 25, -30, 10), (B + .06, 33, -24, 2), (B + .40, 28, -28, 12), (END, 15, -27, 27)))
off = p.arms({"r": Arm(spots=[Goal((0, 0, 0), wrist, .5), Goal(EDGE, through(A, cut_a), pulse(t, A, 100)), Goal(EDGE, through(B, cut_b), pulse(t, B, 100))],
                       ways=[Goal("bar", blade, .5), Goal((1, 0, 0), edge, 2 * (strike(A) + strike(B)))], bar=GRIP, rod=((-15, 92, 2),), calm=.3, strict=10),
              "l": Arm(spots=[Goal((0, 0, 0), free, .5)], elbow=[Goal(None, p.from_chest((28, -24, -4)), .6)], calm=1.)})     # a free arm has too little to do: say where its elbow hangs
for s, i in (("first", 1), ("second", 2)):
    print(f"{s} hit: {off['r'][i][np.argmin(abs(t - (A if i == 1 else B)))]:.1f} cm from the mark")
p.fingers("r", (0, grip("r", (5.0, 4.0, 4.6, 6.2)), 0))                # a width a finger, from grip_check.py: the handle lies aslant
p.fingers("l", (0, "relaxed", 0))
p.held("sword", "r", length=92, bar=GRIP)
p.save(sys.argv[2], fps=60, start=0, end=END, name="sword_combo",
       events={"hit 1": A, "hit 2": B, "window 1 opens": A - .05, "window 1 closes": A + .06, "window 2 opens": B - .05, "window 2 closes": B + .06, "may chain from": A + .02, "may chain until": B - .30})
