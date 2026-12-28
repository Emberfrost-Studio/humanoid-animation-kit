"""Two heavy cuts with a long sword in both hands: from the right shoulder with a full step, round and over the head, down with a second step; held; then he rises and stands tall.

    python sword_combo.py rig.json out/combo.npz

What it shows: power from the ground up. The foot lands, the hips open, the chest follows, then the arms, the blade last; the run-out of the first cut is the wind-up of the second."""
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
A, B = 1.10, 2.44                                              # the two hits
RISE, TALL, END = B + .80, B + 1.85, B + 3.4
HOME = RISE + .04                                             # when both arms start for home
t = clock(-.6, END + .6)
feet = Stand(rig, [Plant("l", -9, 11, 6, 14, off=B - .60, leave=50, peel=.35, heel=((A - .28, 0), (A + .08, 34), (A + .5, 30), (B - .6, 36))), Plant("l", B - .16, 17, 128, 16, land=-16, clear=9),
                   Plant("r", -9, -13, -24, -40, off=A - .57, peel=.25), Plant("r", A - .16, -17, 64, -18, land=-16, clear=8, off=RISE + .40, leave=46, swivel=((B - .5, 0), (B - .05, -22)), heel=((B - .35, 0), (B + .02, 36), (RISE, 38), (RISE + .3, 46))),
                   Plant("r", RISE + .84, -30, 90, -44)],
             ((-.6, .5), (.05, .5), (A - .69, .9), (A - .57, 1), (A - .16, 1), (A + .05, .22), (A + .24, .08), (B - .68, .03), (B - .60, 0), (B - .09, 0), (B + .05, .74), (RISE, .72), (RISE + .38, 1), (RISE + .84, 1), (TALL + .25, .5), (END + .6, .5)), t)
breath = np.sin(2 * np.pi * (t - TALL) / 2.3) * ease(t, TALL - .2, TALL + .2) * 2.0 + np.sin(np.pi * np.clip((t - B - .22) / .62, 0, 1)) ** 2 * 2.6      # one heave over the blade, then deep and quick
hips = key(t, .03, (0, -18, 3, 0), (A - .46, -40, 0, 0), (A - .24, -42, 1, 0), (A - .06, 4, 9, 0), (A + .10, 26, 15, 0), (A + .28, 29, 13, 0), (B - .62, 14, 3, 0), (B - .28, -8, -5, 0), (B, 2, 10, 0), (B + .16, 4, 14, 0), (RISE, 2, 13, 0), (TALL, -6, -1, 0), (END, -6, -1, 0))
chest = key(t, .026, (0, -26, 7, 0), (A - .46, -68, 0, -5), (A - .20, -72, -2, -6), (A - .03, -4, 20, 0), (A + .13, 44, 33, 6), (A + .27, 49, 33, 6), (B - .62, 25, 4, 2), (B - .30, -8, -17, -2), (B - .16, -8, -14, -2), (B, 2, 28, 0), (B + .18, 6, 40, 1), (B + .45, 6, 41.5, 1), (RISE - .15, 5, 40, 1), (TALL - .1, -8, -7, 0), (END, -8, -6, 0)) + np.outer(breath, (0, -2.6, 0))
head = key(t, .055, (0, -4, 4, 0), (A - .3, -20, 1, 0), (A + .02, 0, 8, 0), (A + .3, 20, 10, 0), (B - .3, 0, -1, 0), (B + .05, 0, 14, 0), (B + .25, 2, 18, 0), (RISE + .1, 2, 15, 0), (TALL - .05, 14, -4, 0), (END, 16, -4, 0)) + np.outer(breath, (0, -1.4, 0))
height = rig.sole + key(t, .04, (0, 72), (A - .45, 70), (A - .2, 71), (A + .02, 64.5), (A + .16, 60.5), (A + .32, 60.5), (B - .62, 64), (B - .3, 73), (B - .02, 62), (B + .14, 60), (RISE, 59.5), (RISE + .38, 62.5), (RISE + .75, 71.5), (TALL + .15, 75.8), (END, 76)) + .45 * breath
on = 1 - ease(t, HOME + .06, HOME + .38)                       # the left hand lets go as he straightens
p = Performance(rig, t, feet, hips, height, chest, head, ahead=3)

# the right fist (left, up, ahead of the chest) and the way the blade points
HANDS = -18
fist = p.from_chest(key(t, .025, (0, -8, -33, 33), (A - .68, -14, -12, 30), (A - .42, -22, 8, 13), (A - .22, -24, 13, 6), (A - .13, -21, 11, 14), (A - .05, -11, 0, 42), (A, -3, -11, 50), (A + .06, 5, -24, 47), (A + .14, 9, -31, 38), (A + .33, 12, -32, 33), (B - .84, 12, -21, 31), (B - .62, 3, 6, 30), (B - .42, -5, 28, 23), (B - .28, -7, 40, 20), (B - .17, -6, 39, 25), (B - .06, -3, 10, 46), (B, -2, -12, 50), (B + .05, -2, -25, 49), (B + .13, -2, -31.5, 48), (B + .35, -2, -33.2, 48), (HOME, -2, -34.8, 47), (TALL, -41, -48, 10), (END, -41.5, -48.8, 9)))
haft = norm(key(t, .025, (0, -.49, .72, .49), (A - .68, -.35, .93, .05), (A - .42, -.30, .62, -.72), (A - .22, -.16, .22, -.96), (A - .13, -.38, .62, -.68), (A - .06, -.62, .66, .42), (A, -.06, .12, .99), (A + .05, .52, -.38, .77), (A + .13, .80, -.56, .22), (A + .33, .87, -.44, -.18), (B - .84, .84, -.06, -.54), (B - .62, .55, .55, -.63), (B - .42, .16, .50, -.85), (B - .28, -.06, .12, -.99), (B - .17, -.05, .25, -.96), (B - .07, 0, .966, .258), (B, 0, .22, .97), (B + .05, 0, -.30, .954), (B + .13, 0, -.46, .888), (B + .40, 0, -.50, .866), (HOME, 0, -.53, .848), (TALL + .1, -.60, -.67, .44), (END, -.61, -.68, .42)))
EDGE = 72
mark_a, mark_b = np.array([2, 122., 166.]), np.array([1, 119., 236.])
cut_a, cut_b = np.array([1650, -1500, 0.]), np.array([0, -2000., 100.])
struck = lambda at: ease(t, at - .10, at - .03) * (1 - ease(t, at + .06, at + .2))
onward = ease(t, B, B + .06) * (1 - ease(t, RISE, RISE + .4))
edge = np.where((t < (A + B) / 2)[:, None], norm(cut_a), np.array([0, -1., 0]))
settled = ease(t, B - .12, B) * (1 - ease(t, RISE + .3, RISE + .9))
wide = key(t, .06, (0, 60), (A - .25, 70), (A + .1, 62), (B - .6, 70), (B - .25, 95), (B + .05, 60), (END, 60))
off = p.arms({"r": Arm(spots=[Goal(0, fist, .6), Goal(EDGE, mark_a + np.outer(t - A, cut_a), pulse(t, A, 100)), Goal(EDGE, mark_b + np.outer(t - B, cut_b), pulse(t, B, 100))],
                       ways=[Goal("bar", haft, .6 + 1.4 * onward), Goal((1, 0, 0), edge, 1.2 * (struck(A) + struck(B)))], bar=(.42, .91, 0), edge=(1, 0, 0), rod=((-28, 98, 3),), calm=.4, still=2.5, strict=30, elbow=[Goal(None, p.elbow_out("r", fist, wide), .8)]),
              "l": Arm(spots=[Goal(0, p.from_chest(key(t, .05, (0, -4, -30, 25), (RISE, 2, -40, 34), (RISE + .25, 14, -40, 33), (RISE + .5, 23, -46, 26), (TALL + .15, 31, -53, 7), (END, 31, -53.5, 6))), .6 * (1 - on))], ways=[Goal((1, 0, 0), np.tile((0, -1., 0), (len(t), 1)), 3 * settled * on), Goal("bar", norm(np.array([.25, .1, 1.])), .8 * (1 - on))], bar=(.36, .93, 0), edge=(1, 0, 0), calm=.4, still=2.5, strict=30, elbow=[Goal(None, p.elbow_out("l", fist + haft * HANDS, wide), 1.2 * on), Goal(None, p.from_chest(key(t, .05, (0, 42, -23, 8), (RISE + .45, 42, -23, 8), (TALL, 30, -27, -3), (END, 30, -27, -3))), 2.5 * (1 - on))])}, both=("r", "l", HANDS, on))
for s in "rl":
    p.glide(s, B + .34, TALL + .2, leave=HOME)                                  # both arms go home in one move each
print("from the marks: %.1f and %.1f cm" % tuple(off["r"][i][np.argmin(abs(t - at))] for i, at in ((1, A), (2, B))))
hold = lambda s: grip(s, (5.2, 4.0, 4.6, 6.6))
p.fingers("r", (0, hold("r"), 0))
p.fingers("l", (0, hold("l"), 0), (RISE + .10, "relaxed", .3), (TALL - .1, grip("l", (3.2, 2.8, 3.0, 3.6)), .5))
p.held("sword", "r", length=100, back=30, width=5.5, bar=(.42, .91, 0))
c = p.clip(fps=120, start=0, end=END, name="sword_combo", events={"hit 1": A, "hit 2": B, "window 1 opens": A - .05, "window 1 closes": A + .06, "window 2 opens": B - .05, "window 2 closes": B + .06, "may chain from": A + .30, "may chain until": B - .62, "rises": RISE, "stands": TALL})
c = c.timed(*((h - .16, h + .02, 1.8, .1) for h in (A, B)), fps=60)     # only the cuts: the wind-ups keep their pace
c.save(sys.argv[2])
