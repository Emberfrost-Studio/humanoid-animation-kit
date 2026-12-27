"""An opponent for a finished performance: axe_fighter.npz is given and stays as it is; this writes the man he fights.

    python duel.py rig.json axe_fighter.npz out/swordsman.npz

Blades lock and shove (0 - 1.1 s), the axe heaves the sword away, he comes again and is kicked in the belly (2.0 s), staggers back, raises the sword for the last time and is cut down (3.9 s).
How to answer a performance: 1. print the partner's path and mark the contacts: when, where, how fast. 2. The contacts are goals READ FROM the partner's clip, never typed in, so they still meet when he is changed.
3. Between them he has a life of his own: his weight, his steps, his eyes. 4. From the blow that ends it on he is simulated."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from hak.arms import norm                                      # noqa: E402
from hak.body import Rig, about                                       # noqa: E402
from hak.clip import Clip                                      # noqa: E402
from hak.curves import RATE, clock, ease, key                  # noqa: E402
from hak.flow import Arm, Goal                                 # noqa: E402
from hak.gait import Plant, Stand                              # noqa: E402
from hak.hands import grip                                     # noqa: E402
from hak.performance import Performance                        # noqa: E402
from hak.ragdoll import Ragdoll, shape, shapes                 # noqa: E402

rig, axe = Rig(sys.argv[1]), Clip.load(sys.argv[2])
FREE, KICK, CUT, END = 1.12, 2.00, 3.88, 5.2                   # the lock breaks; the foot lands; the axe lands; end
t = clock(-.5, END + .3)
rows = lambda x: np.column_stack([np.interp(t, axis_t, x[:, i]) for i in range(3)])      # a path of the partner's at our clock
axis_t = axe.t
haft, along = rows(axe.props["axe"]["at"]), norm(rows(axe.props["axe"]["R"][:, :, 1]))
sole = rows(axe.place("foot_l"))
lock = haft + along * 30 + [0, 3.5, 2]                         # where his blade lies on the haft: between the other's hands
press = np.clip(lock[:, 2] - 53, -14, 14) * (1 - ease(t, FREE - .05, FREE + .2))
sway = np.interp(t - .08, axis_t, axe.place("pelvis")[:, 2])   # the shoving: he gives way as the other presses, less than half of it and .08 s later
sway = (sway - sway[(t > 0) & (t < FREE)].mean()) * (1 - ease(t, FREE - .05, FREE + .25)) * ease(t, -.3, 0)

# he faces -Z, so every yaw is 180 and "ahead" is a smaller z
feet = Stand(rig, [Plant("r", -9, 12, 98, 194, off=1.18, leave=-6), Plant("r", 1.40, 14, 128, 200, land=14, off=1.60), Plant("r", 1.84, 11, 86, 186, land=-12, off=2.01, leave=-14, peel=.05), Plant("r", 2.30, 16, 172, 204, land=22, settle=.2, off=2.98), Plant("r", 3.20, 14, 203, 204, land=16, off=3.42), Plant("r", 3.78, 10, 148, 186, land=-14),
                   Plant("l", -9, -12, 134, 150, heel=((0, 22), (.9, 26), (1.1, 8), (1.6, 6), (1.85, 24), (2.0, 10)), off=2.38, leave=-8), Plant("l", 2.62, -13, 214, 152, land=20, settle=.2, heel=((2.62, 10), (2.72, 26), (2.98, 6), (3.4, 6), (3.62, 34), (3.88, 40)))],
             ((-.5, .5), (0, .5), (1.0, .55), (1.16, 1), (1.40, 1), (1.52, .5), (1.60, 1), (1.84, 1), (1.95, .30), (2.01, 1), (2.30, 1), (2.37, 0), (2.62, 0), (2.8, .6), (2.98, 1), (3.20, 1), (3.32, .5), (3.42, 1), (3.78, 1), (3.90, .4), (END + .3, .4)), t)
feet.com[:, 1] += .4 * sway + key(t, .012, (0, 0), (KICK - .02, 0), (KICK + .11, 8), (KICK + .24, 9), (2.45, 4), (2.8, 0))      # and the kick drives the hips back at once: without it he folds and then walks
kicked = key(t, .025, (0, 0), (KICK - .03, 0), (KICK + .09, 1), (KICK + .30, .8), (2.75, .25), (3.1, 0))
hips = key(t, .035, (0, 176, 9, 0), (1.05, 178, 10, 0), (1.25, 170, -2, 0), (1.55, 160, 0, 0), (1.72, 164, 3, 0), (1.95, 190, 9, 0), (2.10, 186, -6, 0), (2.5, 176, 6, 0), (3.05, 172, 6, 0), (3.45, 152, 0, 0), (3.68, 154, 2, 0), (3.9, 190, 8, 0), (END, 190, 8, 0)) + np.outer(kicked, (0, 6, 0))
chest = key(t, .03, (0, 186, 17, 0), (1.05, 190, 19, 0), (1.22, 156, -12, -5), (1.40, 146, -10, -5), (1.62, 132, -12, -4), (1.74, 138, -8, -3), (1.93, 194, 14, 0), (2.02, 206, 16, 0), (2.5, 190, 14, 0), (3.05, 172, 12, 0), (3.48, 132, -10, -4), (3.68, 130, -13, -4), (3.88, 196, 8, 0), (END, 200, 10, 0)) + np.outer(kicked, (0, 34, 0)) - np.outer(sway, (0, .6, 0))
head = key(t, .05, (0, 180, 2, 0), (1.05, 180, 2, 0), (1.25, 176, -8, 0), (1.6, 178, -2, 0), (1.95, 182, 6, 0), (2.12, 182, 22, 0), (2.35, 180, 14, 0), (2.7, 180, -4, 0), (3.6, 178, -2, 0), (3.88, 184, 6, 0), (END, 184, 6, 0))
height = rig.sole + key(t, .035, (0, 68), (1.05, 67), (1.25, 74), (1.55, 73), (1.74, 70.5), (1.95, 66.5), (2.06, 64.5), (2.38, 66), (2.62, 67), (2.95, 70), (3.45, 73), (3.70, 69.5), (3.88, 68), (END, 68)) + .12 * press
foe = Performance(rig, t, feet, hips, height, chest, head, ahead=4)

# the sword hand: seen from the chest (left, up, ahead). Locked, the blade's crossing point is the goal and the hand follows it
wrist = foe.from_chest(key(t, .025, (0, -9, -14, 38), (1.05, -8, -12, 42), (1.20, -24, 16, 12), (1.36, -33, 18, -2), (1.62, -33, 22, -8), (1.74, -30, 20, 0), (1.93, -8, -8, 46), (2.04, 2, -24, 42), (2.3, -14, -34, 28), (2.9, -22, -36, 20), (3.2, -24, -22, 18), (3.50, -30, 18, -2), (3.70, -30, 22, -6), (3.88, -14, 4, 42), (END, -10, 0, 44)))
point = norm(key(t, .022, (0, -.60, .28, -.75), (1.05, -.60, .30, -.74), (1.17, -.35, .92, .10), (1.36, .30, .85, .45), (1.62, .40, .50, .78), (1.74, .35, .72, .60), (1.88, -.05, .90, -.42), (1.96, -.20, .10, -.97), (2.08, -.45, -.45, -.77), (2.4, -.55, -.62, -.56), (2.9, -.35, -.66, -.66), (3.2, -.2, .3, -.93), (3.50, .30, .75, .58), (3.70, .30, .45, .84), (3.84, 0, .95, .1), (3.90, -.1, .5, -.86), (END, -.1, .4, -.9)))
locked = 1 - ease(t, FREE - .06, FREE + .02)
free = foe.from_chest(key(t, .045, (0, 22, -22, 24), (1.05, 24, -20, 22), (1.25, 34, -18, 8), (1.7, 24, -14, 30), (1.95, 30, -28, 4), (2.10, 9, -26, 42), (2.4, 5, -31, 27), (2.8, 9, -36, 26), (3.2, 20, -30, 26), (3.6, 20, -10, 34), (3.88, 30, -30, 4), (END, 30, -34, 4)))      # after the kick it holds the belly
GRIP = (.36, .93, 0)
off = foe.arms({"r": Arm(spots=[Goal((0, 0, 0), wrist, .5), Goal(52, lock, 14 * locked)], ways=[Goal("bar", point, .5)], bar=GRIP, rod=((-15, 88, 2),), calm=.4, strict=10), "l": Arm(spots=[Goal((0, 0, 0), free, .5)], calm=1.)}, say=False)
on = (t > 0) & (t < FREE - .08)
print(f"blade on haft: at most {off['r'][1][on].max():.1f} cm off while they are locked")
i = int(np.argmin(abs(t - KICK)))
print(f"the kick: his belly is at z {foe.spot('pelvis', rig.pivot['pelvis'] + [0, 8, 11])[i, 2]:.0f}, the other's sole at {sole[i, 2] + 8:.0f}")

# ---- the end: the axe goes through where his waist is, from his left to his right; from there on he has weight and no will
doll, i0 = Ragdoll(rig, mass=80), int(np.argmin(abs(t - CUT)))
limb = lambda s, ahead, bend: ((.2 if s == "l" else -.2, -np.cos(np.radians(ahead)), np.sin(np.radians(ahead))), (0, -np.cos(np.radians(ahead - bend)), np.sin(np.radians(ahead - bend))))
fallen = {"l": ((.3, -.85, .4), (-.75, -.35, .5)), "r": ((-.62, -.78, -.05), (-.4, -.9, .1))}      # he lands half on his right side: the left hand falls across the belly. An arm told to lie out sideways would point at the sky
loose = {"l": ((.6, -.7, .4), (.3, -.5, .8)), "r": ((-.7, -.6, .3), (-.4, -.6, .7))}
body = shapes(doll, (CUT, foe.poses[i0]), (CUT + .22, shape(rig, (14, 30, 4), (10, 14, 2), loose, {"l": limb("l", 26, 58), "r": limb("r", 40, 72)})), (CUT + .7, shape(rig, (10, 26, 16), (12, 12, 14), fallen, {"l": limb("l", 22, 50), "r": limb("r", 30, 58)})), (END + .3, shape(rig, (8, 30, -22), (14, 18, -4), fallen, {"l": limb("l", 12, 26), "r": limb("r", 18, 38)})))
tone = {k: key(t, .02, *m) for k, m in dict(legs=((CUT, 1.), (CUT + .15, .35), (CUT + .7, .12), (END, .08)), arms=((CUT, .7), (CUT + .3, .5), (CUT + .9, .5), (END, .1)), trunk=((CUT, 1.4), (CUT + .3, .28), (CUT + .55, .2), (END, .14)), neck=((CUT, 1.), (CUT + .5, .7), (END, .3))).items()}
legs_of_the_other = [(rows(axe.place(f"{a}_{s}")), rows(axe.place(f"{b}_{s}")), w) for s in "lr" for a, b, w in (("thigh", "calf", 7), ("calf", "foot", 5))]
doll.start(foe.poses[i0], foe.poses[i0 - 1], 1 / RATE)
ribs = foe.poses[i0].at["pelvis"] + [0, 40, 0]
for i in range(i0 + 1, len(t)):
    doll.let_go()
    if t[i] < CUT + .11:                                       # the blow: a tenth of a second of 900 N, down and to his right. It takes him at the lower ribs: lower, the hips fly out from under him and the dead man sits up
        doll.hold(rig.spine[1], rig.pivot[rig.spine[0]] + [0, 26, 0], ribs + [160, -60, 60], 9e4, 900, name="blow")
    doll.beside([(a[i], b[i], w) for a, b, w in legs_of_the_other])
    foe.poses[i] = doll.run(1 / RATE, body(t[i]), {k: v[i] for k, v in tone.items()})
for s, how in (("r", grip("r", (5.0, 4.0, 4.6, 6.2))), ("l", "relaxed")):
    foe.fingers(s, (0, how, 0))
for s in "lr":
    feet.foot[s]["down"][i0:] = False                          # he stands no more
foe.held("sword", "r", length=88, bar=GRIP)
# the sword leaves his hand just after the blow and falls as things fall: thrown on as it was going, turning evenly about its own middle, a small bounce, flat. A weapon stuck to a dead hand stands in the air like a flagpole
sword, j, MID = foe.props["sword"], i0 + int(.12 * RATE), 12     # MID: its balance point, cm in front of the hand
R0, late = sword["R"][j].copy(), np.arange(len(t) - j) / RATE
middle = sword["at"][:, :] + sword["R"][:, :, 1] * MID
p0, v0 = middle[j].copy(), np.clip((middle[j] - middle[j - 6]) / 6 * RATE, -160, 160)
u = norm(np.array([1., 0, .45]))
flat = np.column_stack([[0, 1., 0], u, np.cross([0, 1., 0], u)])
over = flat @ R0.T
angle = np.degrees(np.arccos((np.trace(over) - 1) / 2))
axis_ = norm(np.array([over[2, 1] - over[1, 2], over[0, 2] - over[2, 0], over[1, 0] - over[0, 1]]))
lands = (v0[1] + np.sqrt(v0[1] ** 2 + 2 * 981 * (p0[1] - 2))) / 981
sword["R"][j:] = [about(axis_, angle * min(s / lands, 1)) @ R0 for s in late]
u, hop = sword["R"][j:, :, 1], np.clip(late - lands, 0, .19)
middle = p0 + v0 * (np.minimum(late, lands) + .08 * (1 - np.exp(-np.maximum(late - lands, 0) / .10)))[:, None]
low = np.maximum(-u[:, 1] * (88 - MID), u[:, 1] * (MID + 14)) + 1.5      # neither point nor pommel under the floor
middle[:, 1] = np.maximum(np.where(late < lands, p0[1] + v0[1] * late - 490.5 * late ** 2, 1.5 + 490.5 * hop * (.19 - hop)), low)
sword["at"][j:] = middle - u * MID
print(f"the sword is down {lands:.2f} s after he lets go, turning {angle / lands:.0f} deg/s")
foe.save(sys.argv[3], fps=30, start=0, end=END, name="swordsman", events={"locked": 0., "breaks free": FREE, "kicked": KICK, "cut down": CUT})
