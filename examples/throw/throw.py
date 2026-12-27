"""Two people: one takes the other by the chest, lifts him off his feet and throws him down. Two clips on one clock, in one space.

    python throw.py attacker_rig.json victim_rig.json out/throw_attacker.npz out/throw_victim.npz

The order that works: 1. the attacker's whole performance, against the place where the victim stands. 2. The victim: played until the grip, simulated from then on, pulled along by the
attacker's fists. So hand and chest cannot come apart, and the fall has real weight. Never animate the two bodies separately and hope that they meet."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from hak.body import Rig, ry                                   # noqa: E402
from hak.curves import RATE, clock, ease, key                  # noqa: E402
from hak.flow import Arm, Goal                                 # noqa: E402
from hak.gait import Plant, Stand                              # noqa: E402
from hak.performance import Performance                        # noqa: E402
from hak.ragdoll import Played, Ragdoll, shape, shapes         # noqa: E402

A, V = Rig(sys.argv[1]), Rig(sys.argv[2])
to_v = V.scale / A.scale                                       # both write in their own kit centimetres; this carries places from one to the other
GRIP, UP, WIND, GO, FREE, END = .62, 1.36, 1.84, 2.18, 2.48, 4.2      # hands close; he hangs; swung back; the throw starts; hands open; end
t = clock(-.5, END + .5)
AWAY = 71                                                      # cm between the two before the grip

# ---- the victim until the grip: he stands facing the attacker, sees it coming, leans back
stands = Stand(V, [Plant("l", -9, -11, AWAY * to_v + 6, 186), Plant("r", -9, 11, AWAY * to_v - 4, 165)], ((-.5, .5), (END + .5, .5)), t)
shy = ease(t, .28, .56)
victim = Performance(V, t, stands, np.column_stack([180 + 0 * t, 2 - 3 * shy, 0 * t]), V.sole + 76 - 3 * shy, np.column_stack([180 + 4 * shy, 3 - 11 * shy, 0 * t]), np.column_stack([180 - 6 * shy, 1 + 6 * shy, 4 * shy]), ahead=2)
victim.arms({s: victim.hanging(s, 4 + 22 * shy, 18 + 62 * shy) for s in "lr"}, rate=30, stages=((5, 30), (10, 15)), say=False)
CLOTH = {s: V.shoulders + [g * 9, -13, 13] for s, g in (("l", -1), ("r", 1))}      # what each of the attacker's hands takes hold of, on the victim's chest (his left hand takes the victim's right side)
cloth = {s: victim.spot("chest", p) / to_v for s, p in CLOTH.items()}

# ---- the attacker
feet = Stand(A, [Plant("l", -9, 12, 14, 12, swivel=((GO, 0), (FREE + .2, 14))), Plant("r", -9, -15, -18, -34, off=GO - .08, leave=30), Plant("r", GO + .26, -12, 40, 14, land=-10)],
             ((-.5, .5), (.2, .42), (GRIP, .62), (UP, .45), (WIND - .1, .30), (GO - .24, .72), (GO - .10, 1), (GO + .26, 1), (FREE + .10, .38), (END, .42)), t)
hips = key(t, .04, (0, -10, 4, 0), (.30, -14, 3, 0), (GRIP, -4, 9, 0), (UP, -8, -3, 0), (WIND, -30, 0, 0), (GO - .06, -34, 1, 0), (FREE - .02, 24, 9, 0), (FREE + .22, 38, 13, 0), (FREE + .8, 24, 5, 0), (END, 18, 3, 0))
chest = key(t, .035, (0, -14, 7, 0), (.30, -20, 4, 0), (GRIP - .04, -2, 19, 0), (GRIP + .18, -2, 19, 0), (UP, -8, -8, 0), (WIND - .05, -44, -7, -4), (GO, -52, -4, -5), (FREE - .02, 34, 15, 3), (FREE + .18, 62, 25, 5), (FREE + .85, 32, 9, 0), (END, 22, 6, 0))
head = key(t, .06, (0, 0, 4, 0), (GRIP, 0, 6, 0), (UP, 0, -5, 0), (WIND, -14, 0, 0), (GO, -10, 2, 0), (FREE, 30, 10, 0), (FREE + .4, 46, 20, 0), (END, 42, 22, 0))
height = A.sole + key(t, .04, (0, 73), (.32, 73), (GRIP, 69), (GRIP + .16, 69), (UP, 77), (WIND, 75.5), (GO, 74), (FREE, 68), (FREE + .25, 63), (FREE + .9, 73), (END, 75))
attacker = Performance(A, t, feet, hips, height, chest, head, ahead=4)

# where the hands go, from between his shoulders. Lifted men are held close: a stretched arm carries nothing
carry = {s: key(t, .03, (0, g * 17, -30, 24), (.30, g * 18, -26, 18), (GRIP, g * 9, -12, 54), (GRIP + .16, g * 9, -9, 55), (GRIP + .46, g * 9, 0, 51), (UP, g * 9, 7, 44), (WIND, g * 9, 7, 40), (GO, g * 9, 8, 40), (FREE - .14, g * 9, 6, 45), (FREE - .04, g * 9, 0, 51), (FREE + .06, g * 12, -8, 52), (FREE + .24, g * 20, -20, 44), (FREE + .9, g * 20, -38, 22), (END, g * 19, -42, 16)) for s, g in (("l", 1), ("r", -1))}
at_cloth = ease(t, .36, GRIP - .02) * (1 - ease(t, GRIP + .04, GRIP + .60))      # he draws him in over half a second: in a tenth the chest comes and the hips stay, and the man folds up like a knife
arm = {}


def reach():
    for s, g in (("l", 1), ("r", -1)):
        path = attacker.from_chest(carry[s])
        fist = path * (1 - at_cloth)[:, None] + cloth[s] * at_cloth[:, None]
        near = key(t, .03, (0, .3), (.36, .4), (GRIP - .03, 30), (GRIP + .1, 8), (FREE - .02, 8), (FREE + .12, .4), (END, .4))
        knuckles = attacker.turned("chest", (-.15 * g, .10, 1.))
        arm[s] = Arm(spots=[Goal(tuple(A.hand[s].fist), fist, near)], ways=[Goal((1, 0, 0), knuckles, .4 * (ease(t, .3, GRIP) - ease(t, FREE, FREE + .2)))], calm=.8, follow=.3)
    return attacker.arms(arm, rate=30, stages=((5, 30), (10, 20)), say=False)


reach()
carried = np.mean([attacker.fist(s)[0] for s in "lr"], axis=0)
attacker.balance(carried + [0, 0, 6], .45 * (ease(t, GRIP, UP) - ease(t, FREE - .15, FREE)))      # he leans away from what he holds up
off = reach()
for s in "lr":
    attacker.fingers(s, (0, "relaxed", 0), (.30, "open", .2), (GRIP - .06, "fist", .12), (FREE - .05, "open", .10), (FREE + .5, "relaxed", .4))
print("hands from the chest at the grip:", ", ".join(f"{s} {off[s][0][np.argmin(abs(t - GRIP))]:.1f} cm" for s in "lr"))

# ---- the victim from the grip on
doll = Ragdoll(V, mass=82)
i0, i1 = (int(np.argmin(abs(t - x))) for x in (GRIP, FREE))
fists = {s: attacker.fist(s)[0] * to_v for s in "lr"}
slack = {s: victim.poses[i0].at_point(V.chest, CLOTH[s]) - fists[s][i0] for s in "lr"}      # what the two were apart at the grip: closed in the first tenth of a second
wrist = {s: np.array([p.at[f"hand_{s}"] - (p.at[f"hand_{s}"] - p.at[f"forearm_{s}"]) * .25 for p in attacker.poses]) * to_v for s in "lr"}
outward = {s: attacker.turned("chest", (g * 6., 2, 0)) * to_v for s, g in (("l", 1), ("r", -1))}      # he takes the arms from outside: held at their middle, the four forearms run through each other
limb = lambda s, ahead, bend: ((.16 if s == "l" else -.16, -np.cos(np.radians(ahead)), np.sin(np.radians(ahead))), (0, -np.cos(np.radians(ahead - bend)), np.sin(np.radians(ahead - bend))))
hold_on = {"l": ((.75, -.55, .5), (-.35, .25, .9)), "r": ((-.75, -.55, .5), (.35, .25, .9))}      # his hands at the fists that hold him
flail = {"l": ((.9, .15, .4), (.5, .5, .6)), "r": ((-.9, .1, .3), (-.4, .4, .7))}
guard = {"l": ((.55, -.6, .45), (.1, .1, 1)), "r": ((-.55, -.6, .45), (-.1, .1, 1))}
wide = {"l": ((.75, -.6, .1), (.6, -.6, .5)), "r": ((-.8, -.55, 0), (-.5, -.8, .3))}
kick = lambda a, b: shape(V, (0, 0, 0), (0, 2, 0), hold_on, {"l": limb("l", *a), "r": limb("r", *b)})
body = shapes(doll, (GRIP, victim.poses[i0]), (GRIP + .25, kick((12, 25), (0, 12))), (UP, kick((38, 78), (4, 40))), (UP + .24, kick((12, 48), (42, 82))), (WIND - .06, kick((38, 80), (12, 50))), (GO, kick((22, 62), (32, 72))),
              (FREE, shape(V, (0, 14, 0), (0, 18, 0), flail, {"l": limb("l", 44, 60), "r": limb("r", 26, 50)})), (FREE + .22, shape(V, (0, 22, 0), (0, 34, 0), guard, {"l": limb("l", 52, 70), "r": limb("r", 34, 54)})),
              (FREE + .75, shape(V, (0, 6, 0), (6, 10, 0), wide, {"l": limb("l", 14, 34), "r": limb("r", 2, 10)})), (END, shape(V, (0, 3, 0), (16, 2, 0), wide, {"l": limb("l", 24, 46), "r": limb("r", 4, 8)})))
awake = {k: key(t, .03, *m) for k, m in dict(legs=((GRIP, 3.), (GRIP + .3, 2.5), (UP, .7), (FREE, .8), (FREE + .3, .8), (FREE + .6, .3), (FREE + .9, .1), (END, .08)), arms=((GRIP, .8), (UP, 1.), (FREE, .9), (FREE + .2, .7), (FREE + .43, .1), (END, .08)),
                                       trunk=((GRIP, 4.8), (UP, 4.), (UP + .2, 1.6), (FREE, 1.2), (FREE + .4, 1.), (FREE + .7, .3), (END, .2)), neck=((GRIP, 5.), (UP, 4.), (UP + .2, 1.5), (FREE, 1.5), (FREE + .4, 1.5), (FREE + .7, .4), (END, .4))).items()}
doll.start(victim.poses[i0], victim.poses[i0 - 1], 1 / RATE)
poses, rest = list(victim.poses[:i0 + 1]), None
for i in range(i0 + 1, len(t)):
    doll.let_go()
    if i < i1:
        k = 1 - ease(t[i], GRIP, GRIP + .12)
        face = attacker.turned("chest", (0, 0, 1.))[i] * [1, 0, 1]
        doll.hold("chest", V.shoulders + [0, -36, 11], (fists["l"][i] + fists["r"][i]) / 2 + [0, -23, 0] + face * 2, 9000, 700, name="forearms")      # and the forearms bear against his ribs: without it he hangs like a cloth
        for s in "lr":
            doll.hold("chest", CLOTH[s], fists[s][i] + slack[s] * k, name=s)
            if GRIP + .16 < t[i] < FREE - .10:                 # and he hangs on to the arms that hold him, as strong as hands are
                mine = "r" if s == "l" else "l"
                h = V.hand[mine]
                doll.hold(f"hand_{mine}", V.pivot[f"hand_{mine}"] + h.fingers * 7 + h.palm * 3, wrist[s][i] + outward[s][i], 2500, 160)
    a = attacker.poses[i]
    doll.beside([(a.at[f"{u}_{s}"] * to_v, a.at[f"{v}_{s}"] * to_v, r) for u, v, r in (("thigh", "calf", 6), ("calf", "foot", 4)) for s in "lr"] + [(a.at["pelvis"] * to_v, a.at_point(A.chest, A.shoulders) * to_v, 9)])
    if rest is None and t[i] > FREE + .4:                   # he is down: from here on his muscles only keep the shape he lies in. Pulled toward yet another shape a lying man rolls and kicks
        rest = doll.goals(poses[-1])
    poses.append(doll.run(1 / RATE, rest or body(t[i]), {k: max(v[i], .2) if rest else v[i] for k, v in awake.items()}))
fell = Played(V, t, poses)
gap = max(np.linalg.norm(poses[i].at_point(V.chest, CLOTH[s]) - fists[s][i]) for i in range(i0 + 15, i1) for s in "lr")
hips_up = np.array([p.at["pelvis"][1] for p in poses])
land = t[i1 + int(np.argmax(hips_up[i1:] < 20))]
print(f"fists and chest at most {gap:.1f} cm apart while he is held; his hips touch down at {land:.2f} s, {np.linalg.norm((poses[-1].at['pelvis'] - poses[i0].at['pelvis'])[[0, 2]]) / V.scale:.2f} m from where he stood")
events = {"grip": GRIP, "let go": FREE, "lands": float(land)}
attacker.save(sys.argv[3], fps=30, start=0, end=END, name="throw_attacker", events=events)
fell.save(sys.argv[4], fps=30, start=0, end=END, name="throw_victim", events=events)
