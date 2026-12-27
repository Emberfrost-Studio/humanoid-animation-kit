"""A steady walk ahead at any pace, that loops. Hips, knees and feet swing the way people's do (gait.Stride), so nothing kicks when it gets quick. For stops and single steps take walk.py.

    python stride.py rig.json out/stride.npz [--speed 90] [--cycle 1.33] [--arms 1] [--loose 2] [--uneven .08] [--lean 3] [--hang 5] [--fps 60] [--way 0] [--aimed] [--sway 6]

loose: how loosely the arms hang, 0 a stiff piece, 1 a relaxed walker, 2 clearly loose. uneven: how much more the right arm swings than the left; nobody walks in exact mirror. hang: degrees the shoulders hang below the rig's rest pose. speed: cm a second in kit space (a leg is 80.6). cycle: seconds for two steps; without it what people take at that speed. Over 170 cm/s people run: a game that walks faster keeps the stride near 145 cm (speed x cycle) and quickens the step.
way: where he goes, degrees to his left: 90 a sidestep, 180 backward. --face says how far the hips turn.
aimed: for games that hold chest and head to where the player aims. Without it, for a third person camera or a film, the upper body is free: the chest turns, nods and leans more and goes half-way along with the hips; the head looks ahead.
sway: walking sideways, degrees the arms swing to either side, along the way he goes."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from hak.body import Rig                                       # noqa: E402
from hak.curves import clock                                   # noqa: E402
from hak.gait import Stride, retreating, ring, striding                    # noqa: E402
from hak.performance import Performance                        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("rig"), ap.add_argument("out"), ap.add_argument("--speed", type=float, default=90.), ap.add_argument("--cycle", type=float), ap.add_argument("--arms", type=float, default=1.), ap.add_argument("--lean", type=float, default=3.)
ap.add_argument("--stand-off", type=float, default=11.), ap.add_argument("--hang", type=float, default=5.), ap.add_argument("--loose", type=float, default=2.), ap.add_argument("--uneven", type=float, default=.08), ap.add_argument("--fps", type=int, default=60), ap.add_argument("--way", type=float, default=0.), ap.add_argument("--face", type=float), ap.add_argument("--aimed", action="store_true"), ap.add_argument("--sway", type=float, default=6.)
args = ap.parse_args()
rig = Rig(args.rig)
pace = args.speed / (rig.thigh + rig.calf)
back = abs(args.way) > 100                                     # behind him he walks backward
cycle = args.cycle or (1.81 - .355 * pace if back else 1.81 - .48 * pace if pace < 2 else 1.8 / pace)
cycle = round(cycle * args.fps / 2) * 2 / args.fps             # a step must be a whole number of frames
t = clock(-cycle, 2 * cycle)
face = args.face if args.face is not None else (args.way - np.copysign(180, args.way)) * .76 if back else args.way * .76      # sideways the hips turn most of the way, and the legs nearly walk ahead
go = np.radians(args.way - face)
manner = (retreating if back else striding)(pace)
for leg in {id(m): m for m in manner.values()}.values():
    leg["wide"] += 1.5 * abs(np.sin(np.radians(args.way)))       # sideways the feet cross: a little more room between them
feet = Stride(rig, t, manner, cycle, args.speed * np.cos(go), args.speed * np.sin(go), face=face)
step = lambda late=0.: ring([(k / 8, np.cos(np.pi * k / 4)) for k in range(8)], t / cycle - late)      # 1 = the left foot lands, -1 the right one
hurry = min(max(pace - 1, 0) / 2.1, 1)                         # 0 a stroll, 1 a game's quick walk
hips = feet.hips + [0, args.lean * .5, 0]
turned = -1 if back else 1                                      # walking backward the landing foot is the rear one, so arms and shoulders swing the other way round
trunk = 0. if args.aimed else face * .5                          # a free chest goes half-way along with the hips
aside = np.sin(np.radians(args.way - trunk)) if args.way else 0.      # how far he walks sideways of his own chest
swings = args.arms * (1 - .35 * abs(np.sin(np.radians(args.way - trunk))))      # sideways the arms swing less, and with the chest, not with the hips
twice = lambda late: np.cos(4 * np.pi * (t / cycle - late))    # what both feet do alike
# the chest turns against the hips, leans over the standing foot and gives a little at every step; the head follows a few frames later and keeps part of it back. A head that stands still looks dead
live = 1. if args.aimed else 1.3                               # not the lean to the sides: that is what makes the head sway
chest = np.column_stack([trunk + live * 4.7 * turned * step(.04), args.lean + live * (1 - .6 * abs(aside) * (live > 1)) * (2.1 - .2 * hurry) * twice(.38), -(1.5 + .1 * hurry) * step(.09) - (0 if args.aimed else 3 * aside)])
head = np.column_stack([2.7 * turned * step(.1), 1 + 1.5 * twice(.46), -(1 + .1 * hurry) * step(.15)])
# the collar bones: each shoulder goes ahead with its arm and sinks as its own foot takes the weight. Many games hold the chest still for aiming, and then this is all the life the shoulders have
sink, reach = (1 + 1.4 * hurry) * step(.08), (2 + 2.3 * hurry) * turned * step(.04)
low, front = -args.hang - (.6 + 1.6 * hurry) * twice(.12), .5 * args.hang      # and both dip as he lands
p = Performance(rig, t, feet, hips, 0, chest, head, shrug=np.column_stack([low - sink, front - reach, low + sink, front + reach]))
arm = {}
for s, g in (("l", -1), ("r", 1)):                             # each arm goes with the other side's foot, from the shoulder down: the upper arm first, then the elbow, then the hand
    own = 1 + g * args.uneven
    near = max(0, (1 if s == "l" else -1) * np.sin(np.radians(face - trunk)))      # the hips turned toward this arm bring the thigh under its hand: it stays further out
    a, up = g * turned * step(.03 + .01 * g * (args.uneven > 0)), .5 * (g * turned < 0) + .06 + .02 * args.loose + .01 * g * (args.uneven > 0)
    bend = ring(sorted(((up + k) % 1, v) for k, v in ((-.4, .08), (-.2, .55), (0, 1), (.19, .42), (.36, .05))), t / cycle)
    arm[s] = p.hanging(s, -5 + (10 + 9 * hurry) * swings * own * a, 13 - 25 * g * args.uneven + (17 + 24 * hurry) * swings * own * bend, out=args.stand_off + 4 * hurry * a * (1 - near) + 4 * near, into=args.stand_off * -.6 + (3 * a + 7 * a ** 2) * (1 - near) - 7 * near,
                       palm=38 + 10 * a, loose=args.loose, face=trunk if args.way else None,
                       sway=args.sway * abs(aside) * step(-.05 * (1 if (s == "l") == (args.way > 0) else -1)))      # the arm on the side he goes to is a little early
p.arms(arm, rate=30, stages=((5, 30), (10, 20)), loop=cycle)
for s in "lr":
    p.fingers(s, (0, "relaxed", 0))
p.save(args.out, fps=args.fps, start=0, end=cycle, loop=True, name="stride", events={"left foot": 0., "right foot": cycle / 2})
print(f"travels {args.speed * cycle / rig.scale:.3f} m in {cycle:.3f} s on this rig: move the character at {args.speed / rig.scale:.3f} m/s")
