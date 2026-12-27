"""A steady walk ahead at any pace, that loops. Hips, knees and feet swing the way people's do (gait.Stride), so nothing kicks when it gets quick. For stops and single steps take walk.py.

    python stride.py rig.json out/stride.npz [--speed 90] [--cycle 1.33] [--arms 1] [--lean 3] [--hang 5] [--fps 60]

hang: degrees the shoulders hang below the rig's rest pose. speed: cm a second in kit space (a leg is 80.6). cycle: seconds for two steps; without it what people take at that speed. Over 170 cm/s people run: a game that walks faster keeps the stride near 145 cm (speed x cycle) and quickens the step."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from hak.body import Rig                                       # noqa: E402
from hak.curves import clock                                   # noqa: E402
from hak.gait import Stride, ring, striding                    # noqa: E402
from hak.performance import Performance                        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("rig"), ap.add_argument("out"), ap.add_argument("--speed", type=float, default=90.), ap.add_argument("--cycle", type=float), ap.add_argument("--arms", type=float, default=1.), ap.add_argument("--lean", type=float, default=3.)
ap.add_argument("--stand-off", type=float, default=11.), ap.add_argument("--hang", type=float, default=5.), ap.add_argument("--fps", type=int, default=60)
args = ap.parse_args()
rig = Rig(args.rig)
pace = args.speed / (rig.thigh + rig.calf)
cycle = args.cycle or (1.81 - .48 * pace if pace < 2 else 1.8 / pace)
cycle = round(cycle * args.fps / 2) * 2 / args.fps             # a step must be a whole number of frames
t = clock(-cycle, 2 * cycle)
feet = Stride(rig, t, striding(pace), cycle, args.speed)
step = lambda late=0.: ring([(k / 8, np.cos(np.pi * k / 4)) for k in range(8)], t / cycle - late)      # 1 = the left foot lands, -1 the right one
hurry = min(max(pace - 1, 0) / 2.1, 1)                         # 0 a stroll, 1 a game's quick walk
hips = feet.hips + [0, args.lean * .5, 0]
twice = lambda late: np.cos(4 * np.pi * (t / cycle - late))    # what both feet do alike
# the chest turns against the hips, leans over the standing foot and gives a little at every step; the head follows a few frames later and keeps part of it back. A head that stands still looks dead
chest = np.column_stack([(4 + .7 * hurry) * step(.04), args.lean + (1.5 + .4 * hurry) * twice(.38), -(1.9 + .9 * hurry) * step(.09)])
head = np.column_stack([(2.2 + .3 * hurry) * step(.1), 1 + (1.1 + .4 * hurry) * twice(.46), -(1.2 + .5 * hurry) * step(.15)])
# the collar bones: each shoulder goes ahead with its arm and sinks as its own foot takes the weight. Many games hold the chest still for aiming, and then this is all the life the shoulders have
sink, reach = (1 + 1.4 * hurry) * step(.08), (2 + 2.3 * hurry) * step(.04)
low, front = -args.hang - (.6 + 1.6 * hurry) * twice(.12), .5 * args.hang      # and both dip as he lands
p = Performance(rig, t, feet, hips, 0, chest, head, shrug=np.column_stack([low - sink, front - reach, low + sink, front + reach]))
arm = {}
for s, g in (("l", -1), ("r", 1)):                             # each arm with the other side's foot, a little late; it passes behind him nearly straight and bends as it comes to the front
    a, b = g * step(.02), g * step(.06)
    arm[s] = p.hanging(s, -5 + (10 + 9 * hurry) * args.arms * a, 22 + 8 * hurry + (8 + 13 * hurry) * args.arms * b + 3 * hurry * b ** 2, out=args.stand_off + 4 * hurry * a, into=args.stand_off * -.6 + 3 * a + 7 * a ** 2, palm=18)
p.arms(arm, rate=30, stages=((5, 30), (10, 20)))
for s in "lr":
    p.fingers(s, (0, "relaxed", 0))
p.save(args.out, fps=args.fps, start=0, end=cycle, loop=True, name="stride", events={"left foot": 0., "right foot": cycle / 2})
print(f"travels {args.speed * cycle / rig.scale:.3f} m in {cycle:.3f} s on this rig: move the character at {args.speed / rig.scale:.3f} m/s")
