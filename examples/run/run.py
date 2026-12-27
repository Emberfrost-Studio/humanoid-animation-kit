"""A run that loops. Not a fast walk: between two steps both feet are off the floor.

    python run.py rig.json out/run.npz [--speed 420] [--beat .3333] [--lean 9]

speed: kit cm a second (300 a jog, 420 a man in armour, 600 a sprint). beat: seconds a step (.33; a sprint .25). Whole frames at 30 fps, or the loop hitches."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from hak.body import Rig                                       # noqa: E402
from hak.curves import clock, loop_key                         # noqa: E402
from hak.gait import Run                                       # noqa: E402
from hak.performance import Performance                        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("rig"), ap.add_argument("out"), ap.add_argument("--speed", type=float, default=420), ap.add_argument("--beat", type=float, default=1 / 3), ap.add_argument("--lean", type=float, default=9)
args = ap.parse_args()
rig, beat = Rig(args.rig), round(args.beat * 30) / 30
cycle = 2 * beat
t = clock(-6 * cycle, 7 * cycle)                                # long margins: the flight is integrated, and its start must die away
feet = Run(rig, t, args.speed, beat, stance=.57 * beat)
lead = lambda late=0.: loop_key(t - late, cycle, .035, (-.08, 1), (beat - .08, -1))    # 1: the left thigh is ahead, which is .08 s BEFORE its foot lands: arms timed to the footfall look like ambling
nod = lambda late=0.: loop_key(t - late, beat, .03, (.10, 1), (.10 + beat / 2, -1))       # once a step: down as the foot takes the weight
hips = feet.hips + np.column_stack([0 * t, args.lean * .5 + 0 * t, 0 * t])
chest = np.column_stack([10 * lead(.02), args.lean + 1.6 * nod(.03), -.4 * feet.hips[:, 2]])
head = np.column_stack([1.5 * lead(.06), 3 + 1.2 * nod(.07), 0 * t])
p = Performance(rig, t, feet, hips, 0, chest, head)
arm = {}
for s, g in (("l", -1), ("r", 1)):                                # the elbows stay bent and pump; the fists come up in front and go back past the hips
    a = g * lead(.03)
    arm[s] = p.hanging(s, -8 + 34 * a, 84 + 12 * loop_key(t - .05, cycle, .04, (-.08, g), (beat - .08, -g)), out=14, calm=.8)
p.arms(arm, rate=60, stages=((5, 30), (10, 20)), say=False)
for s in "lr":
    p.fingers(s, (0, "fist", 0))
p.save(args.out, fps=30, start=0, end=cycle, loop=True, name="run", events={"left foot": 0., "right foot": beat})
print(f"move the character at {args.speed / rig.scale:.3f} m/s on this rig")
