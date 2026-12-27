"""A walk that loops, from footsteps. Every number a director will ask about is an option.

    python walk.py rig.json out/walk.npz [--beat .60] [--stride 60] [--width 5] [--swing 1] [--out 16] [--mood calm|brisk|heavy]

beat: seconds a step (.52 brisk, .60 easy, .72 slow). stride: cm between two footfalls, in kit space (52 slow, 60 easy, 70 brisk). swing: how much of the arms' swing to keep.
out: degrees the arms stand off the sides (16 passes slim trousers with 3 cm of air, more for skirts and hip plates)."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from hak.body import Rig                                       # noqa: E402
from hak.curves import clock, loop_key, wander                 # noqa: E402
from hak.gait import Step, Walk                                # noqa: E402
from hak.performance import Performance                        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("rig"), ap.add_argument("out"), ap.add_argument("--beat", type=float), ap.add_argument("--stride", type=float), ap.add_argument("--width", type=float, default=5.), ap.add_argument("--swing", type=float), ap.add_argument("--out", type=float, default=16.3, dest="out_deg"), ap.add_argument("--mood", default="calm", choices=("calm", "brisk", "heavy"))
ap.add_argument("--fps", type=int, default=30)
args = ap.parse_args()
# low, high: the hips' height as the heel has landed and as the legs pass. ahead: the weight before the hips (further back with a longer stride, or the body drops onto every step)
beat, stride, swing, lean, low, high, ahead = dict(calm=(.60, 60, 1., 2., 77.6, 80.1, -6.4), brisk=(.5, 66, 1.7, 3., 76.2, 79.2, -8.9), heavy=(.72, 58, .8, 6., 76.2, 79.6, -4.4))[args.mood]
beat, stride, swing = args.beat or beat, args.stride or stride, args.swing if args.swing is not None else swing
beat = round(beat * args.fps) / args.fps                       # a step must be a whole number of frames, or the loop hitches

rig, cycle = Rig(args.rig), 2 * beat
t = clock(-2 * cycle, 3 * cycle)                               # solved with two cycles before and after, so that nothing at the ends reaches the loop
steps = [Step("lr"[i % 2], i * beat, i * stride, x=args.width, toe_up=15, lift=54 if beat > .65 else 60 if beat > .55 else 63) for i in range(-6, 9)]
feet = Walk(rig, steps, t, double=.12 * cycle)

# 1 = the left foot is a step ahead (it has just landed), -1 the right one. Hips turn with the legs, the chest against them, everything a little later the higher it is
lead = lambda late=0.: loop_key(t - late, cycle, .05, (0, 1), (beat, -1))
over = lambda late=0.: loop_key(t - late, cycle, .05, (.35 * beat, 1), (1.35 * beat, -1))          # 1 = the weight is over the left foot
hips = np.column_stack([-6 * lead(), 0 * t + lean, 2.6 * over(.02)])
chest = np.column_stack([3.6 * lead(.04) * swing ** .5, 0 * t + lean - 1 + .8 * loop_key(t, beat, .05, (.15 * beat, 1), (.65 * beat, -1)), -1.4 * over(.06)])
head = np.column_stack([.6 * lead(.08), 0 * t + 1.5, -.5 * over(.1)])
height = feet.ride(low, high)                                  # so high that the standing leg is nearly straight as the other passes it: lower, and he sneaks
p = Performance(rig, t, feet, hips, height, chest, head, ahead=ahead)

# arms: each goes with the other side's foot, a little after it. The elbow opens as the arm goes back.
# The hand passes beside the thigh, not in front of it: the arm slants out all the way down, most as the leg comes through, and the palm looks at the thigh, a little to the back. Bulky clothes: --out 20, and measure with touch.py
arm = {}
for s, g in (("l", -1), ("r", 1)):
    a = g * lead(.05)
    arm[s] = p.hanging(s, -3 + 12 * swing * a, 17 + 7 * swing * loop_key(t - .10, cycle, .05, (0, g), (beat, -g)), out=args.out_deg, into=args.out_deg * -.73 + 3 * a + 9 * a ** 2, palm=18)
p.arms(arm, rate=30, stages=((5, 30), (10, 20)))
for s in "lr":
    p.fingers(s, (0, "relaxed", 0))
p.save(args.out, fps=args.fps, start=0, end=cycle, loop=True, name="walk", events={"left foot": 0., "right foot": beat})
print(f"travels {2 * stride / rig.scale:.3f} m in {cycle:.3f} s on this rig: move the character at {stride / rig.scale / beat:.3f} m/s")
