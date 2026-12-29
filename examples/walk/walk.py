"""A walk that loops, from footsteps. Every number a director will ask about is an option.

    python walk.py rig.json out/walk.npz [--beat .60] [--stride 60] [--width 6.5] [--swing 1] [--out 16] [--mood calm|brisk|heavy] [--limp .1]

beat: seconds a step (.52 brisk, .60 easy, .72 slow). stride: cm between two footfalls, in kit space (52 slow, 60 easy, 70 brisk). swing: how much of the arms' swing to keep.
out: degrees the arms stand off the sides (16 passes slim trousers with 3 cm of air, more for skirts and hip plates).
limp: how much of the cycle the right foot lands late, .1 or more. He hurries off the bad right leg, sinks and leans over it. Even steps with a sad face are no limp."""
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
ap.add_argument("rig"), ap.add_argument("out"), ap.add_argument("--beat", type=float), ap.add_argument("--stride", type=float), ap.add_argument("--width", type=float, default=6.5), ap.add_argument("--swing", type=float), ap.add_argument("--out", type=float, default=16.3, dest="out_deg"), ap.add_argument("--mood", default="calm", choices=("calm", "brisk", "heavy"))
ap.add_argument("--fps", type=int, default=30), ap.add_argument("--limp", type=float, default=0.), ap.add_argument("--loose", type=float, default=1.5), ap.add_argument("--uneven", type=float, default=.08)      # how loosely the hands hang (0: one stiff piece with the arm); how much more the right arm swings than the left
args = ap.parse_args()
# low, high: the hips' height as the heel has landed and as the legs pass. ahead: the weight before the hips (further back with a longer stride, or the body drops onto every step)
beat, stride, swing, lean, low, high, ahead = dict(calm=(.60, 60, 1., 2., 78, 80, -6.8), brisk=(.5, 66, 1.7, 3., 77.5, 79.4, -9.8), heavy=(.72, 58, .8, 6., 77.4, 79.6, -5.2))[args.mood]
beat, stride, swing = args.beat or beat, args.stride or stride, args.swing if args.swing is not None else swing
beat = round(beat * args.fps) / args.fps                       # a step must be a whole number of frames, or the loop hitches

rig, cycle = Rig(args.rig), 2 * beat
half = beat + round(args.limp * cycle * args.fps) / args.fps      # when the right foot lands; the left one at 0
rest = cycle - half
t = clock(-2 * cycle, 3 * cycle)                               # solved with two cycles before and after, so that nothing at the ends reaches the loop
steps = [Step("lr"[i % 2], i // 2 * cycle + i % 2 * half, i * stride, x=args.width, toe_up=15, lift=54 if beat > .65 else 60 if beat > .55 else 63) for i in range(-6, 9)]
feet = Walk(rig, steps, t, double=.12 * cycle)

# 1 = the left foot is a step ahead (it has just landed), -1 the right one. Hips turn with the legs, the chest against them, everything a little later the higher it is
lead = lambda late=0.: loop_key(t - late, cycle, .05, (0, 1), (half, -1))
over = lambda late=0.: loop_key(t - late, cycle, .05, (.35 * half, 1), (half + .35 * rest, -1))          # 1 = the weight is over the left foot
hips = np.column_stack([-6 * lead(), 0 * t + lean, 2.6 * over(.02)])
nod = lambda late=0.: loop_key(t - late, cycle, .05, (.25 * half, -1), (.75 * half, 1), (half + .25 * rest, -1), (half + .75 * rest, 1))              # he comes upright after the landing and gives forward before the next
# a head that stands still looks dead: it goes with the chest, a few frames later and less far
chest = np.column_stack([5 * lead(.04) * swing ** .5, lean - 1 + 2.8 * nod(), 45 * args.limp * np.minimum(over(.04), 0)])
head = np.column_stack([3 * lead(.12), 1.5 + 1.9 * nod(.06), -.6 * over(.12)])
height = feet.ride(low, high) + 35 * args.limp * loop_key(t, cycle, .05, (.5 * half, 0), (half + .3 * rest, -1))                                  # so high that the standing leg is nearly straight as the other passes it: lower, and he sneaks
p = Performance(rig, t, feet, hips, height, chest, head, ahead=ahead)

# arms: each goes with the other side's foot, a little after it. The elbow opens as the arm goes back.
# The hand passes beside the thigh, not in front of it: the arm slants out all the way down, most as the leg comes through, and the palm looks at the thigh, a little to the back. Bulky clothes: --out 20, and measure with touch.py
arm = {}
for s, g in (("l", -1), ("r", 1)):
    a, own = g * lead(.05), 1 + g * args.uneven
    arm[s] = p.hanging(s, -3 + 12 * swing * own * a, 17 - 25 * g * args.uneven + 7 * swing * own * loop_key(t - .10, cycle, .05, (0, g), (half, -g)), out=args.out_deg, into=args.out_deg * -.73 + 3 * a + 9 * a ** 2, palm=30, loose=args.loose)
p.arms(arm, rate=30, stages=((5, 30), (10, 20)), loop=cycle)
for s in "lr":
    p.fingers(s, (0, "relaxed", 0))
p.save(args.out, fps=args.fps, start=0, end=cycle, loop=True, name="walk", events={"left foot": 0., "right foot": half})
print(f"travels {2 * stride / rig.scale:.3f} m in {cycle:.3f} s on this rig: move the character at {stride / rig.scale / beat:.3f} m/s")
