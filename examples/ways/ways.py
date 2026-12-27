"""Walks for a game that faces one way and moves in eight, standing and crouched: one footstep system, so that every clip lands the left foot at the same moment and blends without sliding.

    python ways.py rig.json out/left.npz --way left [--speed 250] [--beat .33]

way: forward, forward_left, left, back_left, back, any of them with _right for _left, and crouch_ before it. speed: cm/s in kit space. beat: seconds a step.
Chest and head look ahead all the time, as an aiming game holds them; the hips turn part of the way into the step and the arms go with the chest."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from hak.body import Rig, ry                                   # noqa: E402
from hak.curves import clock, loop_key                         # noqa: E402
from hak.gait import Plant, Stand                              # noqa: E402
from hak.performance import Performance                        # noqa: E402

# way: where he goes, 0 ahead, 90 his left, 180 back. wide: cm of each foot from the line. face: how far the hips turn that way, degrees. land, air, leave: the foot's pitch as it lands, swings and goes.
# heel: (share of a step after landing, degrees) the heel is up while he stands: a deep crouch stays on the balls of the feet, a long step back lands on the toes and lets the heel down.
# Found by a search over the kit's own checks (joints, speeds, pops, shins that touch, soles under the floor), then looked at.
WAYS = dict(
    forward=dict(way=0, speed=250, beat=0.3333, wide=6, face=0, toes=6, land=-17, heel=((0, 0),), leave=47.5, air=43, double=0.03, settle=0.07, lift=0.24, clear=3.4, height=73.5, bob=1.0, ahead=0.8),
    forward_left=dict(way=45, speed=250, beat=0.3333, wide=7, face=30, toes=5, land=-17, heel=((0, 0),), leave=41.7, air=41.2, double=0.03, settle=0.086, lift=0.2, clear=3, height=71.4, bob=0.8, ahead=-0.2),
    left=dict(way=90, speed=250, beat=0.3333, wide=10.5, face=50, toes=5, land=-12, heel=((0, 0),), leave=32.4, air=31.8, double=0.03, settle=0.07, lift=0.253, clear=2.3, height=71, bob=0.8, ahead=1.9),
    back_left=dict(way=135, speed=150, beat=0.5833, wide=7.2, face=-19, toes=8, land=35, heel=((0, 30), (0.5, 10), (0.9, 2)), leave=6, air=33, double=0.05, settle=0.24, lift=0.15, clear=3.2, height=68, bob=0.8, ahead=0.7),
    back=dict(way=180, speed=150, beat=0.5833, wide=8, face=0, toes=8, land=34, heel=((0, 30), (0.5, 10), (0.9, 2)), leave=6, air=25.7, double=0.05, settle=0.24, lift=0.131, clear=2.8, height=68, bob=0.8, ahead=0.8),
    crouch_forward=dict(way=0, speed=125, beat=0.5167, wide=14.8, face=0, toes=12, land=6, heel=((-0.1, 24), (0.5, 36.7), (1.0, 50)), leave=53.7, air=53, double=0.07, settle=0.102, lift=0.196, clear=2.6, height=47.4, bob=1.0, ahead=6),
    crouch_forward_left=dict(way=45, speed=125, beat=0.5167, wide=17.8, face=37, toes=8, land=4.5, heel=((-0.1, 32), (0.5, 39.5), (1.0, 50)), leave=53.6, air=58.4, double=0.068, settle=0.07, lift=0.131, clear=2.4, height=47, bob=1.0, ahead=-0.2),
    crouch_left=dict(way=90, speed=125, beat=0.5167, wide=18, face=51.5, toes=8, land=0, heel=((-0.1, 37), (0.5, 48), (1.0, 57)), leave=58, air=88, double=0.1, settle=0.15, lift=0.17, clear=4, height=49.5, bob=1.0, ahead=1),
    crouch_back_left=dict(way=135, speed=75, beat=0.5667, wide=11, face=-14, toes=12, land=24.4, heel=((-0.1, 50), (0.5, 49.6), (1.0, 35.8)), leave=20.3, air=50, double=0.164, settle=0.2, lift=0.093, clear=2.4, height=47.3, bob=0.8, ahead=3.3),
    crouch_back=dict(way=180, speed=75, beat=0.5667, wide=8, face=0, toes=12, land=27.8, heel=((-0.1, 44), (0.5, 49.5), (1.0, 35.7)), leave=20, air=46.7, double=0.168, settle=0.192, lift=0.098, clear=2.4, height=47.2, bob=0.8, ahead=4),
)


def side(name):
    """The numbers of a way; the right ones are the left ones mirrored."""
    k = WAYS[name.replace("right", "left")]
    return dict(k, way=-k["way"], face=-k["face"]) if "right" in name else dict(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rig"), ap.add_argument("out"), ap.add_argument("--way", default="left"), ap.add_argument("--speed", type=float), ap.add_argument("--beat", type=float), ap.add_argument("--fps", type=int, default=60)
    args = ap.parse_args()
    k, rig, low = side(args.way), Rig(args.rig), args.way.startswith("crouch")
    speed, beat = args.speed or k["speed"], round((args.beat or k["beat"]) * args.fps) / args.fps      # a whole number of frames, or the loop hitches
    cycle, stride, way = 2 * beat, speed * beat, np.radians(k["way"])
    t, go = clock(-3 * cycle, 4 * cycle), np.array([np.sin(way), np.cos(way)])

    plants, share = [], []
    for i in range(-9, 11):
        g, at = (1, -1)[i % 2], i * beat
        x, z = (ry(k["face"]) @ [g * k["wide"], 0, 0])[[0, 2]] + go * stride * i
        plants.append(Plant("lr"[i % 2], at, x, z, yaw=1.15 * k["face"] + g * k["toes"], off=at + beat + k["double"], land=k["land"], leave=k["leave"], air=k["air"], settle=k["settle"], peel=k["lift"], clear=k["clear"],
                            heel=tuple((at + a * beat, h) for a, h in k["heel"])))
        share += [(at + .004, float(g < 0)), (at + k["double"] - .004, float(g > 0))]                  # the weight goes over while both feet are down
    for f in "lr":
        next(p for p in plants if p.foot == f).down = -99
    feet = Stand(rig, plants, share, t)

    lead, along = loop_key(t, cycle, .04, (0, 1), (beat, -1)), np.cos(way)                             # 1 = the left foot has just landed
    hips = np.column_stack([k["face"] - 5 * lead * along, 0 * t + 3, 2.4 * loop_key(t - .01, cycle, .04, (.5 * beat, 1), (1.5 * beat, -1))])
    height = rig.sole + k["height"] + k["bob"] * loop_key(t, beat, .03, (.12 * beat, -1), (.62 * beat, 1))
    still = np.zeros((len(t), 3))
    p = Performance(rig, t, feet, hips, height, still, still, ahead=k["ahead"])
    late = loop_key(t - .05, cycle, .04, (0, 1), (beat, -1)) * (along if abs(along) > .35 else .35)
    p.arms({s: p.hanging(s, (18 if low else 2) + (8 if low else 15) * g * late, (62 if low else 30) + 8 * g * late, out=24 if low else 16, into=-14 if low else -10, palm=18, face=0) for s, g in (("l", -1), ("r", 1))},
           rate=30, stages=((5, 30), (10, 20)))
    for s in "lr":
        p.fingers(s, (0, "relaxed", 0))
    p.save(args.out, fps=args.fps, start=0, end=cycle, loop=True, name=args.way, events={"left foot": 0., "right foot": beat})
    print(f"move the character at {speed / rig.scale:.3f} m/s, {k['way']:.0f} degrees to its left")


main()
