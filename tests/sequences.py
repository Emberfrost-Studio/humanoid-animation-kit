"""sequences.py <walk_brisk.npz> <walk.npz> <combo.npz>: playing clips one after another adds nothing of its own, and the measures tell a join in step from one that is not."""
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hak import sequence                                       # noqa: E402
from hak.clip import Clip                                      # noqa: E402

brisk, walk, combo = (Clip.load(f) for f in sys.argv[1:4])
lap = (len(brisk) - 1) / brisk.fps
for fade in (0, .2):                                           # a loop blended into itself in step is just that loop, travel and all
    c, meet = sequence.chain([(brisk, 0, lap, 0), (brisk, 0, 2 * lap, fade)])
    off = np.linalg.norm(c.at - brisk.repeated(3).at, axis=2).max()
    assert off < .3 and np.abs(c.A - brisk.repeated(3).A).max() < .02, off
    assert not sequence.joins(c, meet)[0]["wrong"]
half = [(walk, 0, 1.2, 0), (walk, .6, 1.8, .2)]
c, meet = sequence.chain(half)
bad = sequence.joins(c, meet)[0]
assert bad["slide"]["l"] > 20 and bad["hitches"] and dict((p, v) for p, v, _ in bad["jolts"])["left foot"] > 3, bad
c, meet = sequence.chain([(walk, 0, 1.2, 0), (combo, 0, 1.5, 0)])      # no blend at all: the body jumps, and the place is right
row = sequence.joins(c, meet)[0]
assert row["jolts"][0][1] > 20 and abs(row["jolts"][0][2] - 1.2) < .03, row["jolts"][0]
hips = c.place("pelvis")                                        # it goes on from where it is, never back to the start of the next clip
assert np.linalg.norm(np.diff(hips, axis=0)[:, [0, 2]], axis=1).max() < 5
# two clips on the spot, one with the hips 10 cm further ahead over the same feet, and a ball no hand holds: played on the spot the feet stay; carried by the hips' speed they would slide those 10 cm
stand = copy.deepcopy(walk)
stand.A, stand.at = np.repeat(walk.A[:1], 61, 0), np.repeat(walk.at[:1], 61, 0)
stand.fingers, stand.down, stand.loop = {n: np.repeat(v[:1], 61, 0) for n, v in walk.fingers.items()}, {s: np.ones(61, bool) for s in "lr"}, False
stand.props = {"ball": dict(kind="ball", hand="", size=[5.], at=np.zeros((61, 3)), R=np.tile(np.eye(3), (61, 1, 1)))}
lean = copy.deepcopy(stand)
lean.at[:, [i for i, n in enumerate(stand.parts) if not n.startswith(("foot", "toe"))]] += [0, 0, 10]
slides = {on_spot: max(sequence.joins(*sequence.chain([(lean, 0, .5, 0), (stand, 0, 1, .3)], in_place=on_spot))[0]["slide"].values()) for on_spot in (True, False)}
assert slides[True] < .5 and slides[False] > 9, slides
low, _ = sequence.chain([(walk, 0, 4.8, 0)])
c, meet = sequence.over(low, combo, .3, 1.6, 1.)
legs = [i for i, n in enumerate(c.parts) if n.startswith(("pelvis", "thigh", "calf", "foot", "toe"))]
same = np.linalg.norm(c.at - low.at, axis=2).max(axis=1)
assert np.abs(c.at[:, legs] - low.at[:, legs]).max() < 1e-6 and same[:60].max() < 1e-6 and same[-120:].max() < 1e-6 and same[100] > 10
# in the middle the chest is turned against the hips as the swing has it
mid, own = c.part("chest"), round((.3 + .7) * combo.fps)
i = round(1.7 * c.fps)
assert np.abs(c.A[i, 0].T @ c.A[i, mid] - combo.A[own, 0].T @ combo.A[own, mid]).max() < .02
try:
    sequence.chain([(walk, 0, 1.2, 0), (walk, 0, .1, .2)])
    raise SystemExit("a clip shorter than its blend has to be refused")
except ValueError:
    pass
print("the same loop", round(off, 3), "cm off; out of step", {s: round(v) for s, v in bad["slide"].items()}, "cm of slide")
