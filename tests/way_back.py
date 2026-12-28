"""way_back.py <heavy.npz> <guard.npz to write> <second guard to write> <combo.npz> <third guard to write>: the raised hold of the heavy blow as the guard he goes back to. From just after the hit one arm alone cannot follow the haft; both hands meeting can. The checker is run on the same guard afterwards."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hak import blends                                         # noqa: E402
from hak.clip import Clip                                      # noqa: E402

c, g, f = Clip.load(sys.argv[1]), Clip(), 27
g.__dict__.update(c.__dict__)
g.A, g.at, g.down, g.events, g.fingers = c.A[f:f + 1], c.at[f:f + 1], {}, {}, {b: v[f:f + 1] for b, v in c.fingers.items()}
g.props = {n: {**p, "at": p["at"][f:f + 1], "R": p["R"][f:f + 1]} for n, p in c.props.items()}
g.save(sys.argv[2])
alone, both = (blends.way_back(c, g, "sword", 45, meet=m) for m in (False, True))
a, b = blends.worst(alone), blends.worst(both)
wrong = lambda w: [n for n, (v, most) in w.items() if most is not None and v > most]
assert len(wrong(a)) == 4 and not wrong(b), (a, b)
for way in (alone, both):                                      # nothing jumps where the blend begins and ends, and no arm changes its length
    for i, x, k in ((0, c, 45), (-1, g, 0)):
        for s in "lr":
            for n, part in (("elbow", "forearm"), ("hand", "hand")):
                q = x.axes("chest")[k].T @ (x.place(f"{part}_{s}")[k] - x.place(f"clavicle_{s}")[k])
                assert np.linalg.norm(way[f"{n}_{s}"][i] - q - (x.axes("chest")[k].T @ (x.place(f"clavicle_{s}")[k] - x.place("chest")[k]))) < .6, (n, s, i)
    for s in "lr":
        long = np.linalg.norm(way[f"hand_{s}"] - way[f"elbow_{s}"], axis=1)
        assert np.ptp(long) < .1, long
assert both["off"].max() < .1 and alone["off"].max() > 1
print("one arm alone", {n: round(float(v), 1) for n, (v, _) in a.items()}, "\nboth", {n: round(float(v), 1) for n, (v, _) in b.items()})

# the same guard with the second hand the other way up on the haft: a change of grip. Only rolled round it, it is none
from hak.body import about                                     # noqa: E402

good = g.A
g.A = good.copy()
g.A[0, g.part("hand_l")] = about(g.props["sword"]["R"][0][:, 1], 170) @ good[0, g.part("hand_l")]
assert blends.regrip(c, g, "sword", 45) < 60
g.A = good.copy()
g.A[0, g.part("hand_l")] = about(g.props["sword"]["R"][0][:, 0], 178) @ g.A[0, g.part("hand_l")]
g.save(sys.argv[3])
assert blends.regrip(c, Clip.load(sys.argv[2]), "sword", 45) < 60 and blends.regrip(c, g, "sword", 45) > 90
free = blends.way_back(c, g, "sword", 45, let_go=True)
assert wrong(blends.worst(blends.way_back(c, g, "sword", 45))) and not wrong(blends.worst(free)), blends.worst(free)

# the second arm kept from opening: the leading hand brings the handle nearer, its direction as blended
g.A = good
near = blends.way_back(c, g, "sword", 45, nearer=155)
ends = max(near["bend_l"][0], near["bend_l"][-1])
assert not wrong(blends.worst(near)) and near["bend_l"].max() < max(155, ends) + 3, (blends.worst(near), near["bend_l"].max())
for s in "lr":
    assert np.linalg.norm(near[f"hand_{s}"][[0, -1]] - alone[f"hand_{s}"][[0, -1]], axis=1).max() < .1, s

# a hit marked where the weapon stands still gives numbers, not a warning
from hak import checks                                         # noqa: E402

still = Clip()
still.__dict__.update(c.__dict__)
still.A, still.at = (np.repeat(x[:1], len(c), axis=0) for x in (c.A, c.at))
still.props = {n: {**p, "at": np.repeat(p["at"][:1], len(c), axis=0), "R": np.repeat(p["R"][:1], len(c), axis=0)} for n, p in c.props.items()}
with np.errstate(all="raise"):
    rows = checks.blows(still)
assert rows and all(np.isfinite(v) for _, row in rows for v in row.values()), rows

# a swing that hit nothing: stopped and faded, the blade comes back over the middle of the view; by a low pose it stays on its side. And a stopped tip is told from a drifting one
combo, side = Clip.load(sys.argv[4]), Clip()
k = round(1.12 * combo.fps)
side.__dict__.update(combo.__dict__)
side.A, side.at, side.down, side.events, side.fingers = combo.A[k:k + 1], combo.at[k:k + 1], {}, {}, {b: v[k:k + 1] for b, v in combo.fingers.items()}
side.props = {n: {**p, "at": p["at"][k:k + 1], "R": p["R"][k:k + 1]} for n, p in combo.props.items()}
side.save(sys.argv[5])
end = round(1.65 * combo.fps)
plain, low = (blends.home(combo, side, "sword", end, **how) for how in ({}, dict(blends.HOME, low=.86)))
assert plain[0] < 15 and low[0] > 30 and low[1] > 100 and low[2] > 10, (plain, low)
held = Clip()
held.__dict__.update(combo.__dict__)
stop = np.minimum(np.arange(len(combo)), end)
held.A, held.at = combo.A[stop], combo.at[stop]
held.props = {n: {**p, "at": p["at"][stop], "R": p["R"][stop]} for n, p in combo.props.items()}
assert blends.home(held, side, "sword", end + 20)[2] < 1
on, by, w = blends.course(54, .9, **blends.HOME)
assert on[0] == w[0] == 0 and .099 < on[-1] < .1 and w[-1] == 1 and not by.any() and w[6] < 6 / 54 / 2, "drifts, then goes home late"
print("home, plain and by a low pose", [round(x) for x in plain], [round(x) for x in low])

# a new cut out of the hang has the arms to itself before it can hit, however fast it is played and whenever it was pressed
opens = combo.events["window 1 opens"]
for late in (1.6, 1.8, 2.0):
    f = round(late * combo.fps)
    ready = blends.hand_over(combo, f, combo, opens, "sword", opens * .8)
    assert max(x for x, _ in ready.values()) < .01, ready
    fixed = blends.hand_over(combo, f, combo, opens, "sword", opens * .8, scales=False)
    soft = blends.hand_over(combo, f, combo, opens, "sword", opens * 1.5)
    assert fixed[1.][0] < .01 and fixed[2.][0] > 10 and soft[1.][0] > 10, (fixed, soft)
print("out of the hang, cm off as the window opens: ready", ready, "a time that does not shrink", fixed)
