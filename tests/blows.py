"""Every fault people named in a blow, put into a good clip: its check must speak up, and stay quiet on the good one. And the defaults that keep a first try from having them.

    python blows.py rig.json combo.npz heavy.npz"""
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hak import checks                                         # noqa: E402
from hak.arms import elbow_side                                # noqa: E402
from hak.body import Rig                                       # noqa: E402
from hak.clip import Clip                                      # noqa: E402
from hak.curves import RATE, carry_on, clock, key              # noqa: E402
from hak.flow import REST, Arm, Goal, _Side, beyond            # noqa: E402
from hak.gait import Plant, Stand                              # noqa: E402
from hak.performance import Performance                        # noqa: E402
from hak.search import follow, hand_way                        # noqa: E402

rig, combo, heavy = Rig(sys.argv[1]), Clip.load(sys.argv[2]), Clip.load(sys.argv[3])
here = Path(__file__).resolve().parent


def frames(c, i):
    """The clip with its frames in another order: played slower, stopped, held."""
    c, i = copy.deepcopy(c), np.asarray(i)
    c.A, c.at, c.fingers = c.A[i], c.at[i], {b: v[i] for b, v in c.fingers.items()}
    c.props = {n: {**p, "at": p["at"][i], "R": p["R"][i]} for n, p in c.props.items()}
    c.down = {f: v[i] for f, v in c.down.items()}
    return c


# a hold in which nothing moves at all
a, b = (round(s * heavy.fps) for s in (1.50, 1.90))
still = frames(heavy, [min(max(i, 0), len(heavy) - 1) if not a < i < b else a for i in range(len(heavy))])
assert checks.frozen(still) and not checks.frozen(heavy) and not checks.frozen(combo), "frozen"

# the weapon stops and starts again and again between two hits: the same frames, played in jerks
A, B = combo.events["hit 1"] * combo.fps, combo.events["hit 2"] * combo.fps
i = np.arange(len(combo), dtype=float)
on = (i > A + 4) & (i < B - 6)
i[on] += 3.2 * np.sin(2 * np.pi * (i[on] - A - 4) / (B - A - 10) * 4)
assert checks.restarts(frames(combo, i.round().astype(int))) and not checks.restarts(combo), "restarts"

# a blow that stops in the hit
dead = frames(combo, [i if i <= A + 1 else max(round(A + 1), i - 9) for i in range(len(combo))])
kept = lambda c: min(min(r["at the hit still, % of its peak"] / 75, r["of what its peak would do, %"] / 24) for _, r in checks.blows(c) if "of what its peak would do, %" in r)
assert kept(dead) < 1 < min(kept(heavy), kept(combo)), "stops in the hit"

# after a hit the weapon is pushed on again: no single frame jumps, and people still see a pop
i = np.arange(len(combo), dtype=float)
on = (i > A + 4) & (i < A + 13)
i[on] += 2.6 * np.sin(2 * np.pi * (i[on] - A - 4) / 9)
assert checks.hops(frames(combo, i.round().astype(int))) and not checks.hops(combo) and not checks.hops(heavy), "hops"

# after a chop the blade swings out to the side: "doesn't make any sense at all"
wide = copy.deepcopy(heavy)
name = next(iter(wide.props))
turn = np.radians(55) * np.clip((np.arange(len(wide)) / wide.fps - wide.events["hit 1"]) / .2, 0, 1)
wide.props[name]["R"] = np.array([[[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]] @ R for a, R in zip(turn, wide.props[name]["R"])])
assert checks.strays(wide) and not checks.strays(heavy) and not checks.strays(combo), "strays"

# the weapon runs out smoothly, the arm behind it does not: "the right wrist still pops on the follow through"
arm = copy.deepcopy(combo)
late = np.radians(25) * key(np.arange(len(arm)) / arm.fps - arm.events["hit 1"], .01, (0, 0), (.18, 0), (.32, 1), (.6, 1))
for part, much in (("upperarm_r", 1), ("forearm_r", 1.4)):
    j = arm.parts.index(part)
    arm.A[:, j] = np.array([[[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]] @ R for a, R in zip(late * much, arm.A[:, j])])
popped = lambda c: [r for r in checks.run_outs(c) if min(r[2].values()) > .5]
assert popped(arm) and not popped(combo) and not popped(heavy), "run_outs"
assert all(r[3] < 3 for r in checks.run_outs(heavy)) and len(checks.run_outs(heavy)) == 2, "both fists stay on the handle"

# a hand that jumps for a frame: a fault, unless something strikes him there
jump = copy.deepcopy(combo)
k = round(2.4 * jump.fps)
jump.at[k:, jump.parts.index("hand_l")] += 4
seen = lambda **how: [x for x in checks.pops(jump, **how) if x[0] == "left hand"]
assert seen() and not seen(hit=[(.1, .2), (2.3, 2.5)]) and seen(hit=[(.1, .2)]), "pops and the times of blows"

# played twice as fast: half the frames, twice the speed, the same poses at both ends
fast, tip = combo.played(2), next(n for n in checks.tips(combo) if n.endswith(" tip"))
assert abs(len(fast) - len(combo) / 2) <= 1 and abs(checks.motion(fast)[tip]["metres"] / checks.motion(combo)[tip]["metres"] - 2) < .15, "played"
assert abs(fast.at[-1] - combo.at[-1]).max() < 1e-6 and abs(np.linalg.det(fast.A) - 1).max() < 1e-6, "played keeps the ends, and turns stay turns"
# the next clip begins where this one ends, or it jumps
rest = copy.deepcopy(combo)
rest.at, rest.A, rest.props = rest.at[-1:], rest.A[-1:], {n: {**p, "at": p["at"][-1:], "R": p["R"][-1:]} for n, p in rest.props.items()}
assert max(checks.seam(combo, rest)) < .1 and checks.seam(heavy, rest)[0] > 5, "seam to the next clip"
rest.props[next(iter(rest.props))]["at"] += 4
assert checks.seam(combo, rest)[0] > 4, "a weapon that lies elsewhere counts"

# only the first second was to change: what lies after it is told apart, also when the clip got longer
part = frames(combo, [0] * 5 + list(range(len(combo))))
part.at[:40, part.parts.index("hand_l")] += 3
assert max(checks.changed(part, combo, 1.)[:2]) < .1 and checks.changed(part, combo, .3)[0] > 2.9, "the part before the join may differ"
part.at[90:95, part.parts.index("hand_l")] += [.5, 0, 0]
cm, _, s, what = checks.changed(part, combo, 1.)
assert .4 < cm < .6 and what == "hand_l" and 1.49 < s < 1.59, (cm, s, what)
part = copy.deepcopy(combo)
bone = next(iter(part.fingers))
part.fingers[bone] = np.roll(part.fingers[bone], 1, axis=-1)
assert checks.changed(part, combo, 1.)[1] > 1, "fingers count"

# a level cut that wobbles on the player's screen
bent = copy.deepcopy(combo)
name = next(iter(bent.props))
bent.props[name]["at"] = bent.props[name]["at"] + np.outer(9 * np.sin(np.arange(len(bent)) * 1.5), [0, 1, 0])
off = lambda c: max(o for n, _, o, turns in checks.on_screen(c) if turns > 1 or c is combo)
assert off(bent) > 2 * off(combo), "wiggles"

# an approved clip sets how far a wrist may go: itself passes, the same blow driven further does not
wild = Clip.load(here / "inward_elbow.npz")
most = checks.furthest(wild)
assert not any(h for h, _ in checks.joint_report(wild, like=most)), "like"
assert len(checks.joint_report(wild, like={k: 0 for k in most})) == len(checks.joint_report(wild)), "a tame clip to compare with changes nothing"

# ---- the defaults
t = clock(-.4, 1.2)
feet = Stand(rig, [Plant("l", -9, 11, 12, 10), Plant("r", -9, -13, -20, -34)], ((-.4, .5), (1.2, .5)), t)
make = lambda: Performance(rig, t, feet, (0, 0, 0), rig.sole + 73, (0, 4, 0), (0, 0, 0))
sides = []
for how in ({}, {"out": 0}):                                   # a fist before the breastbone, where the elbow folds in
    p = make()
    p.arms({"r": Arm(spots=[Goal(0, p.from_chest((0, 0, 40)), 6)], ways=[Goal("bar", p.turned("chest", (-.5, .8, .2)), 6)], bar=(.36, .93, 0), **how)}, say=False)
    at = lambda b: np.array([q.at[b] for q in p.poses])
    C = np.array([q.R[rig.chest] for q in p.poses])
    inside = lambda v: np.einsum("nji,nj->ni", C, v) * [-1, 1, 1]
    sides.append(float(np.min(elbow_side(inside(at("forearm_r") - at("upperarm_r")), inside(at("hand_r") - at("upperarm_r"))))))
print("elbow's side with the default and without:", [round(x) for x in sides])
assert sides[0] > sides[1] + 6, "the default opens the elbow"
p.held("sword", "r")
c = p.clip(fps=60, start=0, end=1)
assert not checks.open_hands(c, rig) and not checks.empty_grips(c, rig), "a hand that holds something closes round it by itself"
off_ = make()
off_ = off_.arms({"r": Arm(spots=[Goal((0, 0, 0), off_.from_chest((-10, -5, 80)), 3)])}, say=False)
assert off_["beyond"] and off_["beyond"][0][3] > 15, "a goal out of reach is named"
edge = make()                                                  # two centimetres more than the arm: the collar bone may add them for a moment, not for a second
wrist = np.array([q.at_point(rig.chest, rig.pivot["upperarm_r"]) for q in edge.poses]) + [0, 0, rig.upper + rig.fore + 2]
named = [beyond(edge.poses, {"r": Arm(spots=[Goal((0, 0, 0), wrist, 3. * (abs(t - .5) < half))])}, t) for half in (.4, .1)]
assert len(named[0]) == 1 and abs(named[0][0][3] - 2) < .5 and not named[1], named
low = make()
low = low.arms({"r": Arm(spots=[Goal(0, low.from_chest((-2, -45, 40)), 2)], ways=[Goal("bar", (0, -.95, .3), .6)], bar=(.42, .91, 0), rod=((-20, 96, 3),))}, say=False)
assert low["aside"] and low["aside"][0][3] > 30, "a weapon asked through the floor goes elsewhere, and that is said"

# from a hit into the next wind-up: one run that only gets slower
at, way = np.tile([0., 100, 60], (len(t), 1)) + np.outer(t, [0, -300, 0]), key(t, .02, (0, 0, .5, .8), (.1, .4, -.7, .5), (1, .6, .3, -.7))
way /= np.linalg.norm(way, axis=1, keepdims=True)
ran = carry_on(t, at, way, .05, .9, [(20, 80, 50, .8, -.5, .2), (30, 85, 20, .7, .1, -.7)])
v = np.linalg.norm(np.diff(ran[0] + 60 * ran[1], axis=0), axis=1)[(t[1:] > .16) & (t[1:] < .88)] * RATE / 100
assert v[0] > 3 * v[-1] and (v - np.minimum.accumulate(v)).max() < 1, "carry_on only gets slower"
try:
    carry_on(t, at, way, .05, .2, [(90, 80, 50, .8, -.5, .2)])
    raise SystemExit("a way too long for the time must be refused")
except ValueError as e:
    assert "must be" in str(e)

# an arm known by elbow, wrist and hand, back into the solver's ten numbers
rng = np.random.default_rng(1)
for s in "lr":
    side = _Side(s, p.poses, Arm(bar=(.36, .93, 0)))
    n = len(p.poses)
    th = np.tile(REST, (n, 1))
    th[:, :3] += np.cumsum(rng.normal(0, .04, (n, 3)), 0)
    th[:, 3], th[:, 4:7], th[:, 7:] = 1.2, rng.uniform(-.5, .5, (n, 3)), 0
    k = side.chain(th)
    k2 = side.chain(side.back(k["E"], k["W"], k["H"]))
    assert max(abs(k[q] - k2[q]).max() for q in ("E", "W", "H")) < 1e-5, "back"
# the searched arm is the one the solver then finds: same wrist, elbow and palm
way = hand_way(rig, "r", ((-17, -24, 30), (.15, .85, .5), None), ((-22, 24, -13), (.45, -.88, -.08), None), bar=(.36, .93, 0), rod=(-3, 3, 2), rounds=700)
assert not way.over, way.over
q = make()
run = key(t, .04, (0, 0), (.8, 1))
q.arms({"r": follow(q, "r", [(way, run, -9)], 4)}, say=False)
C, mid = np.array([x.R[rig.chest] for x in q.poses]), q.from_chest((0, 0, 0))
place = lambda b: np.einsum("nji,nj->ni", C, np.array([x.at[b] for x in q.poses]) - mid)
want = lambda v: np.stack([np.interp(run, np.linspace(0, 1, len(v)), c) for c in v.reshape(len(v), -1).T], 1)
far = [np.linalg.norm(place(b) - want(v), axis=1).max() for b, v in (("hand_r", way.wrist), ("forearm_r", way.elbow))]
palm = np.einsum("ni,ni->n", np.einsum("nji,nj->ni", C, np.array([x.own("r")[:, 2] for x in q.poses])), want(way.hand[..., 2]))
print(f"search and solver: wrist {far[0]:.1f} cm, elbow {far[1]:.1f} cm, palm {np.degrees(np.arccos(np.clip(palm.min(), -1, 1))):.0f} degrees apart at most")
assert max(far) < 4 and palm.min() > .97, "the searched arm is the solved arm"
print("all of them seen, and quiet on the good clips")
