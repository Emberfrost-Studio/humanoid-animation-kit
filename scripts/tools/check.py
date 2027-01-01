"""Prints everything hak/checks.py can say about clips, and fails (exit code 1) when something is beyond a real body.

    python check.py clip.npz [more.npz] [--rig rig.json] [--walk] [--hit .55-.70] [--every] [--partner other.npz] [--like approved.npz] [--eye .02,.07] [--upper] [--speed 1.5] [--ends idle.npz] [--same old.npz --since 1.2] [--aimed] [--as swipe|reaction|limp|death|calm] [--turn 90,.63] [--back idle.npz [--back-at 1.2,2.4-2.9] [--back-seconds .9] [--meet | --let-go | --nearer 155] [--home [--low 2.5]]]
Any Python 3.10+ with numpy; Blender brings one: <blender>/<version>/python/bin/python. --hit: a time in which he is thrown about, or several (1.0-1.2,2.8-4); joints may be whipped faster then, and points may jump.
--partner: a second person in the same space: how near the two bodies come (under 0 they are inside each other).
--like: a clip people approved: joints fail only where they go further than it does. For a game's blows, whose wrists may do more than real ones.
--eye: a game's camera, ahead,up in metres from the head bone: how straight each blow runs across the player's screen.
--upper: the clip owns only chest and arms, legs and hips come from the game: they are not judged.
--as: what the clip is meant to be, when that is something no clip shows by itself: a swipe rakes across and is no jab, a reaction keeps a crooked creature crooked, a limp is uneven, a dead man lies and is still, a calm stand does not hold its hands ready to fight.
--turn: the game turns him on the spot by so many degrees (+ is to his left) in so many seconds while the clip plays: judged as it is seen in the world, where a planted foot stands still.
--raise r: a gesture whose right hand sinks and rises, like a spell: how far, how fast, and whether the player sees it. Give --speed for the shortest length it is ever played at.
--speed: how many times faster the game plays it. Frames, speeds, times and --hit are then the player's.
--aimed: a walk for a game that holds chest and head to where the player aims. Then a chest that never turns is no fault, and hips turned far under it are named as known. Without it the upper body is free, and must live.
--ends: the clip that follows, an idle after a draw: the last pose must be its first.
--same, --since: the clip this one was made from, and the second from which on nothing was to change (both counted back from their ends, in the file's own time): fails over .1 cm or half a degree.
--back: for a weapon in both hands: the idle the game blends to when the swing ends or is stopped. That way is no clip, so nothing else here sees it. --back-at: the seconds, or stretches, where it may end (chain points, a block, a wall); without it the last frame.
--back-seconds: how long the game blends. --meet: the game lets both hands go to the handle (blends.way_back), not the second one alone. --let-go: the game takes the second hand off the handle for this blend. --nearer: the game never lets the second arm open past so many degrees; the leading hand brings the handle nearer. --home: the swing drifts on and goes home late (blends.HOME) instead of a stopped pose faded evenly; --low: by the pose at that second first. With --eye the way back is also judged as a swing that hit nothing: not for one a wall or a block stopped, which bounces. --lead: the hand the weapon is fastened to, if it is not the clip's."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hak import blends, checks, human                                  # noqa: E402
from hak.body import Rig                                       # noqa: E402
from hak.clip import Clip                                      # noqa: E402

THICK = {"thigh": 7.5, "calf": 5., "upperarm": 4.5, "forearm": 3.8}


def capsules(c):
    top = (c.place("upperarm_l") + c.place("upperarm_r")) / 2
    out = {"trunk": (c.place("pelvis"), top, 11.), "head": (c.place("head"), c.place("head") + c.axes("head")[..., 1] * 12, 9.)}
    for a, b in (("thigh", "calf"), ("calf", "foot"), ("upperarm", "forearm"), ("forearm", "hand")):
        for s in "lr":
            out[f"{a}_{s}"] = (c.place(f"{a}_{s}"), c.place(f"{b}_{s}"), THICK[a])
    return out


def gap(a, b):
    """The distance of two capsules, a frame each."""
    u = np.linspace(0, 1, 9)[None, :, None]
    p, q = a[0][:, None] * (1 - u) + a[1][:, None] * u, b[0][:, None] * (1 - u) + b[1][:, None] * u
    return np.linalg.norm(p[:, :, None] - q[:, None], axis=-1).min((1, 2)) - a[2] - b[2]


def own_limbs(c):
    """[(cm, limb, limb, second)]: where his own arms pass through his own legs, belly or each other. Only parts that do not touch at a joint; a hand laid on a thigh may be 2 cm in."""
    P, out = capsules(c), []
    pairs = [(f"{a}_{s}", b) for a in ("forearm",) for s in "lr" for b in ("trunk", "head", "thigh_l", "thigh_r", "calf_l", "calf_r")] + [("forearm_l", "forearm_r"), ("calf_l", "calf_r"), ("upperarm_l", "forearm_r"), ("upperarm_r", "forearm_l")]
    for a, b in pairs:
        g = gap(P[a], P[b])
        i = int(np.argmin(g))
        out.append((float(g[i]), a, b, i / c.fps))
    return sorted(out)


def hangs(c, most=4.):
    """[(limb, cm over the floor, cm from the rest of him)] on the last frame: forearms and shins that nothing holds up. A dead limb lies on the floor or on him."""
    end = {n: tuple(x[-1:] if hasattr(x, "__len__") else x for x in a) for n, a in capsules(c).items()}
    own = lambda n: n.replace("forearm", "upperarm").replace("calf", "thigh")
    rows = [(n, float(min(a[0][0, 1], a[1][0, 1]) - a[2]), float(min(gap(a, b)[0] for m, b in end.items() if m not in (n, own(n))))) for n, a in end.items() if n != own(n)]
    return [r for r in rows if min(r[1:]) > most]


def ways_back(c, rig, args):
    """Prints how the arms get from the swing to the idle in the game; the number of things that are wrong."""
    idle, bad = Clip.load(args.back), 0
    how = {**(blends.HOME if args.home else {}), **({} if args.low is None else {"low": args.low})}
    how.update(lead=args.lead, meet=args.meet, let_go=args.let_go, nearer=args.nearer)
    two = [n for n in c.props if n in idle.props and checks.long(c.props[n])]
    one = bool(rig) and not checks.both_hold(idle, rig)[0]
    if one:
        print("  the way back to idle: the idle does not hold the handle in both hands, so no second hand is put back: its arm is not checked")
        how["let_go"] = True
        if not args.eye:
            return 0
    for n in two:
        for part in (args.back_at or f"{(len(c) - 1) / c.fps}").split(","):
            a, b = (float(x) for x in (part.split("-") * 2)[:2]) if "-" in part else (float(part),) * 2
            i, j = (int(np.clip(round(x * c.fps), 0, len(c) - 1)) for x in (a, b))
            all_ = [(f, blends.worst(blends.way_back(c, idle, n, f, args.back_seconds, **how))) for f in range(i, j + 1)]
            if one:
                print(f"  the way back to idle with the {n}, held in one hand, stopped at {part} s:")
            else:
                print(f"  the way back to idle with the {n}, stopped at {part} s ({'the second hand lets go and takes hold again' if args.let_go else 'both hands meet' if args.meet else f'the second arm opens to {args.nearer:.0f} deg at most, the handle comes nearer' if args.nearer else 'the second hand alone is put back'}; its place on the handle differs by {max(blends.slides(c, idle, n, f, args.lead) for f in (i, j)):.0f} cm):")
            over, turned = 0, max(blends.regrip(c, idle, n, f, args.lead) for f in (i, j))
            if turned > 90 and not one:
                print(f"    a change of grip: the handle tips over by {turned:.0f} deg in the second hand" + ("" if args.let_go else ". It cannot slide there: let it go for this blend (--let-go shows it)"))
            for what in () if one else all_[0][1]:
                f, (v, most) = max(((f, w[what]) for f, w in all_), key=lambda x: x[1][0] - (x[1][1] or 0))
                wrong = bool(most is not None and v > most)
                over += wrong
                print(f"    {'!! ' * wrong}{what}: {v:.1f}" + (f" (at most {most:.0f})" if most else "") + (f", stopped at {f / c.fps:.2f} s" if j > i else ""))
            if over:
                print("    the arm snaps on the way" + ("" if args.meet or args.let_go or args.nearer or turned > 90 else ": one arm cannot follow the handle. Bring the handle nearer (--nearer 155 shows it), let both hands meet (--meet), or bring the two poses' hands nearer to each other on the handle"))
            bad += over
            if args.eye:
                rows = [(blends.home(c, idle, n, f, args.back_seconds, eye=tuple(float(x) for x in args.eye.split(",")), **how), f) for f in range(i, j + 1)]
                (near, rest, _), f = min(rows, key=lambda x: x[0][0])
                (_, _, slow), g = min(rows, key=lambda x: x[0][2])
                middle, stops = rest > 30 and near < 30, slow < 10
                print(f"    {'!! ' * middle}as the player sees it, the blade comes within {near:.0f} deg of the middle of the view on its way home (30 at least; {rest:.0f} in the idle), stopped at {f / c.fps:.2f} s"
                      + (": let it go home on the side it ended on, by a low pose there first (--low)" if middle else ""))
                print(f"    {'!! ' * stops}slowest before the way home: {slow:.0f} cm/s (10 at least), stopped at {g / c.fps:.2f} s" + (": a dead stop. Let the swing drift on, slower and slower (--home)" if stops else ""))
                bad += middle + stops
    return bad


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("clips", nargs="+"), ap.add_argument("--same"), ap.add_argument("--as", dest="meant", choices=("swipe", "reaction", "limp", "death", "calm")), ap.add_argument("--turn"), ap.add_argument("--raise", dest="raised", choices="lr"), ap.add_argument("--since", type=float, default=0.), ap.add_argument("--back"), ap.add_argument("--back-at"), ap.add_argument("--back-seconds", type=float, default=.9), ap.add_argument("--meet", action="store_true"), ap.add_argument("--let-go", action="store_true"), ap.add_argument("--nearer", type=float), ap.add_argument("--home", action="store_true"), ap.add_argument("--low", type=float), ap.add_argument("--lead", choices="lr"), ap.add_argument("--rig"), ap.add_argument("--walk", action="store_true"), ap.add_argument("--hit"), ap.add_argument("--every", action="store_true"), ap.add_argument("--partner"), ap.add_argument("--like"), ap.add_argument("--eye"), ap.add_argument("--upper", action="store_true"), ap.add_argument("--aimed", action="store_true"), ap.add_argument("--speed", type=float, default=1.), ap.add_argument("--ends")
    args = ap.parse_args()
    rig, bad, explain = Rig(args.rig) if args.rig else None, 0, []
    like = checks.furthest(Clip.load(args.like)) if args.like else None
    for path in args.clips:
        c = Clip.load(path).played(args.speed)
        if args.turn:
            by, over = (float(x) for x in args.turn.split(","))
            c = c.turned(by, 0, over)
        hit = [tuple(float(x) for x in r.split("-")) for r in args.hit.split(",")] if args.hit else None
        aim = args.aimed and checks.aimed(c) > 40                          # known, not passed: an approved clip does not raise this limit
        rows = checks.joint_report(c, hit, args.every, {k: v for k, v in like.items() if k != "back, turned"} if aim and like else like)
        legs = ("hip", "knee", "ankle", "left foot", "right foot") if args.upper else ()
        rows = [x for x in rows if not legs or not x[1].startswith(legs)]
        hard = sum(h for h, _ in rows)
        bad += hard
        print(f"\n{path}: {len(c)} frames at {c.fps:g}, {(len(c) - 1) / c.fps:.2f} s, events {c.events or 'none'}")
        print(f"  joints: {hard or 'nothing'} beyond a real body, {len(rows) - hard} only with strain")
        known = sum(h and aim and x.startswith("back, turned") for h, x in rows)
        for h, x in rows:
            print(("   !! " if h else "    ~ ") + x)
            if h and aim and x.startswith("back, turned"):
                print("      known, not passed: the chest is held to the aim while the hips turn where he walks" + (f"; the clip to compare has {like['back, turned']:.0f}" if like and "back, turned" in like else "") + ". More than a body can; look whether it shows")
        print("  the fastest points (cm a frame) and their hardest change of speed between two frames:")
        for n, m in checks.motion(c).items():
            print(f"    {n:<14}{m['fastest']:6.1f} at {m['when']:.2f} s ({m['metres']:.1f} m/s)   change {m['jump']:5.1f} at {m['jumps_at']:.2f} s")
        pops = [x for x in checks.pops(c, hit) if not legs or not x[0].startswith(legs)]
        print("  pops: " + (", ".join(f"{n} {t:.2f} s ({v:.1f} cm)" for n, t, v in pops) or "none"))
        blows = [s for n, s in c.events.items() if n.startswith("hit")]
        jumps = [x for x in pops if "foot" not in x[0] and not any(abs(x[1] - s) < .1 for s in blows)]        # a foot may be flung in a step, and a blow may jolt
        bad += len(jumps)
        if jumps:
            print("  !! " + ", ".join(f"the {n} jumps at {t:.2f} s" for n, t, _ in jumps) + ": start earlier and arrive softer. If something strikes him there, say so with --hit")
        explain += [f"{len(pops) - len(jumps)} pops"] if len(pops) > len(jumps) else []
        caught = [x for x in checks.hitches(c, hit) if x[0] not in legs]
        turned = checks.snaps(c, hit)
        bad += len(turned)
        if turned:
            print("  !! an elbow jumps while the hand goes on: " + ", ".join(f"{dict(l='left', r='right')[s]} {t:.2f} s ({v:.0f} deg in one frame)" for s, t, v in turned) + ". The arm went from one way of solving to another, or was nearly straight, where the elbow has no side")
        print("  joints that stutter: " + (", ".join(f"{dict(l='left', r='right')[s]} {j} {t:.2f} s ({v:.0f} deg/s lost and got back)" for j, s, t, v in caught[:8]) or "none"))
        if args.walk:                                              # nothing hits him in a walk: his knees have no excuse
            bad += sum(j == "knee" for j, *_ in caught)
        elif any(v > 60 for *_, v in caught):
            explain.append(f"{sum(v > 60 for *_, v in caught)} times a joint stutters")
        for s, a, b, ahead in checks.pulled_shoulders(c):
            bad += 1
            print(f"  !! the {dict(l='left', r='right')[s]} shoulder is held {ahead:.0f} deg ahead, {a:.2f}-{b:.2f} s: it is pulled out of its sleeve to make the arm longer. Lean and turn the chest into the reach, or bring the goal nearer, until the elbow stays bent")
        odd = checks.odd_elbows(c)
        print("  elbows held in an odd place: " + (", ".join(f"{dict(l='left', r='right')[s]} {'out' if v > 0 else 'in'} {abs(v):.0f} deg {a:.2f}-{b:.2f} s" for s, a, b, v in odd) or "none"))
        explain += [f"{len(odd)} times an elbow held in an odd place"] if odd else []
        sides = checks.inward_elbows(c)
        print("  elbows' side (0 hangs, 45 to 110 is open to its own side, under -10 or over 155 is wrong): " + ", ".join(
            f"{dict(l='left', r='right')[s]} {a:.0f} to {b:.0f}" + (" WRONG at " + ", ".join(f"{x:.2f}-{y:.2f}" for x, y in when) if when else "") for s, (a, b, when) in sides.items()))
        wrong = [when for *_, when in sides.values() if when]
        held = checks.both_hold(c, rig) if rig else np.zeros(len(c), bool)
        if sum(held[round(x * c.fps):round(y * c.fps) + 1].any() for when in wrong for x, y in when):      # a free arm may pass there for a moment; two hands on one handle may not
            bad += len(wrong)
        elif wrong:
            explain.append("an elbow points inward or straight up")
        if rig:
            loose = checks.open_hands(c, rig)
            print("  open hands on a handle: " + (", ".join(f"{dict(l='left', r='right')[s]} on the {n} {a:.2f}-{b:.2f} s" for s, n, a, b in loose) or "none"))
            bad += len(loose)
            empty = checks.empty_grips(c, rig)
            print("  handles in the hand: " + ("; ".join(f"the {n} {what}, {dict(l='left', r='right')[s]} {a:.2f}-{b:.2f} s" for s, n, what, a, b in empty) or "ok"))
            bad += len(empty)
        for s, f in ({} if args.upper else checks.feet(c, rig, hit)).items():
            print(f"  {dict(l='left', r='right')[s]} foot: planted {f['planted']:.0%} of the time, creeps {f['slide']:.2f} cm while flat" + (f", goes {f['sink']:.2f} cm under the floor" if rig else ""))
            bad += f["slide"] > 1 or f["sink"] > 1
        for n, row in checks.blows(c):
            if row["peak against wind-up"] < 4 or max(abs(row[k]) for k in ("weapon peaks, s after the hit", "hand peaks", "chest peaks")) > .11:
                explain.append(f"{n}: weak wind-up, or a peak far from the hit")
            if "of what its peak would do, %" in row and (row["of what its peak would do, %"] < 24 or row["at the hit still, % of its peak"] < 75):
                bad += 1
                explain.append(f"{n}: the weapon stops in the hit: let it go through its mark and stop within .15 s after it")
            if row.get("weapon turns past it in 0.2 s, deg", 0) > 110:                 # a combo turned down as weightless: 127 and 132. Every blow people liked: 43 to 96
                bad += 1
                explain.append(f"{n}: the blade whips on round as if it had struck nothing")
                print(f"  !! after {n} the weapon turns {row['weapon turns past it in 0.2 s, deg']:.0f} deg in .2 s: it has no weight. Let it bite: a third of its speed gone .05 s after the hit, and the run-out ends low in its own line, under 100 deg on")
            print(f"  {n}: " + ", ".join(f"{k} {v:.2f}" if abs(v) < 1 else f"{k} {v:.1f}" for k, v in row.items()))
        for n, s in checks.cut_seconds(c):
            print(f"  {n}: {s:.2f} s from half speed to the hit")
            if s > .15:
                explain.append(f"{n}: a slow cut ({s:.2f} s from half speed to the hit; .08 to .1 reads as fast)")
        for part, s, at, deg in checks.jerks_home(c):
            bad += 1
            print(f"  !! the {dict(l='left', r='right')[s]} {part} bursts and brakes at {at:.2f} s on the way back ({deg:.0f} deg/s up and down again): the elbow pops. Let the arm go home in one move: Performance.glide")
        for a, b, rests in checks.restarts(c):
            bad += 1
            what = checks.leader(c)
            explain.append(f"the {what} stops and starts between {a:.2f} and {b:.2f} s")
            print(f"  the {what} slows down and is pushed on again at " + ", ".join(f"{s:.2f} s ({v:.1f} m/s)" for s, v in rests) + ": a wind-up is one move into one hang. After a blow, one rest where the blow has run out and one hang before the next are enough, half a second or more apart")
        for n, s, deg in checks.strays(c):
            bad += 1
            print(f"  !! after {n} the weapon swings {deg:.0f} deg out of its own stroke by {s:.2f} s: a cut runs out the way it came. Look for a goal it cannot reach (through the floor, past the wrist)")
        for n, s, low, high in checks.hops(c):
            bad += 1
            print(f"  !! the weapon hops in the run-out of {n} at {s:.2f} s: {low:.1f} m/s, then {high:.1f} again. After a hit it may only get slower")
        for n, s, again, fast, turned, straight, back in checks.run_outs(c):
            side = dict(l="left", r="right")[s]
            print(f"  {side} arm after {n}, deg a frame at 60: gains speed again " + ", ".join(f"{k} {v:.1f}" for k, v in again.items()) + f"; the fist turns {turned:.0f} deg round the handle, at most {fast:.1f} a frame")
            if min(again.values()) > .5:
                bad += 1
                print(f"  !! the {side} arm pops in the run-out of {n}: wrist, forearm and upper arm are all pushed on again. Fold the arm in one go from its bend at the hit, keep the elbow on one course, spread the fist's turn from the wind-up on")
            if fast > 3:
                explain.append(f"the {side} fist turns fast round the handle after {n}")
            if straight > 10 and back > 20:
                explain.append(f"the {side} arm runs on until it is straight after {n} and folds back")
        stops = checks.frozen(c)
        if stops:
            bad += len(stops)
            print("  !! everything stands still at " + ", ".join(f"{a:.2f}-{b:.2f} s" for a, b in stops) + ": one pose repeated. Let the weapon sink on ever slower, and stop and start arms, chest and weapon one after the other")
        else:
            slow = checks.frozen(c, 5, .3)
            explain += ["nearly still at " + ", ".join(f"{a:.2f}-{b:.2f} s" for a, b in slow) + ": a hold needs something that lives in it"] if slow else []
        for n, v, least, most, unit in checks.meant(c, args.meant) if args.meant else []:
            wrong = bool(least is not None and v < least or most is not None and v > most)
            bad += wrong
            print(f"  {'!! ' * wrong}as a {args.meant}: {n}: {v:.1f} {unit} (at {f'least {least}' if most is None else f'most {most}'})")
        if args.meant == "death":
            for n, floor, rest in hangs(c):
                bad += 1
                print(f"  !! as a death: {n} hangs in the air, {floor:.0f} cm over the floor and {rest:.0f} from the rest of him")
        if args.raised:
            drop, rise, hidden = checks.gathers(c, args.raised, *([[float(x) for x in args.eye.split(",")]] if args.eye else []))
            print(f"  the gathering hand: drops {drop:.0f} cm, rises at most {rise:.1f} m/s, out of the player's view {hidden:.2f} s")
            if drop > 18 or rise > 2 or hidden > .1:
                explain.append("the hand sinks too far, shoots up or leaves the view (picked for a spell: 12 cm, 1 m/s, never out of view; turned down: 25 cm, 2.8 m/s)")
        for n, tilt, off, turns in checks.on_screen(c, *eye) if (eye := [float(x) for x in args.eye.split(",")] if args.eye else None) else []:
            print(f"  {n} as the player sees it: {tilt:.0f} deg against level, leaves a straight line by {off:.1f}% of half the picture's height, wiggles {turns} times")
            if turns > 1 and off > 2:
                explain.append(f"{n} wiggles on the screen")
        r = checks.rest_share(c)
        print(f"  hands slower than .5 m/s against the chest: left {r['l']:.0%}, right {r['r']:.0%} of the time")
        if c.loop:
            cm, deg = checks.seam(c)
            print(f"  loop: the last frame is {cm:.2f} cm and {deg:.2f} degrees from the first")
            bad += cm > .3 or deg > 1
        else:
            cm, deg = checks.seam(c, *(Clip.load(args.ends), ("thigh", "calf", "foot", "pelvis") if args.upper else ()) if args.ends else ())
            if args.ends:
                bad += cm > 2 or deg > 5
                print(f"  {'!! ' * (cm > 2 or deg > 5)}last pose against the start of {Path(args.ends).name}: {cm:.1f} cm, {deg:.0f} degrees at the worst place (over 2 cm or 5 degrees it jumps there)")
            else:
                print(f"  last pose against the first: {cm:.1f} cm, {deg:.0f} degrees at the worst joint (a clip that goes back to its guard: under 2 cm; one that ends elsewhere: give --ends)")
            still = np.linalg.norm(c.at[-1] - c.at[-2], axis=-1).max() * c.fps if len(c) > 1 else 0
            if still > 60:
                explain.append(f"something still moves at {still / 100:.1f} m/s on the last frame")
        if args.same:
            cm, deg, s, what = checks.changed(Clip.load(path), Clip.load(args.same), args.since)
            other = cm > .1 or deg > .5
            bad += other
            print(f"  {'!! ' * other}from {args.since:.2f} s on against {Path(args.same).name}: {cm:.2f} cm, {deg:.1f} degrees apart at most" + (f", worst {what} at {s:.2f} s: this part was to stay as it was" if other else ""))
        if args.back:
            bad += ways_back(c, rig, args)
        if args.walk or c.loop and np.linalg.norm((c.place("pelvis")[-1] - c.place("pelvis")[0])[[0, 2]]) > 30:      # a loop that travels is a walk or a run, said or not
            for n, v, most in checks.leg_swing(c):
                bad += v > most
                print(f"  {'!! ' * (v > most)}{n}: {v:.0f} (at most {most})" + (": the leg whips. A knee goes up once, no higher than the step needs, and stays up until the foot lands" if v > most else ""))
            found = human.steps(human.of_clip(c))
            if found and np.median([f["speed"] for f in found]) < 3.3:                                # legs a second; faster is a run, and a run swings its shin up behind
                for side, n in (("l", "left"), ("r", "right")):
                    mine = [f for f in found if f["side"] == side]
                    if mine:
                        v = float(np.median([human.detour(f) for f in mine]))
                        bad += v > 42
                        print(f"  {'!! ' * (v > 42)}{n} thigh swings {v:.0f} deg further than from lift-off to landing (people: under 30, at most 42)" + (": it kicks and comes back" if v > 42 else ""))
                        if 30 < v <= 42:
                            explain.append(f"{n} thigh overshoots its landing by a lot")
                for n, v, least, unit in checks.alive(c, args.aimed) + checks.loose(c) + checks.arms_along(c):
                    bad += v < least
                    print(f"  {'!! ' * (v < least)}{n}: {v:.1f} {unit} over a step (at least {least:.1f})" + (": too still, or too close" if v < least else ""))
                v, most = checks.head_sways(c)
                bad += v > most
                print(f"  {'!! ' * (v > most)}head goes from side to side: {v:.1f} cm (at most {most:.1f})" + (": it sways" if v > most else ""))
        if args.walk and found:
            flies = np.median([f["lifts"] for f in found]) < .5
            sets = {n: x for n, x in human.load().items() if (n == "jog") == flies}
            pace = float(np.median([f["speed"] for f in found]))
            if pace > 2.4:
                print(f"  ordinary ranges: none at {pace:.1f} legs a second (people run there); compared with the nearest instead")
            for side, n in (("l", "left"), ("r", "right")):
                mine = [f for f in found if f["side"] == side]
                if mine:
                    near = human.nearest(sets, mine)
                    out = [x for x in human.against(human.of_clip(c), sets[near]) if x[2] == side and "second" not in x[1]]
                    print(f"  {n} leg against '{near}': " + ("; ".join(f"{q} {v:.0f} where people have {e:.0f} ({a:.0f}-{b:.0f}% of the step)" for _, q, _, a, b, v, e in out if q in human.ANGLES)[:420] or "inside the ordinary ranges"))
        if args.walk:
            for n, v in checks.walk(c).items():
                print(f"    {n:<48}" + (f"{v[0]:.0f} to {v[1]:.0f}" if isinstance(v, tuple) else f"{v:.1f}"))
                if "toes leave" in n and v < 48:
                    explain.append(f"no push-off: {n} {v:.0f} (people: 55-65)")
            if c.loop:
                print("    left leg, each tenth of the cycle from its heel's landing; under it a usual easy walk")
                for n, two in checks.gait(c).items():
                    for name, row in zip((n, ""), two):
                        print(f"      {name:<16}" + "".join(f"{x:5.0f}" for x in row))
        deep = [x for x in own_limbs(c) if x[0] < -2.5]
        print("  his own limbs: " + (", ".join(f"{a} {-d:.1f} cm inside {b} at {t:.2f} s" for d, a, b, t in deep[:6]) or "clear of each other"))
        bad += sum(d < -6 for d, *_ in deep)
        if args.partner:
            o = Clip.load(args.partner).played(args.speed)
            n = min(len(c), len(o))
            A, B = capsules(c), capsules(o)
            near = sorted(((g := gap(tuple(x[:n] if hasattr(x, "__len__") else x for x in a), tuple(x[:n] if hasattr(x, "__len__") else x for x in b)))[(i := int(np.argmin(g)))], na, nb, i / c.fps) for na, a in A.items() for nb, b in B.items())
            for n, share, under in checks.seen_by(c, o):
                print(f"  {n} as the partner sees it: in his picture for {share:.0f}% of the last .25 s, {under:.0f} deg under his eyes at the hit" + (": out of it by then, whatever the path; the wind-up has to tell him" if under > 40 else ""))
                if share < 50:
                    explain.append(f"{n}: the one who is struck hardly sees it come")
            print("  nearest to the partner: " + ", ".join(f"{a} - {b} {d:.1f} cm at {t:.2f} s" for d, a, b, t in near[:6]))
    print(f"\n{'FAILED: ' + str(int(bad)) + ' hard findings' + (', of them known: the trunk turned by the aim' if known else '') if bad else 'passed: now look at it from several sides'}" + (". To explain or to mend first: " + "; ".join(explain) if explain else ""))
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
