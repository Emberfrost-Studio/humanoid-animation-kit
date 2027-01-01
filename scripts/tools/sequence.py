"""Plays several clips one after another as a game does, blends included, and says where two of them do not go together: a jolt, a joint that brakes and goes on, a planted foot that slides, a limb through the body. Fails (exit code 1) on any.

    python sequence.py idle.npz@0-1 walk.npz@0-2.4 swing.npz idle.npz@0-1 [--fade .2] [--fades .15,.1,.3] [--soft] [--freeze] [--in-place] [--over swing.npz@.3-1.6=2.0] [--rig rig.json] [--out whole.npz]
clip@from-to: seconds of the clip that play before the next one blends in. Without it a loop goes round twice and another clip plays until the next blend just fits before its end. A clip of one pose stands for as long as you say (1 s).
--fade: how long the game blends into each next clip; --fades: one for every join. The old clip runs on under the blend, --freeze: it stands still, as in a game that stops the action first.
--soft: the blend starts and stops gently; without it evenly, as engines do by themselves. When a join fails only without it, that is said.
--in-place: the clips play on the spot round one point (kneeling down, a cast, a block), so his hips go from place to place in the blend. Without it he is carried on by his hips' speed, right for clips that travel.
--over: a swing of the upper body laid over the sequence from that second on, while the legs go on. --over-fade in,out; --over-from: the lowest part it owns.
--out: the whole as one clip, to bake and look at. Look at it: a number finds the place, the eye judges it.
A second hand on a long handle is put back by the game after the blend; that is check.py --back, not this."""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check import own_limbs                                    # noqa: E402
from hak import checks, sequence                               # noqa: E402
from hak.body import Rig                                       # noqa: E402
from hak.clip import Clip                                      # noqa: E402


def item(text):
    """(clip, from, to or None) of clip@from-to."""
    path, _, part = text.rpartition("@") if "@" in Path(text).name else (text, "", "")
    c = Clip.load(path)
    c.name = Path(path).stem
    a, _, b = part.partition("-")
    return c, float(a or 0), float(b) if b else None


def part_of(c, a, b):
    """The same clip, only frames a to b."""
    out = Clip()
    out.__dict__.update(c.__dict__)
    out.A, out.at, out.down, out.fingers = c.A[a:b], c.at[a:b], {s: v[a:b] for s, v in c.down.items()}, {n: v[a:b] for n, v in c.fingers.items()}
    out.props = {n: {**p, "at": p["at"][a:b], "R": p["R"][a:b]} for n, p in c.props.items()}
    return out


def play(args, soft):
    clips = [item(x) for x in args.clips]
    fades = [float(x) for x in args.fades.split(",")] if args.fades else [args.fade] * (len(clips) - 1)
    if len(fades) != len(clips) - 1:
        sys.exit(f"--fades needs {len(clips) - 1} numbers, one for every join")
    parts = []
    for k, (c, a, b) in enumerate(clips):
        whole = (len(c) - 1) / c.fps
        after = fades[k] if k < len(fades) else 0
        parts.append((c, a, b if b is not None else 2 * whole if c.loop else 1. if len(c) == 1 else whole - (0 if args.freeze else after), fades[k - 1] if k else 0))
    c, meet = sequence.chain(parts, args.fps, soft, args.freeze, args.in_place)
    for text in args.over or ():
        clip, _, at = text.rpartition("=")
        top, a, b = item(clip)
        come, go = (float(x) for x in args.over_fade.split(","))
        c, more = sequence.over(c, top, a, b if b is not None else (len(top) - 1) / top.fps - go, float(at), come, go, args.over_from, soft, args.freeze)
        meet += more
    return c, sequence.joins(c, sorted(meet, key=lambda m: m["start"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--fade", type=float, default=.2)
    ap.add_argument("--fades")
    ap.add_argument("--soft", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--in-place", action="store_true")
    ap.add_argument("--over", action="append")
    ap.add_argument("--over-fade", default=".15,.2")
    ap.add_argument("--over-from", default="spine_1")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--rig")
    ap.add_argument("--out")
    args = ap.parse_args()
    try:
        c, rows = play(args, args.soft)
        gentle = rows if args.soft else play(args, True)[1]
    except ValueError as e:
        sys.exit(str(e))
    rig, bad = Rig(args.rig) if args.rig else None, 0
    print(f"{(len(c) - 1) / c.fps:.2f} s, {len(rows)} places where clips meet")
    for r, g in zip(rows, gentle):
        a, b = max(0, round(r["start"] * c.fps) - 1), round(r["stop"] * c.fps) + 2
        seen, said = part_of(c, a, b), []
        for p, v, t in r["jolts"]:
            if v > sequence.most(p):
                said.append(f"a jolt, {p}: {v:.2f} cm at {t:.2f} s ({sequence.most(p):.1f} at most)")
        said += [f"the {dict(l='left', r='right')[s]} {j} brakes and goes on at {t:.2f} s ({v:.0f} deg/s)" for j, s, t, v in r["hitches"]]
        said += [f"the {dict(l='left', r='right')[s]} foot slides {v:.1f} cm while it is planted in both clips ({sequence.SLIDE:.0f} at most): let the steps match, or start the next clip in this one's stance" for s, v in r["slide"].items() if v > sequence.SLIDE]
        said += [f"the {x} goes {-v:.1f} cm into the {y} at {a / c.fps + t:.2f} s" for v, x, y, t in own_limbs(seen) if v < -2.5]
        if rig:
            said += [f"the {dict(l='left', r='right')[s]} foot goes {f['sink']:.1f} cm under the floor" for s, f in checks.feet(seen, rig).items() if f["sink"] > 1]
        bad += len(said)
        print(f"  {'!! ' * bool(said)}{r['name']}, {r['start']:.2f}-{r['stop']:.2f} s: " + ("clean" if not said else f"{len(said)} fault{'s' * (len(said) > 1)}"))
        for x in said:
            print("      " + x)
        if r["wrong"] and not g["wrong"]:
            print("      a blend that starts and stops gently clears the jolts and slides (--soft)")
    if args.out:
        c.save(args.out)
    print("FAILED" if bad else "passed")
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
