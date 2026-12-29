"""Runs the whole kit on the plain test humanoid: makes it, reads it, writes every example, checks, bakes, exports, imports again, dresses, films. About four minutes.

    python tests/self_test.py --blender "/path/to/blender" [--out test_out] [--only walk,combo]

Any Python will start it; the numbers are done by Blender's own Python, which brings numpy."""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ap = argparse.ArgumentParser()
ap.add_argument("--blender", default=os.environ.get("BLENDER") or shutil.which("blender")), ap.add_argument("--out", default="test_out"), ap.add_argument("--only")
args = ap.parse_args()
if not args.blender:
    sys.exit("where is Blender? --blender /path/to/blender")
kit = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
home = os.path.dirname(os.path.realpath(args.blender))
inside = glob.glob(os.path.join(home, "*", "python", "bin", "python*")) + glob.glob(os.path.join(home, "..", "Resources", "*", "python", "bin", "python*"))
python = next((p for p in sorted(inside, key=len) if os.path.basename(p).startswith("python")), sys.executable)
out = os.path.abspath(args.out)
os.makedirs(out, exist_ok=True)
o = lambda *p: os.path.join(out, *p)
script = lambda *p: os.path.join(kit, *p)
failed, done = [], []


def run(name, *cmd, must_fail=False):
    began = time.time()
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=out)
    text, bad = r.stdout + r.stderr, (r.returncode == 0 or "FAILED" not in r.stdout) if must_fail else r.returncode != 0
    print(f"{'FAILED' if bad else 'ok':7}{name:34}{time.time() - began:5.1f} s")
    if bad:
        failed.append(name)
        print("\n".join("        " + x for x in text.strip().splitlines()[-14:]))
    done.append(name)
    return not bad


def together(jobs):
    """Steps that need no Blender and nothing of each other, side by side. True or False for each."""
    with ThreadPoolExecutor(6) as pool:
        return list(pool.map(lambda j: run(*j), jobs))


def blender(name, file, *rest, on=None, **more):
    return run(name, args.blender, "-b", "--factory-startup", *([on] if on else []), "--python-exit-code", "1", "--python", script("scripts", "blender", file), "--", *rest, **more)


wanted = lambda n: not args.only or n in args.only.split(",")
box, rig = o("box.blend"), o("box.json")
map_ = script("rigs", "box_human.map.json")
blender("test humanoid", "make_test_humanoid.py", box)
blender("read its rig", "read_rig.py", box, rig, "--map", map_)
run("a bad elbow is seen", python, "-B", "-c", f"import sys; sys.path.insert(0, {script('scripts')!r}); from numpy import array as a; from hak.arms import elbow_side as e; assert e(a([-18., -14, 16]), a([-2., -30, 26])) < -60 and e(a([21., -12, 12]), a([-3., -10, 18])) > 45 and abs(e(a([4., -27, 3]), a([1., -48, 16]))) < 20")
CLIPS = {"punch": ("first_clip/punch.py", []), "swipe": ("first_clip/swipe.py", ["--as", "swipe"]), "walk": ("walk/walk.py", ["--walk"]), "run": ("run/run.py", []), "combo": ("sword_combo/sword_combo.py", []), "thrust": ("cut_thrust/cut_thrust.py", []), "heavy": ("two_handed/heavy_blow.py", []), "draw": ("draw/draw.py", [])}
names = [n for n in CLIPS if wanted(n)]
wrote = together([(f"write {n}", python, script("examples", *CLIPS[n][0].split("/")), rig, o(f"{n}.npz")) for n in names])
names = [n for n, good in zip(names, wrote) if good]
together([(f"check {n}", python, script("scripts", "tools", "check.py"), o(f"{n}.npz"), "--rig", rig, *CLIPS[n][1]) for n in names])
for n in names:
    blender(f"bake and export {n}", "bake.py", "--out", o(f"{n}.blend"), "--fbx", o(f"{n}.fbx"), "--glb", o(f"{n}.glb"), "--actor", f"{box},{rig},{o(n + '.npz')}")
    for kind in ("fbx", "glb"):
        blender(f"import {n}.{kind} again", "check_export.py", o(f"{n}.{kind}"), "--rig", rig)
if wanted("walk"):
    run("knees that pop are seen", python, script("scripts", "tools", "check.py"), script("tests", "popping_walk.npz"), "--rig", rig, "--walk", must_fail=True)
    for mood in ("brisk", "heavy"):
        if run(f"write a {mood} walk", python, script("examples", "walk", "walk.py"), rig, o(f"walk_{mood}.npz"), "--mood", mood, "--fps", "60"):
            run(f"check it, knees too", python, script("scripts", "tools", "check.py"), o(f"walk_{mood}.npz"), "--rig", rig, "--walk")
if wanted("walk"):                                                 # twelve walks a director threw out though every other check passed them; each must fail for its legs, and the good ones may not
    rejected = sorted(glob.glob(script("tests", "rejected_walks", "*.npz")))
    good = [o(f"{n}.npz") for n in ("walk", "walk_brisk", "walk_heavy", "run") if os.path.exists(o(f"{n}.npz"))]
    run("legs that whip are seen", python, "-B", "-c", f"import sys; sys.path.insert(0, {script('scripts')!r}); from hak import checks; from hak.clip import Clip; whips = lambda f: any(v > most for _, v, most in checks.leg_swing(Clip.load(f))); assert len({rejected!r}) == 12 and all(map(whips, {rejected!r})) and not any(map(whips, {good!r}))")
    run("recorded movement is read back as it was", python, script("tests", "human.py"), o("walk.npz"), rejected[5])
    run("a thigh that kicks past its landing is told from one that does not", python, "-B", "-c", f"import sys; sys.path.insert(0, {script('scripts')!r}); from hak import human; from hak.clip import Clip; kick = lambda p: max(human.detour(f) for f in human.steps(human.of_clip(Clip.load(p)))); a, b = kick({o('walk.npz')!r}), kick({rejected[7]!r}); print(a, b); assert a < 30 and b > 42")
    run("and the checker says so unasked", python, script("scripts", "tools", "check.py"), rejected[0], "--rig", rig, must_fail=True)
    run("clips land on one beat", python, "-B", "-c", f"import sys; sys.path.insert(0, {script('scripts')!r}); from hak import checks; from hak.clip import Clip; assert all(checks.landings(Clip.load(f)) == dict(l=[0.], r=[.5]) for f in {rejected!r})")
if wanted("walk"):
    for speed in (60, 110, 170, 250):
        if run(f"write a steady walk, {speed} cm/s", python, script("examples", "walk", "stride.py"), rig, o(f"stride_{speed}.npz"), "--speed", str(speed), *(["--cycle", ".5833"] if speed == 250 else [])):
            run("check it", python, script("scripts", "tools", "check.py"), o(f"stride_{speed}.npz"), "--rig", rig, "--walk")
    still = f"import sys; sys.path.insert(0, {script('scripts')!r}); import numpy as np; from hak import checks; from hak.clip import Clip; c = Clip.load({o('stride_250.npz')!r}); low = lambda c: [n for n, v, least, _ in checks.alive(c) if v < least]; j = c.part; assert not low(c), low(c); "
    run("feet on one line are seen", python, "-B", "-c", still + "c.at[:, j('foot_l'), 0] -= 5; assert low(c) == ['ankles apart as they pass'], low(c)")
    run("a dead chest and head are seen", python, "-B", "-c", still + "c.A[:, j('head')] = c.A[:1, j('head')]; assert low(c) == ['head turns, nods and leans'], low(c); c.A[:, j('chest')] = c.A[:1, j('chest')]; c.at[:, [j('upperarm_l'), j('upperarm_r')], 1] = c.at[:, [j('chest')], 1] + 20; assert low(c) == ['chest turns', 'chest nods and leans', 'head turns, nods and leans'], low(c); low = lambda c: [n for n, v, least, _ in checks.alive(c, True) if v < least]; assert low(c) == ['chest and head are pinned; both shoulders dip'], low(c)")
    if run("write a walk backward", python, script("examples", "walk", "stride.py"), rig, o("walk_back.npz"), "--speed", "150", "--way", "180"):
        run("check it", python, script("scripts", "tools", "check.py"), o("walk_back.npz"), "--rig", rig, "--walk")
    if run("write a sidestep", python, script("examples", "walk", "stride.py"), rig, o("side.npz"), "--speed", "250", "--cycle", ".5833", "--way", "90", "--aimed"):
        run("only its trunk is beyond a body: the legs walk", python, "-B", "-c", still.replace("stride_250.npz", "side.npz") + f"from hak import human; v, most = checks.head_sways(c); assert v <= most and not checks.hitches(c); assert all(v <= most for _, v, most in checks.leg_swing(c)); assert all(v >= least for _, v, least, _ in checks.loose(c)); assert np.median([human.detour(f) for f in human.steps(human.of_clip(c))]) < 30; assert checks.landings(c) == checks.landings(Clip.load({o('stride_250.npz')!r})), checks.landings(c)")
        run("the trunk's twist is named, and still fails", python, "-B", "-c", f"import subprocess, sys; r = subprocess.run([sys.executable, '-B', {script('scripts', 'tools', 'check.py')!r}, {o('side.npz')!r}, '--walk', '--aimed', '--like', {o('side.npz')!r}], capture_output=True, text=True); assert r.returncode and 'known, not passed' in r.stdout and 'FAILED: 1 hard' in r.stdout, r.stdout[-900:]")
        run("arms that swing straight ahead beside a sidestep are seen", python, "-B", "-c", still.replace("stride_250.npz", "side.npz") + "few = lambda c: [n for n, v, least, _ in checks.arms_along(c) if v < least]; assert not few(c), checks.arms_along(c); c.at[:, [j('hand_l'), j('hand_r')], 0] = c.at[:, [j('upperarm_l'), j('upperarm_r')], 0]; assert few(c), checks.arms_along(c)")
    if run("write a sidestep with a free upper body", python, script("examples", "walk", "stride.py"), rig, o("side_free.npz"), "--speed", "250", "--cycle", ".5833", "--way", "90"):
        run("check it", python, script("scripts", "tools", "check.py"), o("side_free.npz"), "--rig", rig, "--walk")
    if run("write a walk backward and to the left", python, script("examples", "walk", "stride.py"), rig, o("back_left.npz"), "--speed", "150", "--way", "135"):
        run("check it", python, script("scripts", "tools", "check.py"), o("back_left.npz"), "--rig", rig, "--walk")
    run("a stiff arm, mirrored arms and a swaying head are seen", python, "-B", "-c", still + "few = lambda c: [n for n, v, least, _ in checks.loose(c) if v < least]; v, most = checks.head_sways(c); assert not few(c) and v <= most, (few(c), v); c.at[:, j('head'), 0] += 4 * np.sin(np.linspace(0, 2 * np.pi, len(c))); v, most = checks.head_sways(c); assert v > most, v")
    run("write a walk with stiff arms", python, script("examples", "walk", "stride.py"), rig, o("stiff.npz"), "--speed", "250", "--cycle", ".58333", "--loose", "0", "--uneven", "0")
    run("its arms are found stiff and mirrored", python, "-B", "-c", still.replace("stride_250.npz", "stiff.npz") + "few = [n for n, v, least, _ in checks.loose(c) if v < least]; assert len(few) == 2, checks.loose(c)")
    run("the marks agree with the planted feet, and the shoulders live", python, "-B", "-c", f"import sys; sys.path.insert(0, {script('scripts')!r}); import numpy as np; from hak.body import Rig; from hak.curves import clock; from hak.gait import Stride, striding; from hak.clip import Clip; r = Rig({rig!r}); leg = r.thigh + r.calf; far = [Stride(r, clock(-c, 2 * c), striding(v / leg), c, v) for v, c in ((85, 1.3), (170, .87), (250, .583))]; print([(f.miss.max().round(1), round(f.hoist, 2)) for f in far]); assert all(f.miss.max() < 15 and f.hoist < 3 for f in far); c = Clip.load({o('stride_250.npz')!r}); ahead = np.einsum('nji,nj->ni', c.axes('chest'), c.place('upperarm_l') - c.place('chest'))[:, 2]; print(np.ptp(ahead)); assert np.ptp(ahead) > 1")
if wanted("walk"):
    run("the walk pushes off", python, "-B", "-c", f"import sys; sys.path.insert(0, {script('scripts')!r}); from hak import checks; from hak.clip import Clip; w = checks.walk(Clip.load({o('walk.npz')!r})); assert all(v > 50 for n, v in w.items() if 'toes leave' in n) and all(v < 35 for n, v in w.items() if 'other heel' in n) and sum('toes leave' in n for n in w) == 2, w")
if wanted("walk"):
    blender("the hands pass beside the thighs", "touch.py", "--rig", rig, "--need", "2", "--every", "3", on=o("walk.blend"))
    run("write a walk with arms too near", python, script("examples", "walk", "walk.py"), rig, o("near.npz"), "--out", "2")
    blender("bake it", "bake.py", "--out", o("near.blend"), "--actor", f"{box},{rig},{o('near.npz')}")
    blender("a hand in the thigh is seen", "touch.py", "--rig", rig, "--need", "0", "--every", "3", on=o("near.blend"), must_fail=True)
    blender("from every side as well", "touch.py", "--rig", rig, "--need", "0", "--every", "3", "--around", on=o("near.blend"), must_fail=True)
slow = [j for part, j in (("blows", ("every fault of a blow is seen", python, script("tests", "blows.py"), rig, script("tests", "weightless_combo.npz"), o("heavy.npz"))),
                         ("throw", ("a body dropped 1 m", python, "-B", "-c", f"import sys; sys.path.insert(0, {script('scripts')!r}); from hak import body, ragdoll; ragdoll.self_test(body.Rig({rig!r}))")),
                         ("throw", ("write throw", python, script("examples", "throw", "throw.py"), rig, rig, o("throw_attacker.npz"), o("throw_victim.npz"))),
                         ("duel", ("write duel", python, script("examples", "duel", "duel.py"), rig, script("examples", "duel", "axe_fighter.npz"), o("swordsman.npz")))) if (wanted("combo") and wanted("heavy") if part == "blows" else wanted(part))]
good = {j[0] for j, fine in zip(slow, together(slow)) if fine}
if wanted("heavy"):
    look = f"import sys; sys.path.insert(0, {script('scripts')!r}); from hak.checks import inward_elbows as e; from hak.clip import Clip; bad = lambda p: any(w for *_, w in e(Clip.load(p)).values()); "
    run("an elbow that folds in is seen", python, "-B", "-c", look + f"assert bad({script('tests', 'inward_elbow.npz')!r}) and not bad({o('heavy.npz')!r})")
    raised = f"import sys; sys.path.insert(0, {script('scripts')!r}); import numpy as np; from types import SimpleNamespace as N; from hak.checks import inward_elbows as e; at = dict(upperarm_l=(20, 0, 0), forearm_l=(46, -8, 4), hand_l=(46, -30, 14), upperarm_r=(-20, 0, 0)); "
    raised += "clip = lambda E, H: N(fps=60, place=lambda n: np.array([(at | dict(forearm_r=E, hand_r=H))[n]] * 5, float), axes=lambda n: np.eye(3)[None].repeat(5, 0)); bad = lambda E, H: bool(e(clip(E, H))['r'][2]); "
    run("a hand behind the shoulder keeps its elbow's side", python, "-B", "-c", raised + "assert not bad((-41, 19, 5), (-29, 12, -14)) and not bad((-41, 18, 15), (-37, 39, 3)) and bad((-2, 8, 18), (-29, 12, -14))")
    spoil = f"import sys; sys.path.insert(0, {script('scripts')!r}); from hak.checks import empty_grips as e; from hak.clip import Clip; from hak.body import Rig; rig = Rig({rig!r}); c = Clip.load({o('heavy.npz')!r}); p = c.props['sword']; assert not e(c, rig); good = p['at'].copy(); "
    run("a handle outside the fist is seen", python, "-B", "-c", spoil + "p['at'] = good - c.own('r')[:, :, 2] * 2.4; assert any(x[0] == 'r' and 'through' in x[2] for x in e(c, rig)); p['at'] = good + c.own('r')[:, :, 2] * 2.4; assert any(x[0] == 'r' and 'away' in x[2] for x in e(c, rig))")
if wanted("combo") and wanted("heavy"):
    if run("the way back to a guard", python, script("tests", "way_back.py"), o("heavy.npz"), o("guard.npz"), o("regrip.npz"), script("tests", "weightless_combo.npz"), o("side.npz")):
        back = [python, script("scripts", "tools", "check.py"), o("heavy.npz"), "--rig", rig, "--back", o("guard.npz"), "--back-at", "1.4-1.5"]
        run("an arm that snaps on the way is seen", *back, must_fail=True)
        run("both hands meeting, it is clean", *back, "--meet")
        run("the handle brought nearer, it is clean", *back, "--nearer", "155")
        back = [x for x in back if x not in ("--rig", rig)]             # the turned fist no longer lies on the haft, which the rig would tell
        back[back.index(o("guard.npz"))] = o("regrip.npz")
        run("a change of grip is seen", *back, must_fail=True)
        run("the hand let go, it is clean", *back, "--let-go")
        if wanted("thrust"):
            run("a part that was to stay is seen changed", python, script("scripts", "tools", "check.py"), script("tests", "weightless_combo.npz"), "--same", o("thrust.npz"), "--since", "1.2", must_fail=True)
        run("the old combo as a plain motion", python, "-B", "-c", f"import sys; sys.path.insert(0, {script('scripts')!r}); from hak.clip import Clip; c = Clip.load({script('tests', 'weightless_combo.npz')!r}); c.events = {{}}; c.save({o('plain.npz')!r})")
        view = [python, script("scripts", "tools", "check.py"), o("plain.npz"), "--rig", rig, "--back", o("side.npz"), "--back-at", "1.65", "--eye", ".02,.07"]
        run("a blade back over the view is seen", *view, must_fail=True)
        run("home by a low pose, it is clean", *view, "--home", "--low", ".86")
    run("a run-out only gets slower", python, "-B", "-c", f"import sys; sys.path.insert(0, {script('scripts')!r}); import numpy as np; from hak.curves import clock, run_out, RATE; d = run_out(clock(1, 2.3), 1.05, 2.15, 4.2, 26.); v = np.diff(d) * RATE; assert abs(d[-1] - 4.2) < 1e-6 and v.max() < 26.1 and (np.diff(v[7:]) < 1e-6).all()")
if wanted("walk") and wanted("combo"):
    play = [python, script("scripts", "tools", "sequence.py"), "--rig", rig]
    together([("clips played in a row add nothing", python, script("tests", "sequences.py"), o("walk_brisk.npz"), o("walk.npz"), o("combo.npz")),
              ("walks that change pace in step are clean", *play, o("walk.npz"), o("walk_brisk.npz"), o("walk.npz"))])
    run("a walk joined half a step off is seen", *play, o("walk.npz"), o("walk.npz") + "@.6-1.8", must_fail=True)
    run("a swing cut short is seen", *play, o("combo.npz") + "@0-1.2", o("walk.npz"), must_fail=True)
if wanted("combo"):
    run("a blade without weight is seen", python, script("scripts", "tools", "check.py"), script("tests", "weightless_combo.npz"), "--rig", rig, must_fail=True)
    run("an elbow that pops on the way back is seen", python, script("scripts", "tools", "check.py"), script("tests", "popping_return.npz"), "--rig", rig, must_fail=True)
    run("a hand that shoots up is measured", python, "-B", "-c", f"import sys; sys.path.insert(0, {script('scripts')!r}); import numpy as np; from types import SimpleNamespace as N; from hak.checks import gathers; y = np.r_[np.linspace(0, -22, 30), np.linspace(-22, 0, 7)[1:]]; at = dict(hand_r=np.c_[0 * y, 130 + y, 0 * y + 40], head=np.c_[0 * y, 0 * y + 145, 0 * y]); d, v, a = gathers(N(fps=30, place=at.get), 'r'); assert abs(d - 25) < .1 and abs(v - 1.25) < .01 and .4 < a < .9, (d, v, a)")
    run("only the cut played faster", python, "-B", "-c", f"import sys; sys.path.insert(0, {script('scripts')!r}); import numpy as np; from hak.clip import Clip; c = Clip.load({o('combo.npz')!r}); h = c.events['hit 1']; d = c.timed((h - .1, h, 2, .05)); lost = len(c) - len(d); assert 3 <= lost <= 10 and h - .2 < d.events['hit 1'] < h - .04; assert abs(d.at[0] - c.at[0]).max() < 1e-6 and abs(d.at[-1] - c.at[-1]).max() < .5; assert len(c.timed()) == len(c)")
    blender("read a finished animation back", "read_clip.py", o("combo.fbx"), rig, o("back.npz"))
    run("it is the same clip", python, "-B", "-c", f"import sys; sys.path.insert(0, {script('scripts')!r}); import numpy as np; from hak.clip import Clip; a, b = Clip.load({o('combo.npz')!r}), Clip.load({o('back.npz')!r}); assert len(a) == len(b) and a.fps == b.fps and all(abs(a.place(q) - b.place(q)).max() < .5 for q in a.parts)")
    blender("an arm before the ribs is free", "touch.py", "--rig", rig, "--need", "0", "--every", "4", "--around", on=o("combo.blend"))
    blender("grip", "grip_check.py", out, "--rig", rig, "--prop", "sword", "--hand", "r", "--frame", "40", on=o("combo.blend"))
    blender("pictures", "render.py", out, "--rig", rig, "--name", "combo", "--views", "side,front,hand_r,feet,eyes", "--every", "10", "--size", "200", on=o("combo.blend"))
if "write throw" in good and all(map(wanted, ("punch", "swipe", "walk"))) and run("write a limp", python, script("examples", "walk", "walk.py"), rig, o("limp.npz"), "--limp", ".1"):
    run("check it", python, script("scripts", "tools", "check.py"), o("limp.npz"), "--rig", rig, "--walk", "--as", "limp")
    run("jabs, even limps, crooked backs, turns and the restless dead are seen", python, script("tests", "meant.py"), *(o(f"{n}.npz") for n in ("punch", "swipe", "walk", "limp", "throw_victim")))
if "write throw" in good:
    run("check attacker", python, script("scripts", "tools", "check.py"), o("throw_attacker.npz"), "--rig", rig, "--partner", o("throw_victim.npz"))
    run("check victim", python, script("scripts", "tools", "check.py"), o("throw_victim.npz"), "--rig", rig, "--hit", ".6-4.2")
if "write duel" in good:
    run("check swordsman", python, script("scripts", "tools", "check.py"), o("swordsman.npz"), "--rig", rig, "--hit", "1.02-1.22,1.9-2.3,3.8-5.2", "--partner", script("examples", "duel", "axe_fighter.npz"))
if wanted("film"):
    together([("check " + os.path.basename(f)[:-4], python, script("scripts", "tools", "check.py"), f, "--rig", rig, *(("--hit", "4.75-5") if "axe_to_shoulder" in f else ())) for f in sorted(glob.glob(script("examples", "film", "*.npz")))])      # the haft lands on his shoulder
if wanted("upper") and run("upper body only, two hands", python, script("tests", "upper_body.py"), rig, o("upper.npz")):
    blender("bake it", "bake.py", "--out", o("upper.blend"), "--actor", f"{box},{rig},{o('upper.npz')}")
    blender("a game's own camera", "render.py", out, "--rig", rig, "--name", "upper", "--views", "eyes,front", "--eye", ".02,.07", "--fov", "80", "--every", "12", "--size", "200", on=o("upper.blend"))
if wanted("skirt") and os.path.exists(o("walk.npz")):
    blender("humanoid in a skirt", "make_test_humanoid.py", o("skirt.blend"), "--skirt")
    blender("read its rig", "read_rig.py", o("skirt.blend"), o("skirt.json"), "--map", map_)
    blender("bake", "bake.py", "--out", o("skirt_walk.blend"), "--actor", f"{o('skirt.blend')},{o('skirt.json')},{o('walk.npz')}")
    blender("cloth", "cloth.py", script("rigs", "box_human_skirt.cloth.json"), "--out", o("skirt_dressed.blend"), "--rig", o("skirt.json"), "--laps", "2", on=o("skirt_walk.blend"))
if wanted("tpose") and os.path.exists(o("combo.npz")):                          # a clip written on one body, played on another: 1.6 m tall, arms out in the rest pose
    blender("small humanoid in a T-pose", "make_test_humanoid.py", o("small.blend"), "--tpose", "--height", "1.6")
    blender("read its rig", "read_rig.py", o("small.blend"), o("small.json"), "--map", map_)
    blender("the combo on the small one", "bake.py", "--out", o("small_combo.blend"), "--actor", f"{o('small.blend')},{o('small.json')},{o('combo.npz')}")
if wanted("scene") and all(os.path.exists(o(f"{n}.npz")) for n in ("walk", "throw_attacker", "throw_victim")):
    shots = open(script("examples", "scene", "shots.json")).read().replace('"out/', '"')
    open(o("shots.json"), "w").write(shots)
    blender("grey scene", "stage.py", o("shots.json"), "--out", o("scene"), "--every", "30", "--size", "320x180")
print(f"\n{len(done) - len(failed)} of {len(done)} passed" + (f"; failed: {', '.join(failed)}" if failed else ""))
sys.exit(1 if failed else 0)
