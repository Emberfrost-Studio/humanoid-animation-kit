"""A grey film from a shot list: clips placed on a stage, plain boxes for the set, cameras with cuts, a clock burnt in. Approve motion, timing and cameras here; light and detail come after.

    blender -b --factory-startup --python stage.py -- shots.json --out out/scene [--mp4] [--gif] [--every 15] [--size 640x360] [--step 1] [--from 0] [--until 9] [--blend out/scene.blend]

Without --mp4 or --gif: a sheet with a picture every `every` frames. Look at that first. Paths in the shot list are relative to the folder you start in.
The stage: metres, x and y level, z up. A character with turn 0 looks along -y; turn is degrees, counter-clockwise seen from above.
{"fps": 30, "seconds": 9.0,
 "takes": [{"character": "hero.fbx", "rig": "rigs/hero.json", "clip": "clips/walk.npz", "loops": 3, "at": 0.0, "place": [0, 3.2], "turn": 0, "from": 0, "until": 3.6}],
 "boxes": [{"from": [-3, -4, 0], "to": [-2.7, 4, 3], "colour": [0.4, 0.4, 0.42]}],
 "shots": [{"name": "wide", "from": 0, "until": 3.6, "shake": 0.3, "keys": [[0, [4, -3, 1.6], [0, 1, 1.1], 35], [3.6, [3.6, -3, 1.5], [0, 0, 1.1], 35]]}]}
A take is one clip of one character, seen between `from` and `until`; outside the clip he holds its first or last pose. The same character may have several takes: change over ON A CUT, and nobody sees the seam.
A shot's keys: second, eye, what it looks at, lens in mm (full frame). shake: 0 a tripod, .3 a careful hand, 1 running."""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *                                                               # noqa: E402,F403
from hak.curves import key, wander                                                 # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("shots"), ap.add_argument("--out", required=True), ap.add_argument("--every", type=int, default=15), ap.add_argument("--size", default="640x360"), ap.add_argument("--step", type=int, default=1)
ap.add_argument("--from", dest="start", type=float, default=0), ap.add_argument("--until", type=float), ap.add_argument("--blend"), ap.add_argument("--mp4", action="store_true"), ap.add_argument("--gif", action="store_true")
args = ap.parse_args(argv())
plan = json.load(open(args.shots))
fps, last = plan.get("fps", 30), round(plan["seconds"] * plan.get("fps", 30))
bpy.ops.wm.read_factory_settings(use_empty=True)
s = C.scene
s.render.fps, s.frame_start, s.frame_end = fps, 0, last
low, high = np.full(2, 1e9), np.full(2, -1e9)
for n, take in enumerate(plan["takes"]):
    before, space, clip = set(D.objects), Space(take["rig"]), Clip.load(take["clip"])
    clip = clip.repeated(take["loops"]) if take.get("loops", 1) > 1 else clip
    if clip.fps != fps:
        sys.exit(f"{take['clip']} has {clip.fps} frames a second, the scene {fps}: save the clip again at {fps}")
    at = round(take.get("at", 0) * fps)
    rig = bring(take["character"], take.get("armature"), f"Take{n + 1}")
    bake(rig, space, clip, f"Take{n + 1}_{clip.name}", first=at)
    bake_props(space, clip, f"Take{n + 1}_", first=at)
    put = D.objects.new(f"Take{n + 1}_place", None)
    s.collection.objects.link(put)
    ahead = space.M[:, 2]
    put.rotation_euler.z = math.radians(take.get("turn", 0)) + math.atan2(-1, 0) - math.atan2(ahead[1], ahead[0])
    put.location = (*take.get("place", (0, 0)), 0)
    a, b = round(take.get("from", 0) * fps), round(take.get("until", plan["seconds"]) * fps)
    mine = [o for o in D.objects if o not in before and o is not put]
    for o in mine:
        if o.parent is None:
            o.parent = put
        for f, gone in ((-1, a > 0), (a, False), (b, b < last)):                    # shown from its first frame up to the one before the cut
            o.hide_render = o.hide_viewport = gone
            o.keyframe_insert("hide_render", frame=f), o.keyframe_insert("hide_viewport", frame=f)
    C.view_layer.update()
    for f in np.linspace(at, at + len(clip) - 1, 5):
        s.frame_set(int(f))
        p = np.array((rig.matrix_world @ rig.pose.bones[space.map["pelvis"]].matrix).translation)[:2]
        low, high = np.minimum(low, p), np.maximum(high, p)
for i, b in enumerate(plan.get("boxes", [])):
    box(b.get("name", f"Box{i + 1}"), b["from"], b["to"], (*b.get("colour", (.55, .55, .57)), 1))
W, H = (int(x) for x in args.size.split("x"))
floor(low - 4, high + 4)
D.objects.remove(look((W, H)))
cams = []
for i, shot in enumerate(plan["shots"]):
    cam = D.objects.new(shot.get("name", f"Shot{i + 1}"), D.cameras.new("Shot"))
    s.collection.objects.link(cam)
    cam.data.sensor_width, cam.data.clip_start, cam.data.clip_end, cam.rotation_mode = 36, .02, 300, "QUATERNION"
    a, b = round(shot["from"] * fps), round(shot["until"] * fps)
    t, keys = np.arange(a, b + 1) / fps, shot["keys"]
    row = lambda v: key(t, .12, *[(k[0], *np.atleast_1d(v(k))) for k in keys])      # the smoothing counts in samples of 1/120 s: .12 is half a second at 30 fps
    eye, look_at = row(lambda k: k[1]).reshape(-1, 3), row(lambda k: k[2]).reshape(-1, 3)
    lens = row(lambda k: (k[3] if len(k) > 3 else 35))
    much = shot.get("shake", 0)
    look_at = look_at + np.linalg.norm(look_at - eye, axis=1)[:, None] * .02 * much * np.column_stack([wander(t, 7 * i + j, 1.3, 1) for j in range(3)])
    for j, f in enumerate(range(a, b + 1)):
        aim(cam, eye[j], look_at[j])
        cam.data.lens = float(lens[j])
        cam.keyframe_insert("location", frame=f), cam.keyframe_insert("rotation_quaternion", frame=f), cam.data.keyframe_insert("lens", frame=f)
    if eye[:, 2].min() < .08:
        print(f"  {cam.name}: the camera goes under or through the floor")
    s.timeline_markers.new(cam.name, frame=a).camera = cam
    cams.append((a, b, cam))
if args.blend:
    s.camera = cams[0][2]
    os.makedirs(os.path.dirname(os.path.abspath(args.blend)), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.blend))
    print("wrote", args.blend)
r = s.render
for f in ("date", "time", "render_time", "camera", "lens", "scene", "marker", "filename", "sequencer_strip", "memory", "hostname", "frame_range", "frame"):
    setattr(r, "use_stamp_" + f, False)
r.use_stamp = r.use_stamp_note = True
r.use_stamp_labels, r.stamp_font_size, r.stamp_background = False, max(12, H // 22), (0, 0, 0, .6)
moving, tmp, cells = args.mp4 or args.gif, tempfile.mkdtemp(), []
frames = range(round(args.start * fps), min(last, round((args.until or plan["seconds"]) * fps)) + 1, args.step if moving else args.every)
for i, f in enumerate(frames):
    s.frame_set(f)
    cam = next((c for a, b, c in reversed(cams) if a <= f <= b), None)
    if cam is None:
        sys.exit(f"no shot at {f / fps:.2f} s")
    s.camera, r.stamp_note_text = cam, f"{f / fps:5.2f} s  {cam.name}"
    p = os.path.join(tmp, f"f{i:05d}.png")
    shoot(p)
    if not moving:
        cells.append(pixels(p))
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
if moving:
    for ext in ("mp4", "gif"):
        if getattr(args, ext):
            movie(os.path.join(tmp, "f%05d.png"), fps // args.step, f"{args.out}.{ext}")
else:
    write_png(f"{args.out}_sheet.png", tile(cells, 5))
    print("wrote", f"{args.out}_sheet.png", len(cells), "pictures")
shutil.rmtree(tmp, ignore_errors=True)
