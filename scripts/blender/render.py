"""Shows a baked clip from many sides: a contact sheet per view, and one GIF or MP4 with the views side by side. Plain grey-box look; takes seconds.

    blender -b --factory-startup baked.blend --python render.py -- out_folder [--views front,side,three_quarter] [--gif] [--mp4] [--sheet] [--every 2] [--size 360] [--start 0] [--end 40] [--eyes Head] [--trail] [--still]
Views: front, back, side (the character's left), right, three_quarter, back_quarter, top, hand_l, hand_r, feet, eyes (first person). --rig rig.json is needed for hands, feet and eyes.
--trail: a dot a frame for hands, head and the weapon's end (green); the camera then stands still.
--textures: the character in his own textures instead of grey.
--close .8: only the hips and what passes them, .8 m high, in every view of the whole body: do the hands touch the legs?
--still keeps the camera where it is; otherwise it goes along with the hips (level), smoothly. Without --gif, --mp4 or --sheet all sheets are made.
A GIF shows 25 pictures a second, or --rate 50 to judge fast or finished motion, taken at exactly those times: pictures left out of 30 or 60 look like a hitch in the motion."""
import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *                                                               # noqa: E402,F403
from read_rig import guess                                                         # noqa: E402

SIDE = dict(front=(0, 8), three_quarter=(40, 15), side=(90, 6), back_quarter=(140, 15), back=(180, 8), right=(-90, 6), top=(0, 89.9), feet=(60, 10), hand_l=(50, 20), hand_r=(-50, 20))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"), ap.add_argument("--views", default="front,side,three_quarter"), ap.add_argument("--rig"), ap.add_argument("--size", type=int, default=360), ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--start", type=int), ap.add_argument("--end", type=int), ap.add_argument("--fov", type=float, default=90), ap.add_argument("--name", default="clip"), ap.add_argument("--columns", type=int), ap.add_argument("--rate", type=int, default=25, choices=(25, 50))
    ap.add_argument("--close", type=float)
    ap.add_argument("--eye", help="ahead,up in metres from the head bone: a game's own camera, that stays level whatever the head does; the picture gets 16:9 and --fov is its height")
    for f in ("gif", "mp4", "sheet", "still", "trail", "textures"):
        ap.add_argument(f"--{f}", action="store_true")
    args = ap.parse_args(argv())
    args.still |= args.trail                                                       # dots stay in the world: so must the camera
    os.makedirs(args.out, exist_ok=True)
    s = C.scene
    first, last = s.frame_start if args.start is None else args.start, s.frame_end if args.end is None else args.end
    frames, views = list(range(first, last + 1)), args.views.split(",")
    rigs = sorted((o for o in s.objects if o.type == "ARMATURE"), key=lambda o: o.name)
    if not rigs:
        sys.exit("no armature: give the .blend that bake.py wrote")
    m = json.load(open(args.rig))["map"] if args.rig else None

    def body(r):
        """The bones of the body itself: many rigs carry a root and helper bones that stay at the origin while he walks off, and they would drag the camera with them."""
        hips = r.pose.bones.get((m or {}).get("pelvis") or guess([b.name for b in r.data.bones])["pelvis"] or "")
        return [hips, *hips.children_recursive] if hips else [b for b in r.pose.bones if b.name.lower() != "root"]
    inside = {r.name: body(r) for r in rigs}
    if not m and any(v in ("hand_l", "hand_r", "feet", "eyes") for v in views):
        sys.exit("these views need --rig rig.json")
    # where everything is, so the picture holds all of it on every frame
    low, high, mid, cloud = [], [], [], []
    bones = {"hips": m["pelvis"], "hand_l": m["hand"]["l"], "hand_r": m["hand"]["r"], "foot_l": m["foot"]["l"], "foot_r": m["foot"]["r"], "head": m["head"]} if m else {}
    track = {n: [] for n in bones}
    far_end = {}                                                                   # a weapon: the middle of the end of its longest side, in its own axes
    for o in (o for o in s.objects if o.type == "MESH" and o.parent is None and o.name not in ("Ground", "Grid") and o.animation_data):
        c = np.array([x[:] for x in o.bound_box])
        a, b = c.min(0), c.max(0)
        k = int(np.argmax(b - a))
        if b[k] - a[k] > .4:
            e = (a + b) / 2
            e[k] = b[k] if b[k] > -a[k] else a[k]
            far_end[o.name], track["tip of " + o.name] = Vector(e), []
    for f in frames:
        s.frame_set(f)
        pts = np.array([(r.matrix_world @ p)[:] for r in rigs for b in inside[r.name] for p in (b.head, b.tail)] + [(o.matrix_world @ Vector(c))[:] for o in s.objects if o.type == "MESH" and o.parent is None and o.name not in ("Ground", "Grid") for c in o.bound_box])
        low.append(pts.min(0)), high.append(pts.max(0)), cloud.append(pts)
        mid.append(np.mean([np.mean([(r.matrix_world @ b.head)[:] for b in inside[r.name]], 0) for r in rigs], 0))
        for n, b in bones.items():
            track[n].append(np.array((rigs[0].matrix_world @ rigs[0].pose.bones[b].matrix)))
        for n, e in far_end.items():
            M = np.eye(4)
            M[:3, 3] = s.objects[n].matrix_world @ e
            track["tip of " + n].append(M)
    low, high, mid = np.array(low), np.array(high), np.array(mid)
    w = np.hanning(2 * min(15, len(mid) - 1) + 3)[1:-1]                             # it goes on at its speed past both ends: a loop must not see it brake
    calm = lambda x: np.column_stack([np.convolve(np.pad(x[:, j], min(15, len(x) - 1), "reflect", reflect_type="odd"), w / w.sum(), "valid") for j in range(x.shape[1])])
    along = calm(mid) if not args.still else np.tile((low.min(0) + high.max(0)) / 2, (len(frames), 1))
    tall = high[:, 2].max() + .05
    floor(low.min(0)[:2], high.max(0)[:2])
    cam = look((args.size, args.size))
    if args.textures:
        s.display.shading.color_type = "TEXTURE"
        for o in (o for o in s.objects if o.type == "MESH" and not any(x.material and x.material.node_tree and any(n.type == "TEX_IMAGE" for n in x.material.node_tree.nodes) for x in o.material_slots)):
            o.data.materials.clear()                                               # what has no picture keeps its plain colour
            o.data.materials.append(D.materials.new(o.name))
            o.data.materials[0].diffuse_color = o.color
    r = s.render
    for f in ("date", "time", "render_time", "camera", "lens", "scene", "marker", "filename", "sequencer_strip", "memory", "hostname", "frame_range"):
        setattr(r, "use_stamp_" + f, False)
    r.use_stamp = r.use_stamp_frame = r.use_stamp_note = True
    r.use_stamp_labels, r.stamp_font_size, r.stamp_background = False, max(12, args.size // 24), (0, 0, 0, .6)
    # the character looks along -Y in Blender when it was made the usual way; the rig file knows better
    ahead = np.array(json.load(open(args.rig))["axes"]["ahead"], float) if args.rig else np.array([0, -1., 0])
    left = np.cross([0, 0, 1.], ahead)
    if args.trail:
        for r_, colour in ((n, c) for n, c in (("hand_l", (.10, .30, 1, 1)), ("hand_r", (1, .22, .05, 1)), ("head", (.05, .05, .05, 1)), *(("tip of " + n, (.05, .65, .15, 1)) for n in far_end)) if n in track):
            for M in track[r_]:                                                    # a dot a frame: uneven gaps are pops, a pile of dots is a dead stop
                box("dot", M[:3, 3] - .008, M[:3, 3] + .008, colour)
    def fit(v):
        """(direction to the camera, width, height, the middle's height in the picture) that hold body and props on every frame."""
        turn_, tilt = (math.radians(x) for x in SIDE[v])
        way = (ahead * math.cos(turn_) + left * math.sin(turn_)) * math.cos(tilt) + np.array([0, 0, math.sin(tilt)])
        across = np.cross([0, 0, 1.] if v != "top" else ahead, way)
        across /= np.linalg.norm(across)
        up = np.cross(way, across)
        x = np.concatenate([(p - [a[0], a[1], 0]) @ np.column_stack([across, up]) for p, a in zip(cloud, along)])
        if args.close:
            return way, args.close, args.close, np.mean([M[:3, 3] - [a[0], a[1], 0] for M, a in zip(track["hips"], along)], 0) - np.array([0, 0, .1])
        wide = 2 * max(-x[:, 0].min(), x[:, 0].max()) + .25
        return way, max(wide, .8), x[:, 1].max() - x[:, 1].min() + .3, up * (x[:, 1].max() + x[:, 1].min()) / 2

    frame_of = {v: fit(v) for v in views if v in SIDE and not v.startswith("hand") and v != "feet"}
    a_pixel = max((h for _, _, h, _ in frame_of.values()), default=2) / args.size                    # metres; the same in every whole-body view
    masks = []
    if args.eye:                                                                   # a camera inside the head: the head is not drawn in that view
        bone = rigs[0].pose.bones[m["head"]]
        gone = {b.name for b in [bone, *bone.children_recursive]}
        for o in (o for o in s.objects if o.type == "MESH" and any(k.type == "ARMATURE" and k.object == rigs[0] for k in o.modifiers)):
            names = {g.index: g.name for g in o.vertex_groups}
            hit = [v.index for v in o.data.vertices if v.groups and names[max(v.groups, key=lambda g: g.weight).group] in gone]
            if hit:
                o.vertex_groups.new(name="_head").add(hit, 1, "REPLACE")
                masks.append(o.modifiers.new("_head", "MASK"))
                masks[-1].vertex_group, masks[-1].invert_vertex_group = "_head", True
    tmp, cells = tempfile.mkdtemp(), {v: [] for v in views}
    step = args.every or max(1, round(len(frames) / 24))
    moving = args.gif or args.mp4
    shown = frames if moving else frames[::step]
    fps = s.render.fps
    if args.gif:
        shown, fps = [first + k * fps / args.rate for k in range(int((last - first) * args.rate / fps + 1e-6) + 1)], args.rate
    def when(rows, i):
        """A row between two frames."""
        a, b = int(i), min(int(i) + 1, len(rows) - 1)
        return rows[a] * (1 - i + a) + rows[b] * (i - a)
    for f in shown:
        s.frame_set(int(f), subframe=f - int(f))
        i = f - first
        for v in views:
            cam.data.type, r.resolution_x = "ORTHO", round(args.size * 16 / 9 / 2) * 2 if v == "eyes" and args.eye else args.size
            for k in masks:
                k.show_render = k.show_viewport = v == "eyes"
            if v == "eyes":
                M = when(track["head"], i)
                eye, H0 = M[:3, 3], np.array(rigs[0].data.bones[m["head"]].matrix_local)[:3, :3]
                Q = M[:3, :3] @ np.linalg.inv(np.array(rigs[0].matrix_world)[:3, :3] @ H0)
                Q /= np.cbrt(np.linalg.det(Q))
                size = .13 * (tall / 1.85) if tall < 3 else .13
                eye = eye + Q @ (ahead * size + np.array([0, 0, size * .55]))
                if args.eye:
                    x, y = (float(q) for q in args.eye.split(","))
                    eye, Q = M[:3, 3] + ahead * x + np.array([0, 0, y]), np.eye(3)
                cam.data.type, cam.data.clip_start = "PERSP", .01
                cam.data.sensor_fit, cam.data.angle = "VERTICAL" if args.eye else "AUTO", math.radians(args.fov)
                aim(cam, eye, eye + Q @ ahead, Q @ np.array([0, 0, 1.]))
            else:
                way = fit(v)[0] if v not in frame_of else frame_of[v][0]
                if v.startswith("hand"):
                    M = when(track[v], i)
                    at, wide, far = M[:3, 3] + M[:3, 1] / np.linalg.norm(M[:3, 1]) * .07, .42, .35
                elif v == "feet":
                    at, wide, far = (when(track["foot_l"], i)[:3, 3] + when(track["foot_r"], i)[:3, 3]) / 2 * [1, 1, 0] + [0, 0, .15], max(1.0, max(np.linalg.norm(a[:3, 3] - b[:3, 3]) for a, b in zip(track["foot_l"], track["foot_r"]))  + .5), 20
                    if args.still:
                        both = np.array([M[:2, 3] for f_ in ("foot_l", "foot_r") for M in track[f_]])
                        at, wide = np.append((both.min(0) + both.max(0)) / 2, .15), max(1.0, np.linalg.norm(np.ptp(both, axis=0)) + .5)
                else:
                    r.resolution_x = min(2 * args.size, round(frame_of[v][1] / a_pixel))
                    at, wide, far = np.array([*when(along, i)[:2], 0]) + frame_of[v][3], a_pixel * max(args.size, r.resolution_x), 20
                cam.data.ortho_scale = wide
                aim(cam, at + way * far, at, (0, 0, 1) if v != "top" else ahead)
            r.stamp_note_text = v.replace("_", " ")
            p = os.path.join(tmp, f"{v}_{f:.2f}.png")
            shoot(p)
            cells[v].append(pixels(p))
            os.remove(p)
    if moving:
        for j in range(len(shown)):
            write_png(os.path.join(tmp, f"f{j:05d}.png"), tile([cells[v][j] for v in views], args.columns or min(len(views), 4)))
        for ext in ("gif", "mp4"):
            if getattr(args, ext):
                movie(os.path.join(tmp, "f%05d.png"), fps, os.path.join(args.out, f"{args.name}.{ext}"))
    if args.sheet or not moving:
        for v in views:
            some = cells[v][::step] if moving else cells[v]
            path = os.path.join(args.out, f"{args.name}_{v}.png")
            write_png(path, tile(some, 8 if len(some) > 12 else 6))
            print("wrote", path, len(some), "pictures, every", step)
    shutil.rmtree(tmp, ignore_errors=True)


main()
