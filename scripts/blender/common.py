"""Shared by the Blender scripts: bringing in characters, playing a clip on a rig, props, pictures. Written for Blender 5.2 (layered actions); 4.4 and later should do."""
import json
import math
import os
import shutil
import subprocess
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from hak.body import Rig, about, quaternion, ry                                    # noqa: E402
from hak.clip import Clip                                                          # noqa: E402
from hak.curves import RATE                                                        # noqa: E402
from hak.hands import SETS                                                         # noqa: E402

D, C = bpy.data, bpy.context


def argv():
    return sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []


def bring(path, armature=None, name=None, moving=False):
    """Adds a character from a .blend, .fbx or .glb to the open file; returns its armature object in the rest pose (moving: with its animation and constraints as they are)."""
    before, ext = set(D.objects), os.path.splitext(path)[1].lower()
    if ext == ".blend":
        with D.libraries.load(os.path.abspath(path)) as (src, dst):
            dst.objects = list(src.objects)
        for o in dst.objects:
            if o and o.name not in C.scene.collection.all_objects:
                C.scene.collection.objects.link(o)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=os.path.abspath(path))
    else:
        bpy.ops.import_scene.gltf(filepath=os.path.abspath(path))
    new = [o for o in D.objects if o not in before]
    rigs = [o for o in new if o.type == "ARMATURE" and (armature is None or o.name.split(".")[0] == armature)]
    if not rigs:
        sys.exit(f"no armature in {path}")
    rig = max(rigs, key=lambda o: len(o.data.bones))
    if moving:
        return rig
    if rig.animation_data:
        rig.animation_data_clear()
    for b in rig.pose.bones:
        b.matrix_basis.identity()
        b.rotation_mode = "QUATERNION"
        for c in list(b.constraints):                                             # the clip sets every bone itself
            b.constraints.remove(c)
    if name:
        rig.name = name
    C.view_layer.update()
    return rig


class Space:
    """From kit space (cm; left, up, ahead) to this character's Blender world, and back."""

    def __init__(self, path):
        d = json.load(open(path))
        self.map, self.scale = d["map"], d["scale"]
        self.M = np.column_stack([d["axes"][n] for n in ("left", "up", "ahead")])
        self.origin = np.array(d["origin"], float)
        self.rig = Rig(path)

    def point(self, p):
        return self.origin + self.M @ np.asarray(p, float) / self.scale

    def turn(self, R):
        return self.M @ R @ self.M.T

    def back(self, p):
        return self.M.T @ (np.asarray(p, float) - self.origin) * self.scale


def _between(a, b):
    """The shortest turn from direction a to b."""
    axis = np.cross(a, b)
    size = np.linalg.norm(axis)
    return np.eye(3) if size < 1e-8 else about(axis / size, math.degrees(math.atan2(size, a @ b)))


def world_turns(space, clip):
    """[{bone name: 3x3 world turn since rest}], [world place of the pelvis bone] for every frame of a clip on this rig."""
    rig, m = space.rig, space.map
    turns, hips = clip.on(rig)
    names = {"pelvis": m["pelvis"], "head": m["head"], **{f"spine_{i}": n for i, n in enumerate(m["spine"], 1)}, **{f"neck_{i}": n for i, n in enumerate(m.get("neck") or [], 1)}}
    for part in ("clavicle", "upperarm", "forearm", "hand", "thigh", "calf", "foot", "toe"):
        for s in "lr":
            n = (m.get(part) or {}).get(s)
            if n:
                names[f"{part}_{s}"] = n
    fingers = {b: v for s in "lr" for b, v in SETS["relaxed"](s).items()}
    fingers = {b: np.tile(v, (len(clip), 1)) for b, v in fingers.items()} | clip.fingers
    rest = {}
    for b in fingers:
        f, i, s = b.split("_")
        a, z = rig.J.get(b), rig.J.get(f"{f}_{int(i) + 1}_{s}", rig.J.get(f"{f}_tip_{s}"))
        three = (m.get(f) or {}).get(s) or []
        if a is not None and z is not None and int(i) <= len(three):
            rest[b] = (z - a) / np.linalg.norm(z - a), three[int(i) - 1], s
    off, out, at = rig.J["pelvis_bone"] - rig.pivot["pelvis"], [], []
    for i, R in enumerate(turns):
        w = {n: R[b] for b, n in names.items()}
        for b, (way, n, s) in rest.items():
            w[n] = R[f"hand_{s}"] @ _between(way, rig.hand[s].own @ (fingers[b][i] / np.linalg.norm(fingers[b][i])))
        for s in "lr":                                                            # twist bones share the hand's roll, or the wrist's skin wrings
            many = (m.get("forearm_twist") or {}).get(s) or []
            if many:
                along = rig.pivot[f"hand_{s}"] - rig.pivot[f"forearm_{s}"]
                along /= np.linalg.norm(along)
                q = quaternion(R[f"forearm_{s}"].T @ R[f"hand_{s}"])
                roll = (math.degrees(2 * math.atan2(q[1:] @ along, q[0])) + 180) % 360 - 180
                for j, n in enumerate(many, 1):
                    w[n] = R[f"forearm_{s}"] @ about(along, roll * (.75 if len(many) == 1 else j / (len(many) + 1) * 1.1))
        out.append({n: space.turn(r) for n, r in w.items()})
        at.append(space.point(hips[i] + R["pelvis"] @ off))
    return out, np.array(at), hips


def bake(obj, space, clip, name=None, root="none", first=0):
    """Keys the clip on the armature object, every frame, as an action of its own. root: none = the hips carry all travel; motion = the root bone (or the object) takes the
    level travel; in_place = that travel is taken away (its speed is printed: the engine must move the character by it). Returns the action."""
    fps = clip.fps
    C.scene.render.fps, C.scene.render.fps_base = fps, 1
    turns, at, hips = world_turns(space, clip)
    n, W = len(turns), np.array(obj.matrix_world)
    Wr, Ws = np.array(obj.matrix_world.to_quaternion().to_matrix()), obj.matrix_world.to_scale().x
    travel = np.zeros((n, 3))
    if root != "none":
        level = space.M @ np.diag([1., 0, 1]) @ space.M.T
        p = (at - at[0]) @ level.T
        if clip.loop:                                                             # a loop travels at an even speed
            travel = np.outer(np.arange(n) / (n - 1), p[-1])
        else:
            pad = np.pad(p, ((fps // 4, fps // 4), (0, 0)), "edge")
            w = np.hanning(2 * (fps // 4) + 3)[1:-1]
            travel = np.column_stack([np.convolve(pad[:, j], w / w.sum(), "valid") for j in range(3)])
            travel -= travel[0]
        size = np.linalg.norm(travel[-1])
        print(f"  root {root}: {size:.3f} m in {(n - 1) / fps:.3f} s = {size * fps / (n - 1):.3f} m/s")
    order = sorted(obj.data.bones, key=lambda b: len(b.parent_recursive))
    rest = {b.name: np.array(b.matrix_local) for b in order}
    rel = {b.name: np.linalg.inv(rest[b.parent.name]) @ rest[b.name] if b.parent else rest[b.name] for b in order}
    action = D.actions.new(name or clip.name)
    action.use_fake_user = True
    obj.animation_data_create().action = action
    root_bone, before = space.map.get("root"), {}
    if root == "motion" and not root_bone:
        obj.rotation_mode, home = "QUATERNION", obj.matrix_world.translation.copy()
    Winv = np.linalg.inv(W)
    for i in range(n):
        pose, move = {}, travel[i] if root == "motion" else np.zeros(3)
        where = at[i] - (travel[i] if root == "in_place" or (root == "motion" and not root_bone) else 0)
        for b in order:
            up = pose[b.parent.name] if b.parent else np.eye(4)
            free = up @ rel[b.name]
            pb = obj.pose.bones[b.name]
            if b.name in turns[i]:
                want = free.copy()
                want[:3, :3] = Wr.T @ turns[i][b.name] @ Wr @ rest[b.name][:3, :3]
                if b.name == space.map["pelvis"]:
                    want[:3, 3] = (Winv @ np.append(where, 1))[:3]
            elif b.name == root_bone:
                want = rest[b.name].copy()
                want[:3, 3] += Wr.T @ move / Ws
            else:
                want = free
            pose[b.name] = want
            if b.name in turns[i] or b.name == root_bone:
                basis = np.linalg.inv(free) @ want
                q = quaternion(basis[:3, :3])
                q = -q if b.name in before and q @ before[b.name] < 0 else q       # one sign all the way, or the engine turns the long way round between two keys
                before[b.name] = q
                pb.rotation_quaternion = q
                pb.keyframe_insert("rotation_quaternion", frame=first + i, group=b.name)
                if b.name in (space.map["pelvis"], root_bone):
                    pb.location = basis[:3, 3]
                    pb.keyframe_insert("location", frame=first + i, group=b.name)
        if root == "motion" and not root_bone:
            obj.location = home + Vector(move)
            obj.keyframe_insert("location", frame=first + i)
    return action


GREY = (.72, .72, .74, 1)


def solid(name, verts, faces, colour):
    m = D.meshes.new(name)
    m.from_pydata([tuple(v) for v in verts], [], faces)
    m.update()
    layer = m.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    layer.data.foreach_set("color", [c for _ in range(len(verts)) for c in (colour if len(colour) == 4 else (*colour, 1))])
    o = D.objects.new(name, m)
    o.color = colour if len(colour) == 4 else (*colour, 1)
    C.scene.collection.objects.link(o)
    return o


def box(name, lo, hi, colour=GREY):
    v = [(x, y, z) for z in (lo[2], hi[2]) for x, y in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))]
    return solid(name, v, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], colour)


def _join(objs, name):
    with C.temp_override(active_object=objs[0], object=objs[0], selected_objects=objs, selected_editable_objects=objs):
        bpy.ops.object.join()
    objs[0].name = name
    return objs[0]


def prop_mesh(name, kind, size, scale):
    """A grey stand-in in the prop's own axes (side, along, edge; metres)."""
    k = 1 / scale
    if kind in ("sword", "axe", "double axe", "mace", "staff"):
        length, back, wide, thick = (x * k for x in size)
        steel, wood = (.80, .82, .86, 1), (.28, .18, .10, 1)
        parts = [box(name, (-.013, -back, -.016), (.013, .11 if kind == "sword" else length, .016), wood)]
        if kind == "sword":
            parts += [box("g", (-.018, .10, -.10), (.018, .125, .10), (.55, .42, .16, 1)), box("b", (-thick / 2, .125, -wide / 2), (thick / 2, length * .93, wide / 2), steel), box("t", (-thick / 3, length * .93, -wide / 5), (thick / 3, length, wide / 5), steel)]
        elif kind == "axe":
            parts += [box("b", (-.012, length - .20, -.02), (.012, length - .02, .17), steel)]
        elif kind == "double axe":                                                 # width: across both edges; the head is nine tenths as tall
            tall = .9 * wide
            v = [(x, length - y * tall, s * z * wide / 2) for s in (-1, 1) for x in (-.012, .012) for y, z in ((.35, .1), (0, .82), (.5, 1), (1, .82), (.65, .1))]
            f = [q for o in (0, 10) for q in ((o, o + 1, o + 2, o + 3, o + 4), (o + 9, o + 8, o + 7, o + 6, o + 5), *((o + i, o + (i + 1) % 5, o + (i + 1) % 5 + 5, o + i + 5) for i in range(5)))]
            parts += [solid("b", v, f, steel)]
        elif kind == "mace":
            parts += [box("b", (-.05, length - .10, -.05), (.05, length, .05), steel)]
        return _join(parts, name)
    if kind == "shield":
        w, h, d = (x * k for x in (*size, 3)[:3])
        return box(name, (-w / 2, -h / 2, -d / 2), (w / 2, h / 2, d / 2), (.35, .40, .50, 1))
    if kind == "box":
        w, h, d = (x * k for x in size)
        return box(name, (-w / 2, -h / 2, -d / 2), (w / 2, h / 2, d / 2), (.45, .36, .26, 1))
    r = size[0] * k                                                                # ball
    v, f = [], []
    for a in range(9):
        for b in range(12):
            u, w = math.pi * a / 8, 2 * math.pi * b / 12
            v.append((r * math.sin(u) * math.cos(w), r * math.cos(u), r * math.sin(u) * math.sin(w)))
            if a < 8:
                f.append((a * 12 + b, a * 12 + (b + 1) % 12, (a + 1) * 12 + (b + 1) % 12, (a + 1) * 12 + b))
    return solid(name, v, f, (.80, .62, .20, 1))


def bake_props(space, clip, tag="", first=0):
    """Each prop as an object of its own that moves in the world. (In a game, hang the weapon on the hand bone: hand_offsets() gives its place there.)"""
    out = []
    for n, p in clip.props.items():
        o = prop_mesh(f"{tag}{n}", p["kind"], p["size"], space.scale)
        o.rotation_mode, was = "QUATERNION", None
        a = D.actions.new(f"{tag}{clip.name}_{n}")
        o.animation_data_create().action = a
        for i in range(len(clip)):
            # the prop's own axes (side, along, edge) as columns, in the world
            q = quaternion(space.M @ p["R"][i] if np.linalg.det(space.M @ p["R"][i]) > 0 else space.M @ p["R"][i] @ np.diag([-1, 1, 1]))
            q = -q if was is not None and q @ was < 0 else q
            was, o.rotation_quaternion, o.location = q, q, space.point(p["at"][i])
            o.keyframe_insert("rotation_quaternion", frame=first + i), o.keyframe_insert("location", frame=first + i)
        out.append(o)
    return out


def hand_offsets(space, clip, obj, first=0):
    """{prop: its transform in the hand bone it is held by, and how much that changes over the clip} so an engine can hang the real weapon there."""
    out = {}
    for n, p in clip.props.items():
        if p["hand"] not in ("l", "r"):
            continue
        o, rows = D.objects.get(n) or next(x for x in D.objects if x.name.endswith(n)), []
        for i in range(len(clip)):
            C.scene.frame_set(first + i)
            rows.append((obj.matrix_world @ obj.pose.bones[space.map["hand"][p["hand"]]].matrix).inverted() @ o.matrix_world)
        mid = rows[len(rows) // 2]
        out[n] = dict(bone=space.map["hand"][p["hand"]], location=[round(x, 5) for x in mid.translation], rotation_wxyz=[round(x, 6) for x in mid.to_quaternion()],
                      moves_cm=round(max((r.translation - mid.translation).length for r in rows) * obj.matrix_world.to_scale().x * 100, 2), turns_deg=round(max(math.degrees(min(a, 2 * math.pi - a)) for a in (r.to_quaternion().rotation_difference(mid.to_quaternion()).angle for r in rows)), 2))
    return out


# ---------- pictures ----------

def look(size=(480, 480), background=(.62, .66, .70)):
    """Workbench, fast and plain: colours from the meshes, outlines, a little shadow."""
    s, r = C.scene, C.scene.render
    r.engine = "BLENDER_WORKBENCH"
    r.image_settings.media_type = "IMAGE"
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.compression = "PNG", "RGB", 15
    r.film_transparent, r.resolution_percentage, r.use_compositing, r.use_sequencer = False, 100, False, False
    r.resolution_x, r.resolution_y = size
    s.view_settings.view_transform = "Standard"
    s.world = s.world or D.worlds.new("World")
    s.world.color = background
    s.display.render_aa = "8"
    h = s.display.shading
    h.light, h.color_type, h.background_type = "STUDIO", "VERTEX", "WORLD"
    h.show_object_outline, h.show_cavity, h.cavity_type, h.show_shadows, h.shadow_intensity = True, True, "BOTH", True, .35
    s.display.light_direction = Vector((-.35, .45, .82)).normalized()
    cam = D.objects.get("KitCam") or D.objects.new("KitCam", D.cameras.new("KitCam"))
    if cam.name not in s.collection.objects:
        s.collection.objects.link(cam)
    cam.data.clip_start, cam.data.clip_end = .02, 300
    s.camera = cam
    return cam


def floor(lo, hi):
    """Ground with a thick line every metre and a thin one every 25 cm: sliding feet show against it."""
    a, b = [math.floor(x) - 3 for x in lo], [math.ceil(x) + 3 for x in hi]
    solid("Ground", [(a[0], a[1], 0), (b[0], a[1], 0), (b[0], b[1], 0), (a[0], b[1], 0)], [(0, 1, 2, 3)], (.50, .52, .50, 1))
    for metre, half, z, colour in ((False, .003, .001, (.38, .40, .38, 1)), (True, .010, .002, (.16, .17, .16, 1))):
        v, f = [], []
        for axis in (0, 1):
            for i in range(int((b[axis] - a[axis]) * 4) + 1):
                if (i % 4 == 0) != metre:
                    continue
                at, n = a[axis] + i / 4, len(v)
                for across, along in ((-half, a), (half, a), (half, b), (-half, b)):
                    v.append((at + across, along[1], z) if axis == 0 else (along[0], at + across, z))
                f.append((n, n + 1, n + 2, n + 3))
        solid("Grid", v, f, colour)


def aim(cam, eye, target, up=(0, 0, 1)):
    z = (Vector(eye) - Vector(target)).normalized()
    up = Vector(up) if abs(z.dot(Vector(up))) < .999 else Vector((0, 1, 0))
    x = up.cross(z).normalized()
    cam.matrix_world = Matrix.LocRotScale(Vector(eye), Matrix((x, z.cross(x), z)).transposed(), None)


def shoot(path):
    C.view_layer.update()
    C.scene.render.filepath = os.path.abspath(path)
    bpy.ops.render.render(write_still=True)


def pixels(path):
    img = D.images.load(os.path.abspath(path), check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    D.images.remove(img)
    return px.reshape(h, w, 4)


def write_png(path, px):
    img = D.images.new("out", px.shape[1], px.shape[0])
    img.pixels.foreach_set(px.astype(np.float32).ravel())
    img.filepath_raw, img.file_format = os.path.abspath(path), "PNG"
    img.save()
    D.images.remove(img)


def tile(cells, columns, gap=4):
    """Cells left to right, top to bottom."""
    h, w = max(c.shape[0] for c in cells), max(c.shape[1] for c in cells)
    rows = -(-len(cells) // columns)
    sheet = np.ones((rows * (h + gap) - gap, columns * (w + gap) - gap, 4), np.float32)
    for i, c in enumerate(cells):
        y, x = (rows - 1 - i // columns) * (h + gap), (i % columns) * (w + gap)
        sheet[y:y + c.shape[0], x:x + c.shape[1]] = c
    return sheet


def ffmpeg():
    return os.environ.get("FFMPEG") or shutil.which("ffmpeg")


def movie(frames, fps, out):
    """A .gif or .mp4 from a printf pattern of PNGs. GIF time is in 1/100 s, so 25, 33.3 or 50 pictures a second play right; others are thinned to 25."""
    exe = ffmpeg()
    if not exe:
        print("no ffmpeg on the PATH (or in FFMPEG): the single pictures are kept in", os.path.dirname(frames))
        return False
    if out.endswith(".gif"):
        rate = 25 if fps not in (25, 50) else fps
        how = ["-vf", f"fps={rate},split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"]
    else:
        how = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p"]
    subprocess.run([exe, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", frames, *how, out], check=True)
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
    return True
