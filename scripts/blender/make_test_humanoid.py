"""Makes a plain humanoid of boxes to try everything on. Its mesh and rig are made here from numbers and belong to nobody.

    blender -b --factory-startup --python make_test_humanoid.py -- out/box_human.blend [--tpose] [--height 1.8] [--skirt]

--tpose: arms straight out (another common rest pose). --skirt: a cloth skirt on 8 bone chains, for cloth.py. Left is blue, right is orange."""
import argparse
import math
import os
import sys

import bpy
from mathutils import Matrix, Vector

ap = argparse.ArgumentParser()
ap.add_argument("out"), ap.add_argument("--tpose", action="store_true"), ap.add_argument("--height", type=float, default=1.8), ap.add_argument("--skirt", action="store_true")
args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
bpy.ops.wm.read_factory_settings(use_empty=True)
k = args.height / 1.8                                         # Blender: metres, Z up, the character looks along -Y, its left is +X
V = lambda x, y, z: Vector((x, y, z)) * k

bones = {"Root": (V(0, 0, 0), V(0, -.15, 0), None),
         "Hips": (V(0, 0, .93), V(0, 0, 1.03), "Root"), "Waist": (V(0, 0, 1.03), V(0, -.005, 1.16), "Hips"), "Ribs": (V(0, -.005, 1.16), V(0, .01, 1.30), "Waist"),
         "UpperChest": (V(0, .01, 1.30), V(0, .015, 1.47), "Ribs"), "NeckLow": (V(0, .015, 1.47), V(0, -.005, 1.57), "UpperChest"), "Skull": (V(0, -.005, 1.57), V(0, -.005, 1.80), "NeckLow")}
arm = Vector((1, 0, 0)) if args.tpose else Vector((math.sin(math.radians(18)), 0, -math.cos(math.radians(18))))
for s, g in (("Left", 1), ("Right", -1)):
    m = lambda v: Vector((v.x * g, v.y, v.z))
    a, b = V(.185, .015, 1.435), V(.185, .015, 1.435) + arm * .285 * k
    c = b + (arm if args.tpose else (arm + Vector((0, -.12, 0))).normalized()) * .255 * k
    fwd = (c - b).normalized()
    h = c + fwd * .095 * k
    bones |= {f"{s}Collar": (m(V(.025, .0, 1.43)), m(a), "UpperChest"), f"{s}Arm": (m(a), m(b), f"{s}Collar"), f"{s}Forearm": (m(b), m(c), f"{s}Arm"), f"{s}Hand": (m(c), m(h), f"{s}Forearm"),
              f"{s}Thigh": (m(V(.095, 0, .92)), m(V(.10, -.012, .495)), "Hips"), f"{s}Shin": (m(V(.10, -.012, .495)), m(V(.105, .02, .085)), f"{s}Thigh"),
              f"{s}Foot": (m(V(.105, .02, .085)), m(V(.118, -.12, .025)), f"{s}Shin"), f"{s}Toes": (m(V(.118, -.12, .025)), m(V(.124, -.195, .018)), f"{s}Foot")}
    # fingers: from the knuckles on; thumb side ahead (-Y)
    ahead = Vector((0, -1, 0)) - fwd * fwd.dot(Vector((0, -1, 0)))
    ahead.normalize()
    palm = fwd.cross(ahead) * -1                                # out of the palm: toward the thighs when the arms hang, down in a T-pose
    for n, off, first, lens in (("Index", .033, .095, (.040, .025, .020)), ("Middle", .011, .097, (.044, .028, .021)), ("Ring", -.011, .093, (.040, .026, .020)), ("Pinky", -.032, .086, (.032, .020, .018))):
        at, up = c + (fwd * first + ahead * off) * k, f"{s}Hand"
        for i, l in enumerate(lens, 1):
            way = (fwd + palm * math.tan(math.radians(4 + 4 * i))).normalized()
            bones[f"{s}{n}{i}"] = (m(at), m(at + way * l * k), up)
            at, up = at + way * l * k, f"{s}{n}{i}"
    at, up = c + (fwd * .025 + ahead * .028 + palm * .010) * k, f"{s}Hand"
    for i, (l, way) in enumerate(((.045, fwd * .62 + ahead * .62 + palm * .45), (.033, fwd * .80 + ahead * .42 + palm * .42), (.027, fwd * .90 + ahead * .25 + palm * .35)), 1):
        bones[f"{s}Thumb{i}"] = (m(at), m(at + way.normalized() * l * k), up)
        at, up = at + way.normalized() * l * k, f"{s}Thumb{i}"
if args.skirt:
    for i in range(8):
        a = 2 * math.pi * i / 8
        way = Vector((math.sin(a), -math.cos(a), 0))
        top, up = V(0, 0, .96) + Vector((way.x * .165, way.y * .125, 0)) * k, "Hips"
        for j in range(4):
            low = top + (way * .032 + Vector((0, 0, -.125))) * k
            bones[f"Skirt{i}_{j + 1}"] = (top, low, up)
            top, up = low, f"Skirt{i}_{j + 1}"

data = bpy.data.armatures.new("BoxHuman")
rig = bpy.data.objects.new("BoxHuman", data)
bpy.context.scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for n, (h, t, up) in bones.items():
    b = data.edit_bones.new(n)
    b.head, b.tail = h, t
    if up:
        b.parent = data.edit_bones[up]
    b.align_roll(Vector((0, -1, 0)) if abs((t - h).normalized().y) < .9 else Vector((0, 0, 1)))
bpy.ops.object.mode_set(mode="OBJECT")

BLUE, ORANGE, GREY, DARK = (.10, .30, .85, 1), (.90, .32, .06, 1), (.62, .62, .64, 1), (.20, .20, .22, 1)
verts, faces, tint, hold = [], [], [], []


def box(bone, wide, deep, ahead=0., start=0., end=1., colour=None, taper=1.):
    """A box along a bone: wide across the body, deep front to back, sizes in metres."""
    h, t, _ = bones[bone]
    y = (t - h).normalized()
    x = Vector((1, 0, 0)) - y * y.x if abs(y.x) < .9 else Vector((0, 0, 1)) - y * y.z
    x.normalize()
    z = x.cross(y)
    n, a, b = len(verts), h + (t - h) * start, h + (t - h) * end
    for p, f in ((a, 1.), (b, taper)):
        for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            q = p + x * sx * wide / 2 * f * k + z * sz * deep / 2 * f * k + Vector((0, -ahead * k, 0))
            verts.append(q)
    faces.extend([tuple(n + i for i in f) for f in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))])
    side = BLUE if bone.startswith("Left") else ORANGE if bone.startswith("Right") else GREY
    tint.extend([colour or side] * 8), hold.extend([bone] * 8)


box("Hips", .31, .20, start=-.6), box("Waist", .27, .18), box("Ribs", .30, .20), box("UpperChest", .36, .22, taper=.75), box("NeckLow", .11, .11, start=-.1), box("Skull", .16, .20, .01, .03, 1.)
box("Skull", .05, .03, .115, .32, .55, DARK), box("Skull", .13, .02, .115, .62, .74, DARK)                    # nose and eyes, so one sees which way it looks
for s in ("Left", "Right"):
    box(f"{s}Collar", .09, .10, start=.25), box(f"{s}Arm", .095, .10, taper=.85), box(f"{s}Forearm", .078, .08, taper=.75), box(f"{s}Hand", .030, .082, end=1.02)
    box(f"{s}Thigh", .155, .165, taper=.78), box(f"{s}Shin", .115, .125, taper=.68)
    # a foot with a flat sole: heel to ball, then toes
    ankle, ball, tip = (bones[f"{s}{n}"][0] for n in ("Foot", "Toes")), None, None
    ankle, ball = list(ankle)
    tip = bones[f"{s}Toes"][1]
    way = Vector((ball.x - ankle.x, ball.y - ankle.y, 0)).normalized()
    across = Vector((-way.y, way.x, 0))
    for bone, a, b, tall in ((f"{s}Foot", -.055, (Vector((ball.x, ball.y, 0)) - Vector((ankle.x, ankle.y, 0))).length / k, (.085, .05)), (f"{s}Toes", 0, (Vector((tip.x, tip.y, 0)) - Vector((ball.x, ball.y, 0))).length / k, (.05, .032))):
        o, n = Vector((ankle.x, ankle.y, 0)) if bone.endswith("Foot") else Vector((ball.x, ball.y, 0)), len(verts)
        for d, h in ((a, tall[0]), (b, tall[1])):
            for sx, z in ((-1, 0), (1, 0), (1, 1), (-1, 1)):
                verts.append(o + way * d * k + across * sx * .046 * k + Vector((0, 0, h * z * k)))
        faces.extend([tuple(n + i for i in f) for f in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))])
        tint.extend([BLUE if s == "Left" else ORANGE] * 8), hold.extend([bone] * 8)
    for f, w in (("Index", .019), ("Middle", .020), ("Ring", .019), ("Pinky", .017), ("Thumb", .023)):
        for i in (1, 2, 3):
            box(f"{s}{f}{i}", w * (1.06 - .08 * i), w * (1.06 - .08 * i), end=1.02)


def mesh(name, verts, faces, tint, hold):
    m = bpy.data.meshes.new(name)
    m.from_pydata([tuple(v) for v in verts], [], faces)
    m.validate(), m.update()
    layer = m.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    layer.data.foreach_set("color", [c for t in tint for c in t])
    o = bpy.data.objects.new(name, m)
    bpy.context.scene.collection.objects.link(o)
    for i, h in enumerate(hold):
        for b, w in (h if isinstance(h, list) else [(h, 1.)]):
            (o.vertex_groups.get(b) or o.vertex_groups.new(name=b)).add([i], w, "REPLACE")
    o.parent = rig
    o.modifiers.new("Armature", "ARMATURE").object = rig
    return o


mesh("BoxHumanBody", verts, faces, tint, hold)
if args.skirt:                                                    # rings of 16 points: every second one on a chain, the others between two
    v, f, c, h = [], [], [], []
    for j in range(5):
        for i in range(16):
            p = lambda n: (bones[f"Skirt{n % 8}_{j + 1}"][0] if j < 4 else bones[f"Skirt{n % 8}_4"][1])
            v.append(p(i // 2) if i % 2 == 0 else (p(i // 2) + p(i // 2 + 1)) / 2 * 1.0)
            b = lambda n: f"Skirt{n % 8}_{max(1, j)}"
            h.append([(b(i // 2), 1.)] if i % 2 == 0 else [(b(i // 2), .5), (b(i // 2 + 1), .5)])
            c.append((.42, .12, .14, 1) if i % 2 else (.36, .10, .12, 1))
            if j < 4:
                f.append((j * 16 + i, j * 16 + (i + 1) % 16, (j + 1) * 16 + (i + 1) % 16, (j + 1) * 16 + i))
    mesh("BoxHumanSkirt", v, f, c, h)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.out))
print("made", args.out, len(bones), "bones")
