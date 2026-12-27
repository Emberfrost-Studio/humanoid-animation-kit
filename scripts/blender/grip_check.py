"""Does the hand really hold the thing? Measures the hand's mesh against a handle at one frame of a baked clip, bone by bone, and takes four close pictures.

    blender -b --factory-startup baked.blend --python grip_check.py -- out_folder --rig rig.json --prop sword --hand r [--frame 20] [--wide 3.2] [--actor BoxHuman]

prop: the name of the prop object in the file (or of your real weapon, when its long axis is +Y as in bake.py's stand-ins). wide: the handle's thickness in kit cm where the hand is.
Read it like this: fingers -0.4 .. +0.3 cm = a real grip (skin gives a little). Below -0.6 the handle is inside the finger. A palm more than 1 cm away floats. The thumb must lie over the
fingers or along the handle; a straight thumb is the first thing people see. Fix the finger set (hak/hands.py: `wide`, or a bent() of your own), then the spot in the palm (Goal), never the weapon's size."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *                                                               # noqa: E402,F403

ap = argparse.ArgumentParser()
ap.add_argument("out"), ap.add_argument("--rig", required=True), ap.add_argument("--prop", required=True), ap.add_argument("--hand", default="r"), ap.add_argument("--frame", type=int, default=0), ap.add_argument("--wide", type=float, default=3.2), ap.add_argument("--actor")
args = ap.parse_args(argv())
d = json.load(open(args.rig))
m, cm = d["map"], d["scale"]
s = C.scene
s.frame_set(args.frame)
rig = D.objects[args.actor] if args.actor else next(o for o in s.objects if o.type == "ARMATURE")
prop = D.objects[args.prop]
# bones of the hand -> a readable name
names = {m["hand"][args.hand]: "palm"}
for f in ("thumb", "index", "middle", "ring", "pinky"):
    for i, b in enumerate((m.get(f) or {}).get(args.hand) or [], 1):
        names[b] = f"{f} {i}"
P = np.array(prop.matrix_world)
at, along = P[:3, 3], P[:3, 1] / np.linalg.norm(P[:3, 1])
near = {}
for o in s.objects:
    if o.type != "MESH" or not any(x.type == "ARMATURE" and x.object == rig for x in o.modifiers):
        continue
    group = {g.index: names[g.name] for g in o.vertex_groups if g.name in names}
    shape = o.evaluated_get(C.evaluated_depsgraph_get())
    mesh = shape.to_mesh()
    whose = [max(((g.weight, group.get(g.group)) for g in v.groups), default=(0, None), key=lambda x: x[0])[1] for v in o.data.vertices]
    if len(mesh.vertices) != len(whose):
        sys.exit(f"{o.name}: a modifier changes the vertex count; switch it off (subdivision, decimate) for this check")
    M = np.array(o.matrix_world)
    X = np.array([v.co[:] for v in mesh.vertices]) @ M[:3, :3].T + M[:3, 3]
    for face in mesh.polygons:                                                     # points all over the faces: a box finger has corners only
        who = {whose[i] for i in face.vertices}
        if len(who) != 1 or None in who:
            continue
        c, spots = X[list(face.vertices)], []
        for a, b, e in zip(c[1:], c[2:], [c[0]] * (len(c) - 2)):
            spots += [e + (a - e) * u + (b - a) * u * w for u in np.linspace(0, 1, 7) for w in np.linspace(0, 1, 7)]
        q = np.array(spots) - at
        far = np.linalg.norm(q - np.outer(q @ along, along), axis=1) * cm - args.wide / 2
        near.setdefault(who.pop(), []).append(far.min())
    shape.to_mesh_clear()
if not near:
    sys.exit("no skin on the hand's bones: is the map right, is the mesh on this armature?")
print(f"{args.hand} hand on {args.prop} at frame {args.frame}: nearest skin to the handle's surface, kit cm (minus = inside)")
bad = []
for n in sorted(near):
    gap = min(near[n])
    word = "inside the handle" if gap < -.6 else "floats" if (n == "palm" and gap > 1) or (n.endswith(("2", "3")) and gap > .8) else "ok"
    bad += [n] if word != "ok" else []
    print(f"  {n:10} {gap:6.2f}  {word}")
print("the grip holds" if not bad else f"look at: {', '.join(bad)}")
cam = look((420, 420))
cam.data.type, cam.data.ortho_scale = "ORTHO", 26 / cm
os.makedirs(args.out, exist_ok=True)
H = np.array(rig.matrix_world @ rig.pose.bones[m["hand"][args.hand]].matrix)[:3, 3]
target = at + along * ((H - at) @ along)
out_ = np.cross(along, H - target)
out_, back = out_ / max(np.linalg.norm(out_), 1e-6), (H - target) / max(np.linalg.norm(H - target), 1e-6)
cells = []
for i, way in enumerate((out_, -out_, -back, along * .98 + out_ * .2)):
    aim(cam, target + way * .5, target, along if abs(way @ along) < .9 else back)
    one = os.path.join(args.out, f"grip_part_{i}.png")
    shoot(one)
    cells.append(pixels(one))
    os.remove(one)
path = os.path.join(args.out, f"grip_{args.prop}_{args.hand}_{args.frame}.png")
write_png(path, tile(cells, 4))
print("wrote", path)
