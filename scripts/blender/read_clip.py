"""A finished animation back into a clip (.npz), whoever made it: to run check.py on it, to compare a new clip with an approved one (check.py --like), to go on from its last pose, to play it on another body.

    blender -b --factory-startup --python read_clip.py -- hero_attack.fbx rigs/hero.json out/attack.npz [--action Attack] [--event hit1=1.05 ...] [--loop] [--fps 60]
            [--held sword,weapon_r,r,+y,+z,78,14]

file: .fbx, .glb or .blend with the armature AND its animation. rig: read_rig.py's file for the same skeleton (bone names must match; another size or unit is put right by the length of the thigh).
--held: name, the bone it hangs on (or the weapon's own object in the file), hand, which of that bone's axes runs up the blade, which one the edge looks along, kit cm before and behind that bone's place. Without a weapon the blows cannot be judged.
From Unity: the FBX Exporter package writes a character with its clip as .fbx."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *                                                               # noqa: E402,F403

ap = argparse.ArgumentParser()
ap.add_argument("file"), ap.add_argument("rig"), ap.add_argument("out"), ap.add_argument("--action"), ap.add_argument("--armature"), ap.add_argument("--event", nargs="*", default=[]), ap.add_argument("--loop", action="store_true"), ap.add_argument("--held", nargs="*", default=[]), ap.add_argument("--fps", type=int)
args = ap.parse_args(argv())
bpy.ops.wm.read_factory_settings(use_empty=True)
if args.fps:
    C.scene.render.fps, C.scene.render.fps_base = args.fps, 1
elif not args.file.lower().endswith(".fbx"):
    sys.exit("--fps: only an .fbx tells its pictures a second")
space, obj = Space(args.rig), bring(args.file, args.armature, moving=True)
rig, m, s = space.rig, space.map, C.scene
if args.action:
    obj.animation_data_create().action = next((a for a in D.actions if args.action in a.name), None) or sys.exit(f"no action {args.action}; there are: {', '.join(a.name for a in D.actions)}")
if not (obj.animation_data and obj.animation_data.action):
    sys.exit(f"{obj.name} has no animation; the file's actions: {', '.join(a.name for a in D.actions) or 'none'}")
action, unit = obj.animation_data.action, lambda M: M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)
if hasattr(obj.animation_data, "action_slot") and obj.animation_data.action_slot is None and len(action.slots):
    obj.animation_data.action_slot = action.slots[0]

names = {"pelvis": m["pelvis"], "head": m["head"], **{f"spine_{i}": n for i, n in enumerate(m["spine"], 1)}, **{f"neck_{i}": n for i, n in enumerate(m.get("neck") or [], 1)}}
names |= {f"{part}_{x}": m[part][x] for part in ("clavicle", "upperarm", "forearm", "hand", "thigh", "calf", "foot", "toe") for x in "lr" if (m.get(part) or {}).get(x)}
fingers = {}
for f in ("thumb", "index", "middle", "ring", "pinky"):
    for x in "lr":
        for i, n in enumerate((m.get(f) or {}).get(x) or [], 1):
            b = f"{f}_{i}_{x}"
            a, z = rig.J.get(b), rig.J.get(f"{f}_{i + 1}_{x}", rig.J.get(f"{f}_tip_{x}"))
            if a is not None and z is not None:
                fingers[b] = n, (z - a) / np.linalg.norm(z - a), x
gone = [n for n in [*names.values(), *(n for n, *_ in fingers.values())] if n not in obj.pose.bones] + [h.split(",")[1] for h in args.held if h.split(",")[1] not in obj.pose.bones and h.split(",")[1] not in D.objects]
if gone:
    sys.exit(f"this skeleton has no {', '.join(gone[:6])}: is it the rig in {args.rig}?")
W = np.array(obj.matrix_world)
rest = {b.name: W @ np.array(b.matrix_local) for b in obj.data.bones}
size = np.linalg.norm(rest[names["calf_l"]][:3, 3] - rest[names["thigh_l"]][:3, 3]) * space.scale / rig.thigh       # 100 where the file counts in centimetres
if abs(size - 1) > .02:
    print(f"  this file is {size:.3g} times the rig's size: put right")
a, b = (round(x) for x in action.frame_range)
fps, poses, sockets = args.fps or round(s.render.fps / s.render.fps_base), [], {h.split(",")[1]: [] for h in args.held}


class Still:
    """What Clip.of asks of a pose."""


for f in range(a, b + 1):
    s.frame_set(f)
    W = np.array(obj.matrix_world)
    now = {p.name: W @ np.array(p.matrix) for p in obj.pose.bones}
    turned = lambda n: space.M.T @ unit(now[n]) @ unit(rest[n]).T @ space.M
    p = Still()
    p.R, p.at = {q: turned(n) for q, n in names.items()}, {q: space.back(now[n][:3, 3] / size) for q, n in names.items()}
    p.at["pelvis"] = (p.at["thigh_l"] + p.at["thigh_r"]) / 2
    p.fingers = {q: (p.R[f"hand_{x}"] @ rig.hand[x].own).T @ turned(n) @ way for q, (n, way, x) in fingers.items()}
    for q in rig.parent:                                                           # a rig without neck, collar or toe bones: the part goes with the one above
        if q not in p.R:
            p.R[q], p.at[q] = p.R[rig.parent[q]], p.at[rig.parent[q]] + p.R[rig.parent[q]] @ (rig.pivot[q] - rig.pivot[rig.parent[q]])
    poses.append(p)
    for n, rows in sockets.items():
        now[n] = now[n] if n in now else np.array(D.objects[n].matrix_world)
        rows.append((space.back(now[n][:3, 3] / size), space.M.T @ unit(now[n])))
props = {}
for h in args.held:
    name, bone, x, along, edge, before, behind = h.split(",")
    column = lambda R, q: R[:, "xyz".index(q[-1])] * (-1 if q[0] == "-" else 1)
    R = [np.column_stack([np.cross(column(r, along), column(r, edge)), column(r, along), column(r, edge)]) for _, r in sockets[bone]]
    props[name] = dict(at=np.array([o for o, _ in sockets[bone]]), R=np.array(R), hand=x, kind=name if name.endswith(("sword", "axe", "mace", "staff")) else "sword", size=[float(before), float(behind), 5, 1.2])
events = {k: float(v) for k, v in (e.split("=") for e in args.event)}
Clip.of(rig, poses, fps, props, events, args.loop, action.name).save(args.out)
