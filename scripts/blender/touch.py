"""How near the hands and forearms come to the body and what it wears, by the real meshes, every frame. check.py only knows bones with a thickness: it cannot see a thumb on a trouser leg.

    blender -b baked.blend --python touch.py -- --rig rig.json [--need 1.5] [--shape defaultHeavy=1] [--every 1] [--only legs] [--around]
baked.blend comes from bake.py. Bake the same clip onto the bulkiest clothes it will be worn with, too. --need: the air it asks for, cm. --only legs: leaves out what hangs on spine, neck and head.
--around: for arms held before the chest or over the shoulder. Without it everything is measured from his side, which is right for hanging arms (it finds a hand under a hip plate) and wrong for a forearm in front of the ribs.
Under 0 the hand is inside, and the number is how far it has to go out sideways. Fails (exit code 1) under --need. A hand laid on purpose on a hip fails as well: read the time and the bone."""
import argparse
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, D, Space, argv                                               # noqa: E402

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def parts_of(obj, space):
    """{bone: "hand_l", "forearm_l", "arm" (the rest of an arm), "legs" or "body"}"""
    m, out = space.map, {}
    start = {m["pelvis"]: "legs", m["spine"][0]: "body"}
    for s in "lr":
        start.update({m["thigh"][s]: "legs", m["upperarm"][s]: "arm", m["forearm"][s]: f"forearm_{s}", m["hand"][s]: f"hand_{s}"})
    def walk(b, part):
        part = start.get(b.name, part)
        out[b.name] = part
        for c in b.children:
            walk(c, part)
    for b in obj.data.bones:
        if b.parent is None:
            walk(b, "legs")
    return out


def weights(o, parts):
    """For each corner of the mesh the part that holds it most, and the bone."""
    names = {g.index: g.name for g in o.vertex_groups}
    part, bone = [], []
    for v in o.data.vertices:
        share, best = {}, (0, "")
        for g in v.groups:
            n = names.get(g.group)
            if n in parts and g.weight > 0:
                share[parts[n]] = share.get(parts[n], 0) + g.weight
                best = max(best, (g.weight, n))
        part.append(max(share, key=share.get) if share else ""), bone.append(best[1])
    return np.array(part), np.array(bone)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--rig", required=True), ap.add_argument("--need", type=float, default=1.5), ap.add_argument("--every", type=int, default=1), ap.add_argument("--only"), ap.add_argument("--shape", action="append", default=[]), ap.add_argument("--around", action="store_true")
    args = ap.parse_args(argv())
    space = Space(args.rig)
    obj = max((o for o in D.objects if o.type == "ARMATURE" and space.map["pelvis"] in o.data.bones), key=lambda o: len(o.data.bones))
    parts = parts_of(obj, space)
    left, up, ahead = (Vector(space.turn(np.eye(3)) @ space.M[:, k]) for k in range(3))
    meshes = []
    for o in obj.children_recursive:
        if o.type == "MESH" and any(m.type == "ARMATURE" for m in o.modifiers):
            for k in args.shape:
                n, v = k.split("=")
                for b in o.data.shape_keys.key_blocks if o.data.shape_keys else ():
                    if b.name.split(".")[-1] == n:
                        b.value = float(v)
            meshes.append((o, *weights(o, parts)))
    if not meshes:
        sys.exit("no mesh hangs on that rig")
    part, bone = np.concatenate([p for _, p, _ in meshes]), np.concatenate([b for *_, b in meshes])
    against = np.isin(part, ("legs",) if args.only == "legs" else ("legs", "body"))
    frames = range(C.scene.frame_start, C.scene.frame_end + 1, args.every)
    fps, cm = C.scene.render.fps / C.scene.render.fps_base, space.scale
    gaps = {f"{n}_{s}": [] for n in ("hand", "forearm") for s in "lr"}
    for f in frames:
        C.scene.frame_set(f)
        deps, V, T, first = C.evaluated_depsgraph_get(), [], [], 0
        for o, *_ in meshes:
            e = o.evaluated_get(deps)
            me = e.to_mesh()
            if len(me.vertices) != len(o.data.vertices):
                sys.exit(f"{o.name}: a modifier changes its corners; switch it off first")
            v, me_t = np.empty(len(me.vertices) * 3), me.loop_triangles
            me.vertices.foreach_get("co", v)
            t = np.empty(len(me_t) * 3, int)
            me_t.foreach_get("vertices", t)
            W = np.array(e.matrix_world)
            V.append(v.reshape(-1, 3) @ W[:3, :3].T + W[:3, 3]), T.append(t.reshape(-1, 3) + first)
            first += len(me.vertices)
            e.to_mesh_clear()
        V, T = np.concatenate(V), np.concatenate(T)
        hers = T[against[T].all(1)]
        for name, row in gaps.items():
            P = V[part == name]
            if not len(P):
                continue
            lo, hi = P.min(0) - 15 / cm, P.max(0) + 15 / cm                        # only what is near: a tree of the whole man each frame is slow
            near = hers[((V[hers] > lo) & (V[hers] < hi)).all(2).any(1)]
            if not len(near):
                row.append((15., ""))
                continue
            tree, best = BVHTree.FromPolygons(V.tolist(), near.tolist()), (15., "")
            sides = [left * (1 if name[-1] == "l" else -1)] + ([ahead, -ahead, up] if args.around else [])
            for p in P.tolist():
                p = Vector(p)
                _, _, i, d = tree.find_nearest(p, 15 / cm)
                if i is None:
                    continue
                if d < 5 / cm:
                    # seen from his side, something of the body lies over the point: it is under or in that. Works for thin plates, too. With --around it must lie under something from every side
                    over = [tree.ray_cast(p + out * 15 / cm, -out, 15 / cm)[2:] for out in sides]
                    if all(j is not None for j, _ in over):
                        i, d = max(over, key=lambda x: x[1])
                        d -= 15 / cm
                if d * cm < best[0]:
                    best = (d * cm, bone[near[i][0]])
            row.append(best)
    bad = 0
    for name, row in gaps.items():
        if not row:
            continue
        g = np.array([x for x, _ in row])
        i, under = int(g.argmin()), g < args.need
        bad += under.any()
        print(f"  {'left' if name[-1] == 'l' else 'right'} {name[:-2]:<8} nearest {g[i]:5.1f} cm at {frames[i] / fps:.2f} s, by {row[i][1] or 'nothing'}; under {args.need:g} cm {under.mean():.0%} of the time, inside {(g < 0).mean():.0%}")
        print("      each tenth of the clip: " + " ".join(f"{x.min():.1f}" for x in np.array_split(g, 10)))
    print(f"touch: {'FAILED: ' + str(int(bad)) + ' of ' + str(len(gaps)) + ' come too near' if bad else 'passed'}")
    sys.exit(bool(bad))


main()
