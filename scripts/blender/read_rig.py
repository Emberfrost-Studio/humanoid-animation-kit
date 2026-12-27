"""Reads any humanoid armature and writes the rig file the motion library works from.

    blender -b --factory-startup --python read_rig.py -- character.fbx|.glb|.blend rigs/my_rig.json --map rigs/my_map.json [--armature Name]
    blender -b --factory-startup --python read_rig.py -- character.fbx --guess rigs/my_map.json        writes a first map from the bone names: READ IT and fix it

The map says which bone is which part, in the rig's own bone names (see rigs/box_human.map.json):
  pelvis, spine [list, bottom to top; the last one carries the collar bones], neck [list], head,
  clavicle, upperarm, forearm, hand, thigh, calf, foot, toe: {"l": bone, "r": bone}; thumb, index, middle, ring, pinky: {"l": [3 bones], "r": [3 bones]};
  forearm_twist, upperarm_twist (optional): {"l": [bones], "r": [bones]}; root (optional): the bone that carries root motion.
Left out parts are allowed for clavicle, toe, fingers and twist bones. The character must stand in its rest pose, feet flat, arms anywhere from hanging to a T."""
import argparse
import json
import os
import re
import sys

import bpy
from mathutils import Vector

REF_LEG = 80.6                                    # hak/body.py
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def open_character(path, armature=None):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path))
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        {".fbx": lambda: bpy.ops.import_scene.fbx(filepath=path), ".glb": lambda: bpy.ops.import_scene.gltf(filepath=path), ".gltf": lambda: bpy.ops.import_scene.gltf(filepath=path)}[ext]()
    rigs = [o for o in bpy.data.objects if o.type == "ARMATURE" and (armature is None or o.name == armature)]
    if not rigs:
        sys.exit("no armature found")
    rig = max(rigs, key=lambda o: len(o.data.bones))
    if rig.animation_data:
        rig.animation_data.action = None
    for b in rig.pose.bones:
        b.matrix_basis.identity()
    bpy.context.view_layer.update()
    return rig


def guess(names):
    """A first map from usual bone names (Unreal, Unity, Rigify and "mixamorig:"-like names, this kit's test humanoid)."""
    out, low = {}, {n: re.sub(r"^(mixamorig\d*:|def-|bip0?0?1[ _]?|.*:)", "", n.lower()) for n in names}

    def side(n):
        s = low[n]
        return "l" if re.search(r"(^|[^a-z])l([^a-z]|$)|left", s) else "r" if re.search(r"(^|[^a-z])r([^a-z]|$)|right", s) else ""

    def find(pattern, s=None, skip="twist|roll|ik|attach|nub|end|pole|ctrl|target|skirt|prop"):
        return [n for n in names if re.search(pattern, low[n]) and not re.search(skip, low[n]) and (s is None or side(n) == s)]
    number = lambda n: [int(x) for x in re.findall(r"\d+", low[n])] or [0]
    first = lambda l: l[0] if l else None
    out["root"] = first([n for n in names if low[n] in ("root", "armature", "reference")])
    out["pelvis"] = first(find(r"pelvis|hips?$|hips", ""))
    out["spine"] = find(r"spine|waist|ribs|chest|abdomen|torso", "")
    out["neck"], out["head"] = find(r"neck", ""), first(find(r"^head$|skull|head", "", "twist|top|end|nub|attach|eye|jaw"))
    for part, pattern in dict(clavicle=r"clavicle|collar|shoulder", upperarm=r"upper_?arm|uparm|(left|right)arm$|arm_?stretch", forearm=r"fore_?arm|lower_?arm|elbow", hand=r"hand$|hand[^a-z]|wrist", thigh=r"thigh|up_?leg|upper_?leg",
                              calf=r"calf|shin|(left|right)leg$|lower_?leg|knee", foot=r"foot|ankle", toe=r"toe|ball").items():
        out[part] = {s: first(find(pattern, s, "twist|roll|ik|attach|nub|end|pole|thumb|index|middle|ring|pinky|prop")) for s in "lr"}
    for f in FINGERS:
        out[f] = {s: sorted(find(f if f != "pinky" else "pinky|little", s), key=number)[:3] for s in "lr"}
    out["forearm_twist"] = {s: find(r"(fore|lower)_?arm.*(twist|roll)|(twist|roll).*(fore|lower)_?arm", s, "ik") for s in "lr"}
    out["upperarm_twist"] = {s: find(r"upper_?arm.*(twist|roll)|(twist|roll).*upper_?arm", s, "ik") for s in "lr"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("character"), ap.add_argument("out", nargs="?"), ap.add_argument("--map"), ap.add_argument("--guess"), ap.add_argument("--armature"), ap.add_argument("--name")
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1:])
    rig = open_character(args.character, args.armature)
    if args.guess:
        m = guess([b.name for b in rig.data.bones])
        json.dump(m, open(args.guess, "w"), indent=1)
        print("the skeleton:")
        todo = [(b, 1) for b in reversed(rig.data.bones) if not b.parent]
        while todo:
            b, deep = todo.pop()
            print("  " * deep + b.name)
            todo += [(c, deep + 1) for c in reversed(b.children)]
        print(json.dumps(m, indent=1), f"\nwrote {args.guess}: check every line against the skeleton, then run again with --map")
        return
    m = json.load(open(args.map))
    W, bones = rig.matrix_world, rig.data.bones
    for n in [x for v in m.values() if v for x in (v if isinstance(v, list) else [v] if isinstance(v, str) else [y for z in v.values() if z for y in (z if isinstance(z, list) else [z])])]:
        if n not in bones:
            sys.exit(f"the map names a bone that is not there: {n}")
    head, tail = lambda n: W @ bones[n].head_local, lambda n: W @ bones[n].tail_local
    # which way it stands: up from the hips to the head, left from hip to hip, snapped to the nearest axes
    snap = lambda v: Vector([(1 if v[i] > 0 else -1) if i == max(range(3), key=lambda k: abs(v[k])) else 0 for i in range(3)])
    up, left = snap(head(m["head"]) - head(m["pelvis"])), snap(head(m["thigh"]["l"]) - head(m["thigh"]["r"]))
    ahead = left.cross(up)
    to = lambda p: [p.dot(left), p.dot(up), p.dot(ahead)]
    J = {"pelvis_bone": head(m["pelvis"]), "head": head(m["head"])}
    J |= {f"spine_{i}": head(n) for i, n in enumerate(m["spine"], 1)} | {f"neck_{i}": head(n) for i, n in enumerate(m.get("neck") or [], 1)}
    if not m.get("neck"):
        print("no neck bone: the head hangs on the chest")
    for s in "lr":
        for part in ("upperarm", "forearm", "hand", "thigh", "calf", "foot"):
            J[f"{part}_{s}"] = head(m[part][s])
        J[f"clavicle_{s}"] = head(m["clavicle"][s]) if (m.get("clavicle") or {}).get(s) else J[f"upperarm_{s}"].copy()
        for f in FINGERS:
            three = (m.get(f) or {}).get(s) or []
            for i, n in enumerate(three, 1):
                J[f"{f}_{i}_{s}"] = head(n)
            if three:
                last, k = bones[three[-1]], next((c for c in bones[three[-1]].children), None)
                J[f"{f}_tip_{s}"] = W @ (k.head_local if k else last.tail_local)
                before = J[f"{f}_{len(three) - 1}_{s}"] if len(three) > 1 else J[f"hand_{s}"]
                line, end = (J[f"{f}_{len(three)}_{s}"] - before), J[f"{f}_tip_{s}"] - J[f"{f}_{len(three)}_{s}"]
                if end.length < 1e-4 or end.normalized().dot(line.normalized()) < .5:             # some files give a leaf bone a meaningless tail
                    J[f"{f}_tip_{s}"] = J[f"{f}_{len(three)}_{s}"] + line * .8
    # floor, soles, top of the head: from the skinned mesh where there is one
    dg, groups = bpy.context.evaluated_depsgraph_get(), {}
    for o in bpy.data.objects:
        if o.type == "MESH" and any(x.type == "ARMATURE" and x.object == rig for x in o.modifiers) or (o.type == "MESH" and o.parent == rig):
            names = {g.index: g.name for g in o.vertex_groups}
            for v in o.data.vertices:
                g = max(v.groups, key=lambda g: g.weight, default=None)
                b = names.get(g.group) if g else o.parent_bone or None
                if b:
                    groups.setdefault(b, []).append(o.matrix_world @ v.co)
    leg = (J["calf_l"] - J["thigh_l"]).length + (J["foot_l"] - J["calf_l"]).length
    feet = [p for s in "lr" for n in (m["foot"][s], (m.get("toe") or {}).get(s)) if n for p in groups.get(n, [])]
    floor = min((p.dot(up) for p in feet), default=min(J["foot_l"].dot(up), J["foot_r"].dot(up)) - .09 * leg)
    for s in "lr":
        foot, toe = J[f"foot_{s}"], (m.get("toe") or {}).get(s)
        ball = head(toe) if toe else foot + ahead * .15 * leg - up * (foot.dot(up) - floor - .025 * leg)
        J[f"toe_{s}"] = ball
        way = (ball - foot) - up * (ball - foot).dot(up)
        way.normalize()
        mine = groups.get(m["foot"][s], []) + (groups.get(toe, []) if toe else [])
        back, front = min(((p - foot).dot(way) for p in mine), default=-.065 * leg), max(((p - ball).dot(way) for p in mine), default=.10 * leg)
        J[f"heel_{s}"] = foot + way * (min(back, -.03 * leg) * .85) - up * (foot.dot(up) - floor)
        J[f"toe_tip_{s}"] = ball + way * max(front, .05 * leg) - up * (ball.dot(up) - floor)
    top = max((p.dot(up) for p in groups.get(m["head"], [])), default=J["head"].dot(up) + .26 * leg)
    J["head_tip"] = J["head"] + up * max(top - J["head"].dot(up), .15 * leg)
    J["pelvis"] = J["pelvis_bone"]
    scale = REF_LEG / leg                                      # kit cm per Blender unit (metre)
    mid = (J["thigh_l"] + J["thigh_r"]) / 2
    out = {n: [round(x * scale, 4) for x in to(p - left * mid.dot(left) - ahead * mid.dot(ahead) - up * floor)] for n, p in J.items()}
    pull = [n for n in ("upperarm", "forearm", "hand", "thigh", "calf", "foot") if abs(out[f"{n}_l"][0] + out[f"{n}_r"][0]) > 2 or abs(out[f"{n}_l"][1] - out[f"{n}_r"][1]) > 2]
    if pull:
        print("NOTE: left and right differ in the rest pose at", pull, "- a leftover pose, or a map mistake?")
    if out["foot_l"][0] < 0:
        sys.exit("left and right are swapped in the map")
    json.dump(dict(name=args.name or rig.name, scale=scale, axes=dict(left=list(left), up=list(up), ahead=list(ahead)), origin=list(left * mid.dot(left) + ahead * mid.dot(ahead) + up * floor), map=m, joints=out), open(args.out, "w"), indent=1)
    print(f"wrote {args.out}: legs {leg:.3f} m, 1 kit cm = {1 / scale * 100:.3f} real cm; it looks along {tuple(int(x) for x in ahead)}, {len(m['spine'])} spine and {len(m.get('neck') or [])} neck bones")


if __name__ == "__main__":
    main()
