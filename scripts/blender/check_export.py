"""Did the export arrive? Imports an .fbx or .glb that bake.py wrote and compares key bones with the .json beside it.

    blender -b --factory-startup --python check_export.py -- out/walk.fbx --rig rigs/my_rig.json

An .unity.txt beside an .fbx is compared the same way. It proves the file, not your engine: do the same comparison there (for Unity HumanoidClips.Check does it; the .json holds the bones' world places at four frames; mind the engine's axes)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *                                                               # noqa: E402,F403

ap = argparse.ArgumentParser()
ap.add_argument("file"), ap.add_argument("--rig", required=True)
args = ap.parse_args(argv())
bpy.ops.wm.read_factory_settings(use_empty=True)
info, m = json.load(open(os.path.splitext(args.file)[0] + ".json")), json.load(open(args.rig))["map"]
s = C.scene
s.render.fps = next(iter(info.values()))["fps"]
(bpy.ops.import_scene.fbx if args.file.endswith(".fbx") else bpy.ops.import_scene.gltf)(filepath=os.path.abspath(args.file))
rigs = [o for o in D.objects if o.type == "ARMATURE"]
names = {"pelvis": m["pelvis"], "head": m["head"], **{f"{p}_{x}": m[p][x] for p in ("hand", "foot") for x in "lr"}}
bad = 0
for clip, row in info.items():
    action = next((a for a in D.actions if clip in a.name), None)
    if action is None:
        print(f"{clip}: no such action in the file"); bad += 1
        continue
    rig = next((r for r in rigs if clip.startswith(r.name.split(".")[0] + "_")), rigs[0])
    rig.animation_data_create().action = action
    if hasattr(rig.animation_data, "action_slot") and action.slots:
        rig.animation_data.action_slot = next((x for x in action.slots if rig.name in x.name_display), action.slots[0])
    a, worst = action.frame_range[0], 0
    for want in row["bones_at"]:
        s.frame_set(round(a + want["frame"]))
        worst = max(worst, max((Vector(want[k]) - (rig.matrix_world @ rig.pose.bones[b].matrix).translation).length for k, b in names.items()))
    length = action.frame_range[1] - a + 1
    ok = worst < .002 and round(length) == row["frames"]
    bad += not ok
    print(f"{clip}: {length:.0f} of {row['frames']} frames, bones at most {worst * 1000:.2f} mm off {'ok' if ok else '  <-- WRONG'}")
    many = os.path.splitext(args.file)[0] + ("" if len(info) == 1 else "." + clip) + ".unity.txt"
    if args.file.endswith(".fbx") and os.path.exists(many):
        frames, turns = [], []
        for w in (line.rstrip("\n").split("\t") for line in open(many, encoding="utf-8")):
            if w[0] == "frame":
                frames.append({})
            elif w[0] == "bone":
                x, y, z = map(float, w[2:5])
                frames[-1][w[1]] = Vector((-x, -z, y))                             # back from Unity's axes
                turns.append(sum(float(v) ** 2 for v in w[5:9]))
        far = max((Vector(want[k]) - frames[want["frame"]][b]).length for want in row["bones_at"] for k, b in names.items())
        ok = len(frames) == row["frames"] and far < .0005 and max(abs(q - 1) for q in turns) < 1e-4 and all(len(f) == len(rig.data.bones) for f in frames)
        bad += not ok
        print(f"{clip}, for Unity: {len(frames)} of {row['frames']} frames, bones at most {far * 1000:.2f} mm off {'ok' if ok else '  <-- WRONG'}")
sys.exit(1 if bad else 0)
