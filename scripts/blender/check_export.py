"""Did the export arrive? Imports an .fbx or .glb that bake.py wrote and compares key bones with the .json beside it.

    blender -b --factory-startup --python check_export.py -- out/walk.fbx --rig rigs/my_rig.json

It proves the file, not your engine: do the same comparison there (the .json holds the bones' world places at four frames; mind the engine's axes)."""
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
sys.exit(1 if bad else 0)
