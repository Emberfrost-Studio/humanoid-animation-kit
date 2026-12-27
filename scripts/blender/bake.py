"""Puts clips (.npz) on characters and exports them.

    blender -b --factory-startup --python bake.py -- --out out/walk.blend --actor character.fbx,rigs/my_rig.json,clips/walk.npz [--actor second...] [--root none|motion|in_place]
            [--fbx out/walk.fbx] [--glb out/walk.glb] [--also clips/idle.npz ...] [--rig_only] [--clip_name A_Walk]
One --actor per person, all in the same scene (a grab, a fight): they share the kit's floor and origin. --also: more clips of the first actor, each an action of its own.
--rig_only: bones without meshes, for an engine that has the character already. --clip_name: what the (first) clip is called there; default: its own name.
Beside the export goes <name>.unity.txt for scripts/unity (every bone's place and turn on every frame, in Unity's axes) and <name>.json: length, events, hand offsets of the weapons, travel speed, and where key bones must be, for checking the import."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *                                                               # noqa: E402,F403


def export_fbx(path, objs):
    for o in C.view_layer.objects:
        o.select_set(False)
    for o in objs:
        o.hide_set(False)
        o.select_set(True)
    C.view_layer.objects.active = objs[0]
    # metres with the axes baked in: scale 1 and no 90 degree turn on the root in Unity and Unreal. No simplification: contacts are exact to the frame. No leaf bones.
    bpy.ops.export_scene.fbx(filepath=os.path.abspath(path), use_selection=True, object_types={"ARMATURE", "MESH"}, apply_unit_scale=True, apply_scale_options="FBX_SCALE_UNITS", bake_space_transform=True,
                             axis_forward="-Z", axis_up="Y", add_leaf_bones=False, primary_bone_axis="Y", secondary_bone_axis="X", armature_nodetype="NULL", use_armature_deform_only=False,
                             bake_anim=True, bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False, bake_anim_use_all_actions=True, bake_anim_force_startend_keying=True, bake_anim_step=1.0,
                             bake_anim_simplify_factor=0.0, path_mode="STRIP")
    print("wrote", path)


def in_unity(obj, name, clip):
    """Lines for scripts/unity/HumanoidClips.cs: every bone on every frame as Unity has it: metres, axes (-x, z, -y); the turn is the one since the rest pose, so it does not depend on how a program lays its bone axes."""
    A, W = np.array([[-1., 0, 0], [0, 0, 1], [0, -1, 0]]), np.array(obj.matrix_world)
    unit = lambda M: M[:3, :3] / np.linalg.norm(M[:3, :3], axis=0)
    rest = {b.name: unit(W @ np.array(b.matrix_local)) for b in obj.data.bones}
    frames = [f"clip\t{name}\t{'loop' if clip.loop else 'once'}\t{(len(clip) - 1) / clip.fps:.6f}", *(f"event\t{k}\t{v:.6f}" for k, v in clip.events.items())]
    frames += ["\t".join(["rest", b.name, *(f"{float(x):.6f}" for x in A @ (W @ np.array(b.matrix_local))[:3, 3])]) for b in obj.data.bones]
    for f in range(len(clip)):
        C.scene.frame_set(f)
        rows = []
        for b in obj.pose.bones:
            M = W @ np.array(b.matrix)
            q = quaternion(A @ unit(M) @ rest[b.name].T @ A.T)
            rows.append("\t".join(["bone", b.name, *(f"{float(x):.7f}" for x in (*(A @ M[:3, 3]), q[1], q[2], q[3], q[0]))]))
        frames += [f"frame\t{f / clip.fps:.6f}", *rows]
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--actor", action="append", required=True), ap.add_argument("--also", nargs="*", default=[]), ap.add_argument("--out"), ap.add_argument("--fbx"), ap.add_argument("--glb")
    ap.add_argument("--rig_only", action="store_true"), ap.add_argument("--clip_name")
    ap.add_argument("--root", choices=("none", "motion", "in_place"), default="none"), ap.add_argument("--armature")
    args = ap.parse_args(argv())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    info, unity, last, rigs = {}, {}, 0, []
    for k, spec in enumerate(args.actor):
        character, rig_path, *clips = spec.split(",")
        space, obj = Space(rig_path), bring(character, args.armature, f"Actor{k + 1}" if len(args.actor) > 1 else None)
        rigs.append(obj)
        tag = f"{obj.name}_" if len(args.actor) > 1 else ""
        for path in clips + (args.also if k == 0 else []):
            clip = Clip.load(path)
            action = bake(obj, space, clip, args.clip_name if args.clip_name and path == clips[0] and k == 0 else tag + clip.name, args.root)
            if path == clips[0]:
                shown = action
                bake_props(space, clip, tag)
                last = max(last, len(clip) - 1)
                C.view_layer.update()
            C.scene.frame_set(0)
            row = dict(frames=len(clip), fps=clip.fps, seconds=round((len(clip) - 1) / clip.fps, 4), loop=clip.loop, events=clip.events, planted={f: [bool(x) for x in v] for f, v in clip.down.items()})
            checks = []
            for f in sorted({0, (len(clip) - 1) // 3, 2 * (len(clip) - 1) // 3, len(clip) - 1}):
                C.scene.frame_set(f)
                checks.append(dict(frame=f, **{n: [round(x, 5) for x in (obj.matrix_world @ obj.pose.bones[space.map[p][s] if s else space.map[p]].matrix).translation]
                                               for n, p, s in (("pelvis", "pelvis", ""), ("head", "head", ""), ("hand_l", "hand", "l"), ("hand_r", "hand", "r"), ("foot_l", "foot", "l"), ("foot_r", "foot", "r"))}))
            row["bones_at"] = checks
            if path == clips[0]:
                row["held"] = hand_offsets(space, clip, obj)
            info[action.name] = row
            unity[action.name] = in_unity(obj, action.name, clip)
            print(f"baked {action.name}: {len(clip)} frames on {obj.name}")
        obj.animation_data.action = shown
    C.scene.frame_start, C.scene.frame_end = 0, last
    C.scene.frame_set(0)
    for path in filter(None, (args.out, args.fbx, args.glb)):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    base = next(p for p in (args.fbx, args.glb, args.out) if p)
    json.dump(info, open(os.path.splitext(base)[0] + ".json", "w"), indent=1)
    if args.fbx:
        for name, lines in unity.items():
            many = "" if len(unity) == 1 else "." + name                          # one file a clip
            open(os.path.splitext(args.fbx)[0] + many + ".unity.txt", "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    if args.out:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.out))
        print("wrote", args.out)
    if args.fbx or args.glb:
        objs = [o for r in rigs for o in [r, *([] if args.rig_only else r.children_recursive)]]
        for r in rigs:
            r.animation_data.action = None
            for b in r.pose.bones:
                b.matrix_basis.identity()
        for a in [a for a in D.actions if a.name not in info]:                     # the props' own: the engine hangs the real weapon on the hand
            D.actions.remove(a)
        if args.fbx:
            export_fbx(args.fbx, objs)
        if args.glb:
            for r in rigs:
                r.animation_data.action = D.actions[next(iter(info))]
            for o in C.view_layer.objects:
                o.select_set(o in objs)
            bpy.ops.export_scene.gltf(filepath=os.path.abspath(args.glb), use_selection=True, export_animation_mode="ACTIONS", export_force_sampling=True, export_optimize_animation_size=False)
            print("wrote", args.glb)


main()
