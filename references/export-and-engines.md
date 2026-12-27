# Export, import, other engines, other tools

## Out of Blender
`bake.py --fbx out/x.fbx` or `--glb out/x.glb`. What it does, and why, if you must do it elsewhere:
- Every bone keyed on every frame, simplification 0, no NLA, no leaf bones, only the wanted actions in the file.
- Metres, scale 1, axes baked in (`-Z` forward, `Y` up), so that no root arrives turned by 90 deg or scaled by .01.
- Quaternion signs continuous from frame to frame, or an engine turns the long way round between two keys.
- `--root`: `none` = the hips carry all travel (film, attacks on the spot); `motion` = a root bone, or the object if there is none, takes the level travel (engine root motion); `in_place` = the travel is taken off and its speed printed (walk and run clips moved by game code).
- Beside the export goes a `.json`: length, loop, events, planted feet, travel, where weapons sit in the hand, and **where key bones must be at four frames**.
- `check_export.py out/x.fbx --rig rig.json` brings the file back and compares: within .01 mm on the test rig.

Hidden objects are skipped by selection-based exporters without a word. Importing another FBX can change the scene's frame rate: set it again.

## Unity (used here: 6000.3, Unity 6.3)
The tested way in, step by step, with a check of every bone: [unity.md](unity.md). It does not go through the `.fbx`. If you import the `.fbx` or `.glb` yourself:
- **Rig: Generic, not Humanoid**, when clip and character share a skeleton. Humanoid converts to muscle values: hands leave the weapon by centimetres and feet slide. Use Humanoid only to share clips between different skeletons, with IK on hands and feet, and check contacts again. Better: play the kit's `.npz` onto the other rig with `bake.py`.
- Animation compression off (or compare hands and feet after switching it on). Loop Pose off: the clip already closes. Loop Time only for loops.
- Bone paths must match exactly; a converter's extra root prefix makes a clip that moves nothing. A file with only a rig may lose its top bone unless "Preserve Hierarchy" is on.
- Do not call `EnsureQuaternionContinuity` on a finished clip: it re-smooths tangents, and a weapon was seen 9 cm off its path. Fix the signs yourself.
- One state a clip, played by name from code, with 0 s blend where the poses match. A layer for a prop (a bow) needs a mask with only the prop's bones, or it freezes the whole body.
- **Accept it by numbers**: compare the bones' world places in the engine with the `.json` at its four frames; under 1 cm for everything, 1 mm for hands on weapons. Unity's axes from Blender's: (-x, z, -y).
- Then look at it through the engine's own animator, with rates, blends and head aim. Sampling the bare clip hides what those change.

## Other engines (known facts, not tested here)
| | |
|---|---|
| Unreal | centimetres, Z up, character looks along +X; wants one root bone at the floor; import at 30 or 60 fps exactly; check that the skeleton's reference pose is this rig's rest pose; root motion is a switch on the clip; Control Rig or two-bone IK for the second hand |
| Godot | use the `.glb`; Y up, metres, models look along +Z by convention there; looping is set in the import dock; root motion is a track setting of the AnimationTree |
| three.js, web | use the `.glb`; names of clips are kept; `AnimationMixer` |

The same test holds everywhere: four frames, six bones, numbers.

## Onto another character
A clip stores each part's turn in **anatomical** axes, not in bone axes. `bake.py --actor other.fbx,other.json,clip.npz` plays it on another skeleton: different names, rest pose, size, number of spine bones. Lengths scale with the legs. What to check afterwards: hands that touch something (arms of another length), both hands on one weapon, a wide body whose arms now cut the trunk. For exact contacts run the authoring script again with the new rig file; that takes seconds and solves the contact on that body.

Rig maps for common bone names are guessed by `read_rig.py --guess`. Read and correct the guess: wrong left/right and a forgotten spine bone are the usual faults.

## Cascadeur (used here: 2026.2.3)
A keyframe program with physics helpers. It can be used beside the kit; nothing in the kit needs it.
- Good for: a person posing by hand, cleaning one clip, looking at a centre of mass. For motion that is already solved, its automatic physics changed almost nothing on a finished walk and lifted a hand by 7 cm.
- Points are the masters, boxes the rotations. Fingers take *local* rotations. Write one key a frame, linear, in batches, and read some back.
- Its retargeting needs a paid tier. Way round: rig the same skeleton (same names and rest pose) and transfer by name.
- On the way back into Blender set the FBX importer's animation offset to 0; the default shifts everything by a frame.
- Save every try under a new name.

## Blender itself
Written for and tested with 5.2 LTS. Workbench pictures need a graphics card or a software driver even with `-b`. Blender's own Python brings numpy; use it when your system's Python has none: `<blender>/<version>/python/bin/python`.
