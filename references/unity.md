# Into Unity

Tested in Unity 6.3 (6000.3), Generic rig: a looping walk on a clothed character with 88 bones. Every bone on every frame within .03 cm and .25 deg of Blender, loop seam .001 cm, standing feet creep under .4 cm.

## Do this
```
blender -b --factory-startup --python scripts/blender/bake.py -- --out out/w.blend --fbx out/A_Walk.fbx --rig_only --clip_name A_Walk --root in_place --actor hero.fbx,rigs/hero.json,out/walk.npz
blender -b --factory-startup --python scripts/blender/check_export.py -- out/A_Walk.fbx --rig rigs/hero.json
```
Unity needs only `out/A_Walk.unity.txt` from that: each bone's place and turn since the rest pose, every frame, in Unity's axes. The `.fbx` is for other programs. Write down the speed `--root in_place` prints: the game moves the character by exactly that.

Then `scripts/unity/HumanoidClips.cs`, three methods: `Import` for a new clip, `Replace` (same arguments) for a new version of one that is in the project, `Check` for both. With Unity's pipeline package, nothing is added to the project and nothing recompiles:
```
unity command script run --file <kit>/scripts/unity/HumanoidClips.cs --entry HumanoidClips.Import --args '["C:/out/A_Walk.unity.txt","Assets/Hero.prefab","","Assets/Clips/A_Walk.anim",""]'
unity command script run --file <kit>/scripts/unity/HumanoidClips.cs --entry HumanoidClips.Check --args '["Assets/Clips/A_Walk.anim","Assets/Hero.prefab","","C:/out/A_Walk.unity.txt",1.0,"foot_l,foot_r"]'
```
Without it: put the file into an `Editor` folder and call both from a menu item.
- Third value: the object that holds the Animator **in the game**. Clip paths start below it. `""` takes the prefab's own Animator. Look at a clip that works in your project: its first path tells you (`root/pelvis` = the parent of `root`).
- Last value of Import: the method of your footstep script, or `""`. Last two of Check: metres a second, and the foot bones.
- Import never overwrites a clip; `Replace` does, and keeps its file, id and events.
- Not in Play mode.

**Every line of Check must say ok.** Bones that sit elsewhere on your character at rest (sockets for gear, another body) are named and only their turn is compared. A long list there means another body: look at hands and feet.

## What goes wrong otherwise
| Seen | Cause |
|---|---|
| hips 90 m up, feet the same | an `.fbx` with only a rig keeps centimetres in its bones; the metre scale sits on an object that the clip leaves out |
| hands and weapon sockets turned by 180 deg | Blender writes its own bone axes; copying local curves onto the original skeleton does not fit. Only turns since the rest pose carry over |
| nothing moves, no error | clip paths start at another object than the Animator |
| hands leave the weapon, feet slide | Humanoid rig, key reduction, or Loop Pose |
| a class read with `JsonUtility` is empty, no error | the script was compiled in memory; plain text lines work |
| a photo script shows the same pose every time | skinned meshes are refreshed once an editor frame: `BakeMesh` for each picture, and throw the first picture away (it may use the coarsest mesh level) |
| the free arm is dragged to the weapon, perhaps across the player's view | the game pins the second hand to a marker bone on the weapon, and the clip keys that marker as if the hand held the grip all the time. Key it in every frame with the weapon's real place seen from that hand; film the player's view with the game's own arm step on |
| chest and head never move, whatever the clip does | an aim rig at full weight hides what a clip does with chest and head (`check.py --aimed` says "pinned" for a clip filmed that way). Judge both on the clip itself; under such a rig only the shoulders, arms and the rise and fall of the body are seen, so give those enough. A turn of chest and head there has to be added on top of the aim, in the game |
| twisted at a blend with other clips | not the clip: look at the blend, layers and masks in the game |
| the weapon jumps when the next action cuts into a hanging follow-through | the usual short crossfade (.06 s) moved the blade 40-45 cm in one frame at 60. Blend softer, but only as long as the next line allows |
| a block counts as up, or a hit window opens, while the blade is still somewhere else | the blend out of the hang was too soft: the sword was 66-120 cm from its block, and up to 54 cm off in a fast swing. The next action must be at full weight before its window opens: crossfade and layer both, divided by the action's speed, for early and late presses. `blends.hand_over()` gives the cm left, which must be 0. What worked, at normal speed: a swing that hits from .8 s on alone after .37 s, a block after .2 s. Where little of the hang is left when the key is pressed, that little leaves faster: crossfade = time × share / (1 - share), at most the time itself, or it grows again while the layer comes up. Of 72 cases (swing and block, three speeds, three hangs, early to late presses) 45 were more than 2 cm off before, none after; the blade's largest step stayed near that of the same action out of the idle |
| the player is slower since the follow-through hangs | the way home and the moment the next action may start are two numbers: keep them apart. Bake the way home as a piece of its own at the clip's end, not blended to the idle, and let the layer's weight do that blend |
| a clip played backward shows its first pose for a moment | its speed ran down to 0 and `normalizedTime` came out negative. It came and went with the frame rate (240 and 1000 a second yes; 30, 60, 144, 500, 1600 no): clamp the time yourself |

## After the numbers
Film it in Unity from four sides beside the Blender film, with a striped floor that passes at the clip's speed: a sliding foot shows at once. Then look at it in the game, through your own controller: rates, blends, masks and head aim are not in these checks.
