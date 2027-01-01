---
name: humanoid-animation-kit
description: Write, check, export and review motion for any humanoid rig from code - walks, runs, weapon blows and combos, two-handed swings, grabs and throws, idles, acting, hero poses, grey cinematic scenes, cloth on bone chains. Use when a task needs new humanoid animation, a fix to a clip that slides, pops, floats or looks weak or stiff, retargeting between rigs, or a check of joint limits, contacts and timing.
---

# Humanoid animation kit

The goal is help with any humanoid animation: new motion, or a finished clip or recording to check, mend or move to another body (`read_clip.py`, below).

New motion is a small Python file: feet, weight, trunk, and what the hands must do and when. The library works out balance, hips, knees and arms inside human joint limits. Blender puts the result on the character, exports it and takes pictures.

You need Blender (made with 5.2) and Python with numpy (Blender brings one: `<blender>/<version>/python/bin/python`). ffmpeg only for video. Everything runs without a window. Below, `blender` and `python` mean those two.

## Set up a character, once
```
blender -b --factory-startup --python scripts/blender/read_rig.py -- hero.fbx --guess rigs/hero.map.json
```
Read that map and correct it (left and right, every spine bone, fingers from root to tip), then
```
blender -b --factory-startup --python scripts/blender/read_rig.py -- hero.fbx rigs/hero.json --map rigs/hero.map.json
```
No character at hand: `make_test_humanoid.py -- out/box.blend`, with `rigs/box_human.map.json`. Unsure whether the kit works here: `python tests/self_test.py --blender <path>` (about 4 minutes).

## Make a clip
1. **Know the motion.** Seconds on the player's screen, contacts, what turns first. No idea: `references/reference-video.md`.
2. **Copy the nearest example** and change it: `examples/README.md`.
3. **Feet, weight and trunk first**, arms after: `references/key-poses.md`.
4. Write, check, bake, look:
```
python my_clip.py rigs/hero.json out/clip.npz
python scripts/tools/check.py out/clip.npz --rig rigs/hero.json
blender -b --factory-startup --python scripts/blender/bake.py -- --out out/clip.blend --actor hero.fbx,rigs/hero.json,out/clip.npz
blender -b --factory-startup out/clip.blend --python scripts/blender/render.py -- pics --rig rigs/hero.json --views front,side,three_quarter,back_quarter --every 2
```
5. Hands near the body (every walk, run and idle): `touch.py`, on his real clothes: `references/checking.md`, 1b.
6. Look at the pictures, large, and name what you see frame by frame. Change **one** thing, go again.
7. Export with `--fbx` or `--glb`, then `check_export.py`, then compare in the engine: `references/unity.md`, others `references/export-and-engines.md`.

## Which page for which task
| Task | Read | Start from |
|---|---|---|
| anything, first time | `references/library.md`, `references/key-poses.md` | `examples/first_clip` |
| walk, run, idle, turn, stairs | `references/walks-and-idles.md` | `examples/walk`, `examples/run` |
| blow, combo, block, hit frames | `references/swings-and-combos.md`, `references/timing-and-weight.md` | `examples/sword_combo`, `examples/cut_thrust` |
| both hands on a weapon | the same, and `references/hands-and-grips.md` | `examples/two_handed` |
| holding, drinking, throwing, casting, bow | `references/hands-and-grips.md` | `examples/first_clip` |
| drawing a weapon, any way of a hand you cannot write | `references/hands-and-grips.md`, "search it" | `examples/draw` |
| check or go on from a finished .fbx, .glb | `references/checking.md`, 1 | `read_clip.py` |
| grab, throw, fall, fight of two | `references/two-people.md` | `examples/throw`, `examples/duel` |
| acting, last pose, menu figure | `references/acting-and-hero-poses.md` | `examples/film/act_*.npz` |
| cape, robe, skirt, hair; skin that breaks | `references/cloth.md` | `rigs/box_human_skirt.cloth.json` |
| seen from the player's eyes | `references/first-person.md` | |
| film scene, cameras, cuts | `references/cinematics.md` | `examples/scene` |
| into Unity | `references/unity.md` | |
| Unreal, Godot, Cascadeur, another rig | `references/export-and-engines.md` | |
| "it looks wrong" | tables of faults in the page for that move, `references/checking.md` | |
| before anybody sees it | `references/checking.md`, `references/review.md` | |

## A clip may be shown when
- [ ] `check.py` passes at the speed the clip is played at (`--speed`), and as what it is meant to be (`--as swipe, reaction, limp, death, calm`): no joint beyond a real body, no unexplained pop, feet creep under .3 cm, loops close.
- [ ] Every contact is at its place at its moment (the example scripts print the distance) and does not stop dead there.
- [ ] For a blow: peak 5-7 times the wind-up; hand, chest and weapon peak together at the hit; after it the weapon only gets slower, and no hold is frozen.
- [ ] You looked at four sides or more, every frame of contacts and landings, and hands and feet close up.
- [ ] Held things are really held (`grip_check.py`): fingers closed round them, and no raised fist with nothing in it.
- [ ] It goes together with the clips the game plays before and after it (`sequence.py idle.npz clip.npz idle.npz`, with the game's own blend times).
- [ ] A weapon in both hands: the way back to the idle was checked from every place a swing can stop (`check.py --back`; in first person with `--eye` too).
- [ ] Every arm was followed by itself through the whole clip, the idle one first: elbow below and beside the shoulder, not in front of the breastbone or out like a wing.
- [ ] You looked at it from the camera it will be seen by.
- [ ] A second agent who did not make it has looked; if it replaces a clip, blind, old against new; a win there is not a pass (`references/review.md`).
- [ ] The person gets a small looping GIF with it (`render.py --gif`), and hears what was not checked.

## Rules that save most rounds
1. **Weight comes from hips, feet and rests**, not from faster arms.
2. **Contrast makes force**: slow, hang, burst, run on, rest.
3. **Never let a hand or weapon stop at the contact.** Goals move through it.
4. **Loose goals all the time, exact goals for an instant.**
5. **When an arm cannot do it, move the body** or the target. Do not loosen the limits.
6. **Solve over the whole clip**, never frame by frame.
7. **Walks: is the upper body free, or held by the player's aim?** Ask, or take free, the default; for a game that aims with the chest write and check with `--aimed` (`references/walks-and-idles.md`). Free arms swing from the shoulder, along the way he goes; ankles pass 13-16 cm apart, and a free chest and head move with every step.
8. Numbers find impossible things, eyes find ugly ones. Use both, numbers first.
9. For two people write the active one and derive the other from him.
10. **Change only what was named**, and compare with the version that was liked.
11. **Every correction from a person becomes three things**: a check that fails the old clip, a rule on the page for that move, and a better default, so that the next first try has it right.
