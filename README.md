# Humanoid Animation Kit

**A kit that AI agents can use to help with any humanoid animation: making it, fixing it, checking it, and getting it onto a character and into a game.**

## The goal
Whatever a humanoid has to do, in a game or a film, an agent with this kit should be able to help with it: write the motion from nothing, or take a finished animation or a recording, find what is wrong with it, mend it and move it to another body. Every fault a person points out becomes a check, a rule and a better default, so that the next animation does not have it.

It is not there yet. This is where it stands:

| Strong today | Works, less proven | Weak or missing |
|---|---|---|
| melee weapons: swings, combos, two-handed blows, weapon draws, grips | runs; sideways and backward walks, at one quick pace | crouched walks, jumps, climbing |
| the way from a swing back to the idle, and into the next action | grabs, throws and fights of two, with a simulated victim | blocks, hit reactions, bows, spell casts: no examples yet |
| walks straight ahead | acting and hero poses | faces, uneven ground |
| finding faults: pops, locked arms, sliding feet, joints past their limits | one clip on bodies of other sizes and bone names | motion capture: a recording saved as .fbx or .glb should go in like any finished clip, but none has been tried |
| what the player sees in first person | grey films, cloth on bone chains; Unity | Unreal, Godot, macOS, Linux: not tested |

Created for the game **Emberfrost**, a first-person fantasy arena and dungeon game, by Emberfrost Studio. Emberfrost is mostly focused on melee weapon combat, so for now that is what the kit does best.

> **Work in progress.** This does not turn animation by an agent into a one-prompt job. The kit gives an agent a method, tools and checks, so it starts further along and catches many of its own mistakes. Good motion still takes rounds: look at the pictures, say what is wrong, change it, look again, with a person judging the result. The checks miss things, some examples are rougher than others, and scripts and file formats may still change.

![combo](examples/sword_combo/sword_combo.gif)

| two people | acting | a grey film |
|---|---|---|
| ![duel](examples/duel/duel.gif) | ![acting](examples/film/act_axe_to_shoulder.gif) | ![scene](examples/scene/scene.gif) |

Most tools for agents pose bones or play clips. This one starts from what a body does: which foot carries the weight, how the trunk turns, where the hand must be and when. A small numpy library finds balance, hips, knees and arms inside human joint limits; Blender puts it on your character, exports FBX or GLB and takes pictures from every side; a checker says what is wrong in degrees, centimetres and metres a second. With it come the working methods: 15 short pages of numbers, faults and remedies.

## What it does
- walks and runs straight ahead, blows, combos, two-handed swings, grabs and throws with a simulated victim
- seven finished performances from a film as clips: a walk-up, a charge, acting, one side of a duel ([examples](examples/README.md))
- one clip on many rigs: other names, sizes, rest poses, T-pose or arms down
- cloth on bone chains, grips measured against the hand's skin, grey films from a shot list
- a search for ways nobody can write by hand: a sword off the back and over the shoulder, clear of head and armour
- checks: joint limits and speeds, elbows in odd places, pops, hops and frozen holds, sliding feet, floor, loop seam, build-up of a blow and its line on the player's screen, distance between two people, exported file against the original, a new clip against an approved one

## Start
Needs [Blender](https://www.blender.org) (made and tested with 5.2 LTS on Windows). ffmpeg for GIF and MP4 out of film scenes and for reading reference video. Nothing to install.

```
python tests/self_test.py --blender "/path/to/blender"
```
makes a plain test humanoid, writes every example, checks, exports and films it. Then read [SKILL.md](SKILL.md).

**With an agent:** give it this folder and say "read SKILL.md". For Claude Code, put the folder into `.claude/skills/humanoid-animation-kit`.

## Folders
| | |
|---|---|
| `SKILL.md` | entry: order of work, which page for which task, what must pass |
| `references/` | the methods, by topic |
| `scripts/hak/` | the library (numpy only) |
| `scripts/tools/`, `scripts/blender/` | command line tools |
| `scripts/unity/` | brings a clip into Unity and compares every bone there |
| `examples/`, `rigs/`, `tests/` | clips with source and GIF, finished film performances, bone maps, self test |

## Limits
Sideways and backward walks are new and set for one quick pace; crouched ones were tried and are not good enough yet ([why](references/walks-and-idles.md)). Human proportions and joints; level floor; no faces. Finished clips come in as .fbx, .glb or .blend with a rig file for their skeleton ([how](references/checking.md)); .bvh does not. Unity: one walk brought in and compared bone by bone, by hand, not by the self test ([references/unity.md](references/unity.md)). Not tested yet: Unreal, Godot, macOS, Linux. Export: [references/export-and-engines.md](references/export-and-engines.md).

## Licence
[MIT](LICENSE), code, text and example motion. The scripts in `scripts/blender` use Blender's Python interface, which is GPL; MIT is compatible with it, and what you export is yours.
