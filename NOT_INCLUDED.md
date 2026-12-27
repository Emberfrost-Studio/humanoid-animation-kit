# What is not in here, and why

| Left out | Why | Instead |
|---|---|---|
| the characters, armour and rigs the methods were developed on | bought or generated models; their licences do not allow passing them on | the test humanoid made by `make_test_humanoid.py`; your own character through `read_rig.py` |
| most finished game clips | they were keyed on those rigs, and some began from store packs | the examples, and six own performances in `examples/film` and the axe fighter of `examples/duel`, solved again on the plain humanoid |
| film motion of monsters and of the skeleton crowd, and the four fighters who stand against it | other skeletons, or cut together from game clips; without the crowd the four strike at air | `duel.py` shows how to write an opponent |
| the film's fight against a giant beast, the grab by a robed creature, a man coming down a stair, one who gets up and draws | half of the scene is the creature, the staircase or the scabbard; alone they look wrong | `examples/throw`; stairs in walks-and-idles.md |
| six more charges | the same run with other arms | `examples/film/charge.npz`, `run.py` |
| sets, light, effects and cameras of the film | made with bought or generated parts, tied to its rooms | `scene/shots.json` |
| pictures and measurements from filmed reference | other people's footage | how to study it yourself: reference-video.md |
| clips from motion libraries and store packs, and anything retargeted from them | licence | |
| weapons, sets, textures, generated pictures and models | licence unclear or not ours to give | boxes; your own weapon in place of the stand-in |
| sounds, music, fonts | licence | |
| game code (combat, networking, cloth and aim at run time) | belongs to one game | the rules for it are in the references |
| old one-off scripts for single clips | tied to one rig and one folder | what they taught is in the library and the tables |
| animals and monsters with other skeletons | the kit is for humans | |

## Not tested
- Importing into Unity, Unreal or Godot. The Unity script was written from the documentation and not run. Tested: export to FBX and GLB and back into Blender, within .01 mm, with the travel left in, moved to the root and taken off.
- How the motion looks to someone on a rig with skin and clothes: all examples were judged on the box humanoid.
- macOS, Linux, Blender versions other than 5.2.
- Rigs from other programs: tested are the test humanoid in two rest poses and two sizes. Expect to correct the guessed bone map.
