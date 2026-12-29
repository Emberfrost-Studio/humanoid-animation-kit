# A third-person clip seen through its own eyes

One set of full-body clips for everybody: what the player sees is what his opponent sees. Swings can then be read and timed fairly, and there is only one set to make. The price is that every clip must work from both places. Look at it with `render.py --views eyes,three_quarter --rig rig.json --fov 90`; with `--eye ahead,up` (metres from the head bone) it is the game's own camera: level, 16:9, `--fov` its height, the head hidden.

## Camera
- It sits at the eye of the full body and follows the head **by position only**, smoothed. Its rotation comes from the player's input. Parented to the head it rolls and shakes.
- The eye rides on the spine: a lean of the chest moves it 6-8 cm in most swings, 17 in a big overhead. If the view lurches, halve the leans of the trunk, not the arms.
- Looking up and down bends spine and head at run time (over 3-5 bones). Author with a level look, and never bake that bend into the clip, or it is applied twice.
- Hide the owner's head, helmet, hair (and big shoulder pieces) from his own camera, but keep their shadows. They must be separate meshes.

## What must be on the screen
- The contact on or near the crosshair, at the swing's furthest reach.
- The weapon's **coil** visible: keep the wind-up hand 20 cm in front of the eye's plane, or the screen is empty for half a second.
- Not on the screen: a shoulder. Above 25-30 deg of chest turn it swings in. Average cover .3%, 2% at most, on the bulkiest armour.
- Not across the crosshair: a forearm in an overhead.
- Not edge-on: a blade under 20 deg to the line of sight vanishes, for 8 frames at most.
- First frame of drawing a weapon: nothing in view, then it comes in.
- Sword at rest: the hand about halfway from the middle to the right edge, blade upright. Test 90-120 deg horizontal view.

Measure the blows as the player sees them: `check.py clip.npz --rig rig.json --eye .02,.07` prints each stroke's slope and how far it leaves a straight line. For clips that own only the upper body add `--upper`.

**The one who is struck** sees something else. Before you move a path because "the blow is not on his screen", measure it: `check.py --partner` says how long hand or weapon is in his picture and how far under his eyes it is at the hit. At arm's length a claw at chest height is 40-50 deg under them, out of the picture, and raising its path changed nothing. What tells him is the wind-up: high, to the side, and held.

## Conflicts and who wins
| First person wants | Third person wants | What worked |
|---|---|---|
| little trunk turn | a big coil | chest 30-35 deg each way, the rest from hips and feet, which the player cannot see |
| hands high and near the middle | hands low and wide | wind-up out to the side at chest height |
| no camera movement | weight, drop, lean | lower the hips, lean little |
| fast | readable | slow hang, fast strike |

A reviewer for each view, separately: whoever judges both excuses one with the other. Body sizes differ: a forearm 5% longer moves the hands 2 cm, so fit held things to the hand, not to the world.

## Layers in the engine
Legs and hips from the walk, everything from the upper spine up from the action. Write such actions with `UpperBody` (`performance.py`): it takes the standing pose the engine gives and moves only chest, arms and hands; `.eye` is where the camera is on every sample, so write hands and weapon from it. Give walking, actions and drawing separate speed parameters; one shared parameter lets walking speed change the swing. Clips that only change the hands (draw, put away) carry no spine keys, or the camera jerks as they take over.
