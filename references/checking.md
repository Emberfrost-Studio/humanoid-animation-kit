# Checking a clip

Cheapest first: numbers (a second), sheets (seconds), moving pictures, the engine. **A clip that fails the numbers is not shown to anyone. A clip that passes them is not good yet.**

**Judge a clip at the speed it is played at**, before the first look and again whenever that speed changes. Ask the game for the seconds on screen; `--speed` is the clip's length divided by them. A clip the game stretches to different lengths (a cast of .5 to 2 s) is judged at the **shortest**: what was calm in the long one is four times as fast there, and a quick drop that turns into a quick rise pops.

## 1. Numbers
`python scripts/tools/check.py clip.npz --rig rig.json [--walk] [--hit a-b] [--partner other.npz] [--like approved.npz] [--eye .02,.07] [--upper] [--speed 1.5] [--ends idle.npz] [--same old.npz --since 1.2] [--as swipe|reaction|limp|death|calm] [--turn 90,.63] [--back idle.npz]`

- `--like`: a clip people approved. Joints then fail only where they go further than it does. A game's blow may bend a wrist more than a real one, but there is a point where it looks insane, and an approved clip says where.
- `--eye ahead,up`: the game's camera in metres from the head bone. Prints each blow's way across the player's screen.
- `--upper`: the clip owns chest and arms only; legs and hips are not judged.
- `--as`: what the clip is meant to be, where only that makes a fault of it: a `swipe` that jabs, a `reaction` that straightens a crooked creature, an even `limp`, a `death` that does not lie still.
- `--turn 90,.63`: the game turns him so far (+ to his left) in so many seconds while the clip plays; everything is then judged as it is seen in the world.
- `--speed`: how many times faster the game plays the clip. A draw 1.1 s long that plays in .47 s is 2.34 times as fast as the file says; judge it, and write `--hit`, in the player's time. The faster it plays, the earlier a hand that joins a grip must set off: a sword draw clean at 1.1 s popped at .8 s until the left hand's way began at 36% of the path instead of 45%.
- `--same old.npz --since 1.2`: **when only a part of an approved clip changes.** Join the new part to the old with the same place and the same speed, and keep the old frames after the join as they are, to the bit. A new ending of a rise looked fine and shrank the small kick back, which plays those frames backward; no other check could see it.
- `--ends idle.npz`: the clip that follows. A draw or a change of stance does not come back to its first pose; its last one, weapon included, must be the first of the next clip within 2 cm and 5 degrees.
- `--back idle.npz --back-at 1.2,2.4-2.9 [--back-seconds .9] [--nearer 155 | --meet | --let-go] [--home [--low 2.5]]`: **every two-handed weapon**, at each place its swing can end or be stopped (chain points, a block, a wall). The way back to the idle is no clip: the game blends every bone and then puts the second hand back on the handle. Every clip passed, and the player saw the elbow pop on each return. `--nearer`, `--meet` and `--let-go` calculate the three cures (which one: swings-and-combos.md); `--meet` calculates the one for a hand that slides far (swings-and-combos.md).
- **A clip made elsewhere**: `blender -b --factory-startup --python scripts/blender/read_clip.py -- attack.fbx rigs/hero.json out/attack.npz --event "hit 1=1.05" --held sword,weapon_r,r,+y,+z,78,14` makes a clip of any animation on your skeleton (.fbx, .glb, .blend). Every old clip can be checked, and be the measure for `--like`.

| It prints | Must be | If not |
|---|---|---|
| `!!` joint beyond a real body | none | move the body or the goal, not the limit. One or two frames up to 3 deg over in a strike are let through |
| `~` with strain | short, and only in fast moves | an idle or hold should have none at wrist and forearm |
| elbow turned in or out | not `!!`; "held in an odd place": none for a free arm | give that arm an `elbow` goal, or move the hand: a hand far across the belly drags the elbow in front of the chest. Two hands on a haft may be out 45-65 |
| a shoulder held ahead | none (fails) over 22 deg for .3 s | the arm is too short for its goal: lean and turn the chest, or bring the goal nearer |
| elbows' side | two hands on one handle: never under -10 or over 155 (fails), 45-110 in the strikes. A free arm may pass there for a moment. A hand behind the shoulder (a sword drawn from the back) and a raised one are judged by the body's own side | `elbow=[Goal(None, p.elbow_out("l", wrist, 80), 6)]` for that arm, see swings-and-combos.md |
| open hands on a handle | none (fails) | `p.fingers(side, (0, "grip", 0))`; close .15 s before it takes hold |
| handles in the hand | ok in every frame (fails) | the fist's spot (`rig.hand[s].fist`) or the finger set is wrong for this handle. The line must lie 1.6-4.5 cm out of the palm's bones with the fingers round it; then `grip_check.py` for the skin, and look at its four pictures |
| pops | none in hands, head, hips and weapon (fails), except at a hit or in a time named with `--hit`; a foot swung in a brisk walk up to 4.5 cm. Look with `--speed` too: a hand that closed softly on a grip in 1.1 s jumped 5.8 cm when the game played it in .47 | a key too many, a straight arm, a foot that lifts too fast |
| hip swings, knee rises (loops that travel) | hip under 560 deg/s; knee 14 cm in a walk, 35 crouched, 30 in a run | the leg whips: hips too low, foot carried too high, step too long |
| ankles apart as they pass (walks) | at least .62 of the distance between the hip joints, 12 cm | he walks on a rope: set the feet wider, without the hips swinging out over them |
| chest, head over a step (walks) | chest turns 5 deg, nods and leans 3.5; head 3.5 in all | dead upper body. "Pinned" means neither ever turns: filmed through a game's aim rig, so shoulders and rise and fall are judged instead; check the clip itself too |
| hand turns against its forearm (walks) | at least 8 % of the forearm's swing | the arm is one stiff piece: `hanging(..., loose=1)` |
| elbows differ, left and right (walks) | at least 1.5 deg | exact mirrors look like a machine: `--uneven` |
| head goes from side to side (walks) | at most 5 cm, 1 where a rig pins the head | less `hips toward`, less leaning of the chest |
| thigh swings further than from lift-off to landing (walks) | under 30 deg, at most 42 | the leg kicks up and comes back: a calmer thigh, a lower foot |
| an elbow jumps while the hand goes on | none (fails): an upper arm that turns over 4 deg in one frame, three times as much as around it | the arm went over from hanging to being led while an offset was already on; or it is nearly straight there, where the elbow has no side: bring the hand nearer |
| joints that stutter | none in a walk (`--walk` fails on a knee over 40 deg/s); in a blow, only at the hit or as a foot lands | the ankle's height taken from the lowest point of the foot; hips that hit the end of a leg; two keys fighting |
| the weapon's head, or an empty hand, slows down and is pushed on again | none (fails). In the first wind-up only the hang; between two blows one rest where the blow has run out and one hang, .6 s or more apart | separate keys for run-out, lift and cock: one way, see swings-and-combos.md |
| the weapon swings out of its own stroke | none (fails) over 35 deg while it runs out | a goal through the floor or past the wrist; read the solver's notes |
| the arm pops behind a smooth weapon | none (fails): wrist, forearm and upper arm all gaining over .5 deg a frame again; the fist round the handle under 3 | fold the arm in one go, keep the elbow on one course, spread the fist's turn |
| the weapon hops in the run-out | none (fails): after a hit it only gets slower | a condition let go inside a repeated solve; a key too near the hit |
| everything stands still | none (fails) over .12 s in the middle of a clip | let it sink on slower and slower, parts one after the other |
| nearly still (under 5 cm/s) | .3 s at most without a reason; in a shout or a held pose keep something alive that is not even: jaw and head shudder, the chest heaves and fades | a pose held by one key |
| as a swipe | the hand goes 45 deg or more across his line of sight at the hit; no corner over 45 deg in 1/30 s (a weapon 70) | no key at the target, one arc: swings-and-combos.md |
| as a reaction | half of his stoop is left | bend the head, not the back |
| as a limp | steps 58:42, one foot down 10% of the cycle less, hips 1 cm lower on it | `--limp .1` |
| as a death | under 2 cm/s in the last .3 s, no stop over .25 s on the way, no wrist standing on its fingertips, no limb in the air, no joint under the floor | two-people.md |
| as the partner sees it | 50% or more of the last .25 s | first-person.md |
| as the player sees it | a level cut: 0 deg, 2-3% off the line; a chop: 90 deg, 1%; no wiggles | write the head's way on the screen first |
| foot creeps | under .3 cm (fails at 1) | plant edges, swivel about the wrong point |
| under the floor | under .5 cm (fails at 1) | |
| hit: peak against wind-up | 5-7 | timing-and-weight.md |
| hit: hand, chest, weapon peaks | within .05 s of the hit, .1 for a slow overhead | |
| hit: runs on after it | a quarter of what its peak would do or more, and at the hit 75% of the peak (fails) | moving goal |
| hit: knees bent | rear knee under 60 in a cut, 35 in a thrust | hips further forward (`ahead` smaller), rear foot further back |
| "To explain or to mend first" | every item has a reason you can name | `passed` alone only means that nothing is impossible |
| hit: arm's length | 90-98.5% | step or chest |
| hands under .5 m/s | 40% or more for a heavy fighter, less for a flurry | more rest |
| loop | under .3 cm and 1 deg | margins of two cycles, whole frames |
| walk: feet apart | 8-14 cm | `--width` |
| walk: knee as the other passes | under 20 deg, brisk under 27 | hips too low |
| walk, run: arm behind the opposite leg | within 10% of a cycle | time the arms to the thigh, not to the footfall |
| his own limbs | clear; fails when one is 6 cm inside another. **Bones with a thickness, no hands, no clothes: "clear" is not enough**, see 1b | move the hands or the hips, not the elbow |

Joint limits in degrees, "without strain / at all":

| | | | |
|---|---|---|---|
| wrist to palm 22/60 | wrist back 32/65 | wrist to thumb 12/24 | wrist to little finger 18/38 |
| forearm turned 75/95 | elbow bent 135/150 | upper arm behind 30/55 | upper arm across 28/48 |
| upper arm rolled out 65/95 | rolled in 75/100 | neck turned 62/82 | neck down 45/62, up 45/68 |
| neck tilted 30/45 | back turned 38/55 | back bent 65/90, arched 22/38 | back tilted 22/38 |
| hip bent 105/128 | hip back 22/38 | hip apart 38/55, across 22/36 | hip rolled 38/58 |
| knee 135/152 | ankle toes up 26/42 | ankle toes down 50/66 | elbow turned in 36/60, out 78/112 |

People obey them. Monsters may break them, on purpose.

**Elbow turned in or out** is how far the elbow is swung about the line from shoulder to wrist, away from hanging below and a little outside. Each joint of an arm can be within its limits and the arm still look broken: a guard with the elbow up in front of the breastbone (127 deg in) had passed every other number and one reviewer, who had looked at the sword.

**Joints that stutter** are the pops too small for the line above: a knee that straightens at 470 deg/s, is braked to 160 for three frames and goes on at 230. No point of the body jumps, every pose is right, and people still see it at once. A smooth movement speeds up once and slows down once; the number is the speed lost and got back.

These checks see one frame or one joint. **They do not see weight and calm over seconds.** A frantic arm, a floating blow and a mace parried like a feather all passed.

## 1a. Several clips in a row
Two clips can both be clean and the body still snap where they meet: nobody wrote the blend between them. Play them as the game does:

`python scripts/tools/sequence.py idle.npz@0-1 walk.npz@0-2.4 swing.npz walk.npz --fades .2,.15,.3 --rig rig.json --out whole.npz`

- `@from-to`: the seconds of a clip that play before the next blends in. Take the game's own blend times, and the moments where a player really can cut in: early, late, in the middle of a step.
- `--over swing.npz@.3-1.6=2.0`: a swing of the upper body over walking legs, from second 2 on. `--freeze`: the game stops the old clip first. `--soft`: a blend that starts and stops gently; engines blend evenly unless told otherwise, and an even blend pushes a far-off hand to full speed within one frame.
- `--in-place`: clips that play on the spot (kneeling down, a cast, a cancelled action). Without it he is carried on by his hips' speed, and two planted feet were said to slide 8 to 15 cm that stood still in the game.
- It counts only what the join adds; a runner's hard landing is his own. It fails a jolt (hips .5 cm, head .8, limbs 1.5, a weapon's tip 3, more than either clip has there), a joint that brakes and goes on, a foot sliding over 7 cm while both clips have it planted, a limb in the body, a foot under the floor.
- **The limits lie between joins measured as good and as bad** (a walk into a brisker one in step: hands .5 cm, feet 6; half a step off: feet 4.5 cm of jolt, 46 of slide). No director has judged them yet: when one does, move them.
- Cures, in this order: another moment to leave or enter, where feet and hands already agree; the next clip starting in the stance the last one ends in; a longer or gentler blend. A blend never cures feet that stand elsewhere: it only slides them slowly.
- It turns joints straight from pose to pose, and carries the hips by the blended speed. Not in it: a second hand put back on the handle (`check.py --back`), foot planting by the game, blend trees that change speed, a body that has turned round between two clips. **So the last look is still in the engine.**
- `--out` writes the whole as one clip: bake it and look at the joins from two sides.

## 1b. Hands against legs and clothes
`blender -b baked.blend --python scripts/blender/touch.py -- --rig rig.json --need 3 [--shape defaultHeavy=1] [--around]`
The real meshes, every frame: how near hands and forearms come to the body and what it wears, when, and to which bone. Under 0 is inside, and the number is how far the hand must go out to be free. For every clip with a hand near the body: walks, runs, idles, sheathing. **Arms before the chest or over the shoulder (blows, two-handed grips): add `--around`.** Without it everything is measured from his side, and a forearm in front of the ribs counts as 15 cm inside them. **Bake the clip on the bulkiest clothes it will be worn with, too.** A calm walk had passed every number and two looks at the sheets with a thumb 4.6 cm in the thigh; a person saw it at once in the engine. Then look: `render.py --close .75 --views front,back_quarter`.

## 2. Sheets
`blender -b --factory-startup baked.blend --python scripts/blender/render.py -- pics --rig rig.json --views front,side,three_quarter,back_quarter,top --every 2`
- **At least four sides**, always the same ones; feet, hands (`hand_r`) and `eyes` where they matter. Left limbs blue, right orange.
- Every second or third frame of the whole clip; **every frame** of contacts, landings and fast turns, enlarged (`--size 500 --start --end`).
- `--trail` draws a dot a frame for hands, head and the weapon's end (green), camera standing still: gaps that jump are pops, piles are dead stops, corners are corners.
- The floor's lines are 25 cm and 1 m apart: a planted foot may not move against them. Use `--still` for that.
- **One limb at a time**: go through the sheet once for each arm and leg, the idle arm first. The eye goes to the weapon, and faults sit in the limb nobody animated. Hands close up: open fingers on a haft do not show at a distance.
- Name what you see per frame before you judge: "frame 34: left knee folds in". Agents that judge a whole sheet at once call everything fine.

## 3. Moving
`--gif` or `--mp4`. Sheets show poses and arcs; only motion shows rhythm. If you cannot watch video, read the speeds: `check.py` and every-frame sheets together replace most of it. Send people a GIF of every finished clip without being asked, in plain grey: they judge motion better without light and detail.

## 4. In its place
**Compare the real weapon's axes and scale with the engine before you believe a picture.** One was filmed a quarter turn wrong and at the model's own scale instead of the prefab's; the clip was right, every number about its contacts was not. And if the game moves an arm after the clip (a second hand pinned to the grip), film with that step done.

The engine's animator, the game's camera, the thickest armour, the other body. This finds what nothing before it can: wrong playback rate, a layer that blends, a weapon of another size.

## Test the tests
Once per project put a 3 cm foot slide, a 25 deg head pop and a 3 cm sink into a good clip and see that all three are reported. Known blind spots: only a level floor; clothes and armour are measured only by `touch.py`, against his own hands; the hands of a partner clip are capsules, not fingers.

## Order when something is wrong
Feet and hips, then trunk, then arms, then fingers. Fixing a wrist on a body that will still move is work done twice.
