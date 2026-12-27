# From nothing to a first clip

## The order that works
**Clock, feet, weight, hips, chest, head, arms, fingers, props.** Each step is looked at before the next is written. Feet and trunk make the motion; arms only carry it out. A blow that looks weak with the arms hanging will stay weak.

1. **Clock.** Name the moments in seconds at the top of the file (`HIT = .66`), and write every other time relative to the one that owns it (`HIT - .11`). Then retiming one event drags its preparation along.
2. **Feet.** Where each foot stands, from when to when, and who carries the weight. A foot in the air carries nothing; the library stops you if you forget.
3. **Hips, chest, head** as (yaw, pitch, roll) **in the world**, not relative to the parent. An error in the hips then does not add up through the spine, and "head level" is simply 0.
4. **Height of the hips.** Standing 78 cm over the sole (kit space), a fighter's guard 66-72, the bottom of a heavy blow 55-60.
5. **Look at it with the arms hanging.** Fix weight and rhythm here.
6. **Arms** as goals: this point of the hand or weapon should be here, about now. See library.md.
7. Fingers, props, checks, pictures.

Show one blow or one step (about 2 s) before you do the rest of a long piece. Two honest rounds beat five nervous ones.

## Curves
- Use curves that never overshoot a key (`key`, monotone cubic) for hips, feet, trunk. Catmull-Rom and hand-set Bezier overshoot and need checking.
- Only the first key, the last key and a deliberate hold may have zero speed. Everything else passes through its key.
- Then soften: .06-.12 s for heavy slow parts, .02-.035 for the trunk of a striking body, .012-.025 for a strike. Too much softening eats the speed of the blow: the commonest reason why a good plan looks weak.
- Two keys near each other with nearly equal values are a **hang**. Two equal keys are a stop, and a stop looks dead.
- Bake every frame of every bone. An unkeyed bone keeps whatever the clip before it left there: frozen fists and straight last finger joints come from that.

## Overlap
Nobody moves in one piece. The same change arrives later the further it is from what drives it:
- a look: eyes, then head, then (late, and only part of the way) chest, hand last;
- a blow: hips, chest, upper arm, forearm, weapon;
- a footfall: pelvis .03 of the step late, spine .05-.11, shoulders .16, head .24;
- breath and drift on everything that "stands still" (`wander`, a sine of 3-4 s).

A small unevenness everywhere helps: landings 10% heavier on the weapon's side, step times varied by some 5-8%, no two fingers in step.

## Key poses that read
Silhouette first: air between arms and trunk, elbows away from the ribs, one clear line through the body. Judge each key pose as a black shape from the game's or shot's own camera, not from the prettiest angle.

## Mistakes that cost rounds
| You see | It was | Seen early by | Do |
|---|---|---|---|
| stiff, robotic | all parts start and stop on the same frame | plot or read the times of the peaks | shift the peaks by 1-3 frames up the chain |
| looks like stop-motion | many small gestures, each with its own stop | hand speed touching 0 between gestures | fewer, larger, overlapping movements; one burst over about 10 frames |
| trembling before a burst | keys too dense, solved frame by frame | hardest change of speed in `check.py` | fewer keys; one smooth solve |
| floats | hips keyed by hand, not from the feet | feet and hips do not agree | plants plus balance |
| leg "jolts" | hips higher than the leg is long | the library's "legs are x cm too short" note | lower the hips or shorten the step |
| right pose, wrong read | posed for one camera and seen from another | silhouettes from the real camera | pose for that camera |
