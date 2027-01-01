# The library (`scripts/hak`)

Python 3.10+ and numpy, nothing else. Blender is needed only to read rigs, bake and take pictures.

## Kit space
Centimetres; **x = the character's left, y = up, z = ahead**; floor at y = 0. Turns are (yaw, pitch, roll) in degrees: + yaw to his left, + pitch forward or down, + roll to his right. Every body is scaled so that thigh + shin = 80.6 cm; so a number that works on one body works on the next. `rig.scale` = kit cm in a metre of the real character. 120 samples a second while writing; thinned to `fps` (30, 60, 40, 24, 20) when saved.

A person's middle numbers in it: sole to ankle about 8, hip joints 78 over the ankle, shoulders 130-135 over the floor, eyes about 155, upper arm + forearm 50-55, wrist to middle of the fist 8.

## Start here
`examples/first_clip/punch.py` is one whole clip in 50 lines: clock, feet, share of the weight, trunk, height, two arms with a path and one exact contact, fists, save. Read it once from top to bottom, copy it, change it. Then the example nearest to your task (`examples/README.md`).

## Modules
| | |
|---|---|
| `curves` | `clock(a, b)`, `key(t, soft, (second, values...), ...)` smooth, no overshoot, `loop_key(t, period, soft, ...)`, `ease(t, a, b)` 0 to 1, `pulse(t, second, much)`, `run_out(t, start, stop, length, speed)` a distance whose speed only falls, `carry_on(t, at, way, start, stop, via)` fist and weapon from a hit into the next hang in one run, `gauss(x, seconds)`, `spring(x, hertz, damping)`, `wander(t, seed, period, amount)` |
| `gait` | `Stride(rig, t, striding(pace), cycle, speed)` (a steady walk from its joints), `Walk(rig, [Step], t)`, `Stand(rig, [Plant], share, t)`, `Run(rig, t, speed, beat)`; the dataclasses' comments name every option |
| `human` | recorded or keyed movement as joint curves of single steps: `of_bvh`, `of_table`, `of_clip`, `steps`, `summary`, `load`, `against`, `detour` |
| `performance` | `Performance(rig, t, feet, hips, height, chest, head, ahead)`: `.arms({...})`, `.hanging(side, ahead, bend, out, into, palm)`, `.from_chest(v)`, `.spot(part, rest_point)`, `.turned(part, v)`, `.balance(where, share)`, `.fingers(side, (second, set, seconds), ...)`, `.fist(side)`, `.held(name, side, length, bar=)`, `.prop(name, at, R)`, `.save(path, fps, start, end, loop, events)` |
| `flow` | `Arm(spots, ways, elbow, bar, rod, calm, strict, ...)`, `Goal(what, where, much)`, `solve(...)` (called by `.arms`) |
| `search` | `hand_way(rig, side, first, last, bar, rod, sides, keep, straight)` finds how a hand gets from one pose to another with something long in it, `follow(p, side, [(way, progress, from), ...])` its Arm, `best(cost, start, size)` the search itself, for any few numbers |
| `hands` | `SETS`: relaxed, open, flat, grip, fist, claw, point; `grip(side, wide)`, `bent(side, curls, thumb)` |
| `ragdoll` | `Ragdoll(rig, mass)`: `.start(pose, before, dt)`, `.hold(part, rest_point, to)`, `.let_go()`, `.beside(lines)`, `.run(dt, goal, tone)`; `shape`, `shapes`, `Played(...).save` |
| `clip` | `Clip.load(path)`: `.t`, `.place(part)`, `.axes(part)`, `.events`, `.props`, `.repeated(n)`, `.turned(degrees, start, stop)` (the game turns him), `.comes_to_rest()` (a dead stop) |
| `blends` | `way_back(clip, idle, weapon, frame, seconds, nearer=, meet=, let_go=)`: what a game makes between two clips, and what it does to the arms; `worst(way)`; `regrip(...)`: is it a change of grip; `home(...)`, `HOME`, `course(...)`: the way home of a swing that hit nothing, seen by the player; `hand_over(...)`: is the next action there before its window opens |
| `sequence` | `chain([(clip, from, to, fade), ...])`: several clips in a row as a game plays them, one clip and the places where they meet; `over(...)`: a swing of the upper body on top; `joins(clip, places)`: what each join does wrong; `tools/sequence.py` prints it |
| `checks` | what `check.py` prints, as functions |

Part names: pelvis, spine_1.., neck_1.., head, and with `_l` or `_r`: clavicle, upperarm, forearm, hand, thigh, calf, foot, toe.

## Goals for arms
- `Goal(what, where, much)`. In `spots`, `what` is a point in the hand's own axes from the wrist (along the fingers, thumb side, out of the palm) or a number: that many cm up the held bar from the fist. In `ways` it is a direction in those axes, or `"bar"`.
- `much`: .3-.6 = a path to follow loosely, all the time. `pulse(t, HIT, 100)` = exactly here at this moment. 2-10 for a while = firmly.
- Loose goals all the time, exact ones for an instant. Many exact goals make blocky arms.
- `bar`: how the handle lies in the hand; also give it to `held`. `rod=((-15, 92, 2),)`: from 15 cm behind the fist to 92 before it, 2 thick: kept out of body and floor. `calm` straightens the wrist, `strict` hardens the joint limits (4 normal, 10 for fast swings), `still` smooths.
- `elbow=[Goal(None, rows, .6)]`: where the elbow shall be. The solver keeps elbows from standing in front of the chest or out like a wing by itself (`elbow_side` in `arms.py`), but not from looking dull or wide: a guard with raised fists wants the goal (`examples/first_clip`), and so does a free arm whose forearm dips into the belly: `p.from_chest((24, -25, 2))` lets the left one hang (`examples/cut_thrust`).
- `p.elbow_out("l", wrist, 80)`: rows for that goal, the elbow turned 80 degrees out from hanging. **With both hands on one handle write it for both arms** (weight 6-60, less where only the pose matters).
- `out` (15): the elbow keeps to its own side by itself. 0 turns that off.
- `begin`: the whole arm as you expect it, where the solver would find a wrong twist (behind the shoulder, over the head). `follow()` fills it.
- `fastest` (23 m/s) caps the weapon's end without a word. A quick one-handed cut wants 30, a game's fastest 46.
- Seconds of work: two arms over 3 s take 3-10 s. `stages=((5, 30), (10, 15))` is a quick draft; add `(22, 20)` for blows.
- Contact missed by more than 2-5 cm: he cannot reach. Move feet, chest, or the target. Before it solves it says "the left hand is asked 9 cm further than its arm reaches", with the seconds; a place held over half a second counts without the collar bone's help. In the same way it says when a weapon points more than 30 deg away from what you asked: read these notes, they name faults before any picture shows them.

## Faults and what they mean
| Message or sight | Meaning |
|---|---|
| `the l foot carries ... in the air` | `share` gives weight to a lifted foot: make it 0 (or 1 for the right one) before it leaves, until it lands |
| `the l foot lands before it has left` | two plants of one foot overlap: `off` of the first must be before `down` of the next |
| `marks must be in order of time` | two marks of a `key` crossed when you moved an event |
| `legs are x cm too short` | hips too high or step too long at that second |
| first or last half second odd | not enough time before and after: start `clock` .5 s earlier |
| the rear knee stays bent in a lunge, or legs too short though the step is right | `ahead` too large at that moment, hips too low, rear foot too near |
| several solves at once crawl or never end | numpy takes every core for each of them. Set `OPENBLAS_NUM_THREADS=1`; the clip comes out the same |
| the last pose is not the first one | a swivelled foot stands elsewhere than its plant says; `check.py` prints the difference. Move the plant by that much |
| ankle 60+ deg toes down on a front foot that lifts | `leave=4`: it lifts flat, only a rear foot pushes off its toes |
| rear foot "toes up" in a lunge | lift its heel: `heel=((HIT-.3, 0), (HIT, 30))` |
| elbow or wrist at the limit near the hit | target too near, too far or across the body: move it 5-10 cm, or `calm`, `strict=10` |
| arm goes through the chest | the path of the hand, not the solver: write it further out |
