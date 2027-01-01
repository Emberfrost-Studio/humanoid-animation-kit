# Walks, runs, turns, idles

Examples: `examples/walk/stride.py` (a steady walk at any pace), `examples/walk/walk.py` (from footsteps: calm, brisk, heavy, stops), `examples/run/run.py`. Lengths are for a leg of 80.6 cm.

## Walk
| | Calm | Brisk | Heavy |
|---|---|---|---|
| seconds a step | .60-.65 | .50 | .72 |
| step length, cm | 50-60 | 60-65 | 52-58 |
| arm swing, whole range | 20-25 deg | 35-40 | 15-20 |
| hips up and down, cm | 2-4 | 2-5 | 2-5.5 |

- **Free arms hang and swing from the shoulder**, each with the opposite foot, a little after it (.05 s). Elbow about 10-17 deg at the back, 24-40 at the front. Arms bowed out, held behind, or bent and still are rejected every time.
- **The hand passes beside the thigh, never in front of it**: at least 3 cm of air on slim trousers. Measure it on the real meshes with `scripts/blender/touch.py`, also in the bulkiest clothes: 16 deg at the shoulder is enough for trousers, a robe or hip plates need about 22 (`walk.py --out 22`). Slant the whole arm out rather than only the elbow, and turn the palm about 18 deg to the back: at 0 one looks into his palms from the front.
- **Feet close, not on one line**: ankles 13-16 cm apart as they pass (6.5-8 out from the middle each), about three quarters of the distance between the hip joints. At 11.5 a director said "too close together". What waddles is not the width but hips that swing out over each foot: keep them within 2-3 cm. 27-33 apart only for a huge armoured body.
- The foot arrives still moving a little (5 cm/s ahead and 6 down, over the roll onto the sole, which has begun by then; at 25 and 15 the knee jerks at every heel), heel first, flat after .17 s. The heel is up well before the other foot lands (about 25 deg as it lands).
- **He pushes off: the rear foot is pitched 55-65 deg as its toes leave the floor**, and still hangs toes-down as it swings past the other leg. At 35 he only picks his feet up, as if out of mud, while every joint is within its limits. `check.py --walk` prints it.
- Hips are lowest .1 s after the heel lands and highest as the legs pass. Knee never straighter than 8 deg, or it snaps. **But the standing leg must come near straight as the other passes: 13-20 deg.** At 32-36 everything else can be right and he still sneaks; raise the hips (`ride(low, high)`) before you touch anything else. Rear knee as the other heel lands: 11 in life, up to 30 here. More than that: hips too low or too far back (`low`, `high`, `ahead` in the example).
- Hips yaw about 4 deg with the legs, drop 2.6 on the free side; the chest turns against them, 4-5 deg each way.
- **Chest and head live, also in a calm walk.** Over a step people turn the chest 9-13 deg, lean it 4-9 to the sides and nod it 4-7; of turning and nodding, half of that is enough, less than a third looks dead ("head and upper body are completely still"). The chest is upright just after the landing, gives forward before the next, and sinks a little toward the standing foot. The head follows a few frames later, about half as far. Calm is not a gain by itself.
- **The swing runs down the arm.** Upper arm, forearm and hand in one line, all turning round at the same moment, is one stiff piece ("arms and wrist movement are completely connected, no fluidity at all"). The upper arm leads. The elbow bends quickly as the arm comes forward, reaches its most a little after the shoulder, opens again just as quickly and stays nearly straight for a third of the step: a sine wave there looks like a pump. The hand follows its forearm 3-5 % of a step later and swings a little further, so it trails on the way back and arrives last in front. Measured as the hand's turn against its forearm: 14 % of the forearm's swing in the middle of many people, 27-34 % in the loosest; under 8 % it looks bolted on. A quarter of people walk with hands that stiff; on a game character it was turned down. `hanging(..., loose=1)` does it; 0 is the old stiff arm.
- **Left and right are never exact mirrors.** One arm swings some 8 % less and its elbow is a few degrees straighter (`--uneven`).
- **The head stays over its line.** People's heads go 5-9 cm from side to side; on a game character already 5 reads as "too much sway", and 1.5 where a rig pins the head upright. Quick walks shift the hips least (`hips toward` in `striding`), and the chest leans to the sides no more than about 3 deg in all: get the life from turning and nodding instead.
- Mood is a dose of the same walk: swing, lean, bob, beat. A grim man takes about a third of a brisk man's swing.
- Tired: .57-.65 s a step, 56 and 60 cm (left and right differ a little), chest 17 deg forward, head 27, arms two thirds of the calm swing, feet 2 cm off the floor, `ride(73.9, 79.9)`, `ahead` -1.5.
- First and last step: the standing leg pushes off, the other leg catches. Without this the hips sink over one leg and the knee bends to 60.
- Loops: whole number of frames a step, solved with two cycles before and after and cut from the middle.

## A steady walk, and anything quicker than a stroll: `gait.Stride`
**Write the joints, not the foot.** The same quick walk was made twice. First the foot's path was planned and the knee had to follow: "legs are going wild". Then hip, knee and foot got their own curves, and the foot's path followed: "much better, significant improvement", at the same speed and beat (hip 811 deg/s before, 345 after). Planted feet stay planted either way.
- `gait.striding(pace)` gives the manner: about ten marks a leg (lands, takes the weight, stands, swings through, reaches). Pace is in leg lengths a second. Change a mark to change the character.
- **The marks must agree with the planted foot.** Where they say another angle than the standing leg has as it leaves and lands, the swing is bent to fit, and that looks different on every body. `Stride.miss` gives the gap in degrees (under 8 at a quick pace, under 15 in a stroll), `Stride.hoist` the cm the foot had to be lifted clear as it swings through (long feet need up to 3; over that, bend the knee more or turn the toes up). Try a new manner on two bodies.
- The foot settles on its sole. Rolling straight from heel to toe changes the point it turns on in one frame, and the knee jolts.

- Tune toward the ordinary ranges, never toward one person's walk: a default may not lie closer to any single recorded walk than recorded people lie to each other. A copy of one man is his walk, not a walk. Few marks a leg help: thirty can copy, ten can only describe.
- Weight goes from leg to leg over a moment even when no moment has both feet down (a quick game walk). Decided in a single frame, one step rides 3 cm lower than the next and nobody sees why it limps.

**Good legs are not a good walk.** Lay the whole body over the clip it shall replace, ten places in a step. What was still missing after the legs were right:
- shoulders: about 7 deg of turn and tilt. Many games hold the chest still for aiming; then it must come from the collar bones (`Performance(shrug=...)`): each shoulder goes ahead with its arm and sinks as its own foot takes the weight;
- arms that pass behind the body (upper arm 20-24 deg back in a quick walk) nearly straight, about 10 deg at the elbow, and bend to 50 in front;
- weight: hips fall about 6 cm at 2.5 m/s, lowest a tenth of the step after the foot lands. At 4 he floats;
- shoulders that hang (`--hang`): from a rig's rest pose they sit high and pulled back, and he looks stiff. Both dip about 1.5 cm as he lands.

## Upper body: free, or held by the aim? Decide first
| | free (the default) | held by the aim |
|---|---|---|
| for | third person cameras, films, menus, anybody seen from outside | shooters and first person games that hold chest and head to where the player aims, often with one body for both views |
| write | `stride.py` | `stride.py --aimed` |
| check | `check.py --walk` | `check.py --walk --aimed` |
| chest | turns 12 deg over a step, nods 5, leans 3, against the hips | ahead; the game overwrites it, so shoulders, arms and the rise and fall carry all the life |
| sidestep | the chest goes half-way along with the hips and leans 3 deg to where he goes, the head looks ahead | the chest stays, 70-80 deg against the hips. A body has 55: `check.py` fails it on "back, turned" and names it as known; `--like` does not excuse it |
| head from side to side | 2.6-3.2 cm; 5.3 was called too much | nothing |

An upper body made for aiming looks dead in a third person game, and a free one is wasted under an aim rig. What makes the head sway is the lean to the sides (each degree about .6 cm) and, in a sidestep, the nod: give the life to the turn instead.

## Sideways and backward
`stride.py --way 90` (left), `-90`, `180`; diagonals ahead `--way 45`.
- **A sidestep is a walk ahead under a chest that looks elsewhere.** The hips turn three quarters of the way to where he goes (68 of 90 deg), the legs walk nearly ahead, and only the trunk is twisted. With the hips turned less than about 60 deg the feet cross in front of each other and the thighs kick out.
- **Arms swing along the way he goes, not only ahead of the chest.** Walking sideways, both hands drift toward the side he goes to as the leading foot lands and back as the other one does, 10-12 cm in all, on top of a straight swing a third smaller than ahead (`hanging(..., sway=)`, `stride.py --sway`). It is little, and without it "he is strafing, but his arms look like he is walking straight forward". Diagonally about half. `check.py --walk` asks for it: "hands swing sideways".
- **Backward is not the walk ahead in reverse.** The toes reach back and land first, the heel comes down after them, and the foot leaves over its heel; the thigh stays in front of him most of the time. `gait.retreating`. The arms swing the other way round against the landing foot. It is set for 125 to 150 cm/s in kit space; at 100 the knee stutters a little.
- The arms' own ahead is the chest's, not the hips' (`hanging(..., face=)`). The thigh that turns under a hand needs room: that arm hangs 4 deg further out.
- **Clips that a game mixes**: the same foot lands at the same share of the loop, and the legs do the same thing at the same time. Ahead and sideways mix cleanly this way (both walk ahead, only the hips differ). Backward mixed with a sidestep does not: one steps ahead, the other back, and the feet slide a metre a second. Give the game a clip of its own there: `--way 135`, the hips turned the other way (34 deg), walking backward.
- **Look at the change between two clips, not only at each clip.** A sidestep to the left has the hips turned one way, back-left the other: 100 deg apart. Blended in a twentieth of a second they whip round at 2000 deg/s and the standing foot slides 40 cm, though both clips are clean. A blend of about a fifth of a second brings the hips to some 640 deg/s and the slide to 30 cm. Calculated, not yet judged by eye: film the change at the game's own blend time before the clips go in.

## Crouched: not solved here
One set of sixteen ways (forward, sideways, back, diagonal, standing and crouched) was made with `Stand`, passed every check there was, and was thrown out whole: "legs are going wild". The clips are kept in `tests/rejected_walks` so that the checker goes on catching them.
**What was wrong.** The foot was planned and the knee left to follow. With low hips, a long step, the foot carried high and its toes hanging, the only place left for the knee is up: the thigh kicked to 61 deg and fell back to 35 before the foot landed. In the walk that was kept it rises once, to 39, and stays there. The knee rose 23 cm instead of 11, and the hip swung at 811 deg/s instead of 384.
**Why nobody noticed.** The checker allowed 900 deg/s at the hip, a limit for blows; a search then moved the numbers until everything passed, right up to that limit. The kept clips had been measured and moved half as fast; that was read and not acted on. The pictures were stills, where a kick looks like a step.
- `checks.leg_swing`: hip at most 560 deg/s; knee rises at most 14 cm in a walk, 35 crouched, 30 in a run. `check.py` applies it to every loop that travels. The limits come from 12 rejected and 10 kept walks: passing them does not make a walk good.
- **Where to begin the next attempt** (legs only, tried on paper, never seen moving): `Stride` with the hips at one given height; the standing leg then follows from it, and the swinging foot needs one mark only, low, as it passes. That keeps the hip at 250-370 deg/s. A flat standing foot under low hips folds the ankle to 75 deg where a body has about 42: he has to go on the balls of his feet. The hands need room beside the knees.
- `human.detour`: how far the thigh swings beyond the straight way from lift-off to landing. Under 30 deg in ordinary walking, usually 5-20; the rejected standing walks had 35-54. `check.py` fails a walk above 42 and asks about one above 30. It does not hold for runs.
- **Replacing a clip? Measure the old one first.** Whatever differs by more than a third is a fault of the new one until somebody has looked at it at full speed.
- Never let a search run against the checks alone: it finds what they do not see. Give it the kept clip to stay near, or a real walk.
- Clips a game blends must land the left foot at the same share of the loop: `checks.landings(clip)`.

## Held against real walking
`check.py clip.npz --walk` prints thigh, knee and ankle at each tenth of the cycle above those of a usual easy walk. Read it **on the real character** before showing anybody: a box figure hides feet, hands and clothes. Biggest differences first; ten degrees are style, thirty are a fault. Quoted hip angles in books include about 10 deg that the pelvis leans; the table here is the thigh against the vertical.

**Any recording can be the yardstick**: `scripts/hak/human.py` reads a BVH or a table of joint places, cuts it into steps and compares a clip with it. `check.py --walk` also names each place where a leg leaves the ordinary ranges (`hak/ranges.json`: slow, easy and quick walks, a jog, backward, sideways). They are a guide with room in them, not a pass mark; above about 2.4 leg lengths a second people run, and there are no walking figures.

## Run
420 cm/s, .33 s a step, foot down .19 s (**always less than a step**: the rest is flight). Landing 25 cm ahead of the hip, 4.5 cm out. Thigh 16 deg behind to 53 ahead, knee folds to 110, foot pitched 56 at toe-off. Elbows stay bent about 85 and pump. **The arms go with the thigh, not with the footfall**: the thigh is farthest ahead .08 s before its foot lands, and the opposite fist with it. Timed to the footfall they are a quarter of a cycle late, and the run looks drunk without anyone being able to say why. Lean 9-20. For a crowd make several different runs and shift them; no two in step.

## Speed in the game
**Speed = step length / step time.** `bake.py` and the examples print it for the rig. Move the character at that speed, or change the clip's playback rate with the ground speed. A mismatch slides perfect feet, and is the first thing to check when feet slide only in the engine. Feed blend trees the direction at full length and express speed by playback rate: half-strength directions blend the idle into the walk and slide.

## Starts, stops, turns
- **Plan the footsteps on the ground, then place them in the body's space.** Cross-fading an idle into a walk slides both feet.
- Weight goes onto the standing leg first (about 4 cm), then the foot leaves.
- 90 deg on the spot: two steps in 1 s; the foot on the turning side opens first. Head leads (26 deg at .23 s), chest follows (12 at .4 s), arms trail .1 s, hips dip 2-3 cm.
- **The game turns him, the clip only steps.** Then a foot that stands still in the clip is dragged round on the floor. Write the turn in the world with planted feet, then `clip.turned(-90, 0, .63)` takes the game's turn out again. 90 deg in .63 s: four small steps in .9 s. Ask how the game eases its turn (the kit takes SmoothStep) and check with `check.py --turn 90,.63`.
- A stop at a sound: the swinging foot hangs, lands softly and open toward it; hips stop first, the chest creeps on and comes back; eyes at +.2 s, chest +.4 to 1 s, what he carries last.
- He turns into a bend slightly before his feet do.
- Joined clips must match in numbers: under .5 mm at the seam. The best way is to write one long take and cut it.

## A limp
Uneven time makes it, not posture: 56:44 with a sad lean was seen as no limp. The good leg lands early, because he hurries off the bad one: steps 60:40 or more, the bad foot down 10% of the cycle less, hips 1-3 cm lower on it, trunk leaning over it. `examples/walk/walk.py --limp .1`; `check.py --walk --as limp`.

## Stairs
Down: .8 s a step, on the ball with the toes 20 deg down, heel follows in .25 s; the knee opens early over the next tread, **then** the hips lower the foot onto it. Reaching down with a bent knee looks like falling. Rear heel rises first; rear ankle folds 34 deg at most. `Walk` assumes a level floor; for stairs give each step its height by hand.

## Idles
- 6-8 s, 2-3 breaths, one shift of weight. Hips 2 cm sideways, 6 mm up and down, chest 2 deg a breath, in quicker than out (about 42:50). Add one look and a slow drift on every channel.
- **A calm stand rests its hands.** Upper arms straight down, elbows bent 14-18 deg, forearms at most 15 ahead (`p.hanging("l")` is that arm); or the hands lie on something: on each other low in front, on the thigh, on the belt. Bent 29 and 18 with the forearms 28 and 22 ahead and nothing under the hands was seen as "arms are in combat position ready to fight", though both hands were at hip height. `check.py --as calm`.
- **A hand that lies on the body must touch it as it is drawn.** Measure against the outermost layer (armour, skirt), at several nearby points: the single nearest one can be the inner side of a skirt and says "touching" at 1-2 cm of air. Then let the hand ride on that part.
- Hands that come together: the under one leads by .1-.3 s, both stay bent and a little ahead of the belly on the way, the upper one lands last.
- Rare variants (a look over the shoulder, a stretch) start and end on the idle's first frame.
- Frozen is the worst fault: nothing should ever have exactly zero speed for more than a frame or two.

## Mistakes that cost rounds
| You see | It was | Do |
|---|---|---|
| stiff | elbows held at 45-86, feet wide | swing from the shoulder, 13-16 cm between the ankles |
| too cheerful | a real brisk swing on a grim man | a third of the swing |
| glides | ground speed is not the clip's | use the printed speed |
| tiptoes | the foot lands with no speed | ARRIVE and LAND in `gait.py` |
| skates (run) | height as a sine | free fall between pushes (`Run`) |
| trudges, lifts his feet | no push-off: the rear foot leaves at 35 deg | `Step.lift` 55-63 |
| hands like claws in a calm walk | thumbs standing off | the `relaxed` set, thumb beside the index finger |
| knees pop a little as the leg reaches forward | the ankle's height came from the lowest point of the foot, which goes over from toes to heel within two frames; or the hips' rise and fall had corners | the ankle goes its own even way (`_lifted`), the hips one even wave a step (`ride`); `check.py --walk` |
| drops onto every step | the hips cannot stay up as the front heel lands, and fall 2 cm in 4 pictures | shorter stride, hips further back (`ahead`), `Walk` sinks into it beforehand |
| hand or thumb goes through the thigh | the hand swings in front of the leg instead of beside it | `hanging(out=16, into=-12, palm=18)`: the arm slants out all the way down, most as its own leg comes through; then `touch.py` |
| feet slide only on the diagonals | two clips blended that land at different moments, or a mix where a clip was needed | `checks.landings` |
| legs go wild, high-stepping | the thigh swings past where it lands and falls back | higher hips, lower foot, `checks.leg_swing` |
| shaking chest at the start | first steps faster than the gait's own beat | plan steps, cap the cadence |
| jumps to the loop's start | cycle not a whole number of frames | round the beat |
| one arm ends the loop a degree or two off its start | the solver's points do not divide the cycle | `arms(..., loop=cycle)` |
