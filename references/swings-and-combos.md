# Weapon arcs, hit frames, combos

Worked examples: `examples/sword_combo/sword_combo.py` (two cuts), `examples/cut_thrust/cut_thrust.py` (a steep cut and a lunging thrust, 60 frames a second), `examples/first_clip/swipe.py` (a rake with an empty hand). Timing: timing-and-weight.md.

## The path
- **The weapon's head travels one curve that never goes back along itself.** The wind-up is an unbroken curve that ends as the strike, and **each follow-through is the first half of the next wind-up**. A head that returns along its own line reads as a machine. No time for a loop? A short curved lift does it. Look at the path with `render.py --trail` from the front and the side: no cusps.
- **Between two hits the head only gets slower, and rests once**: where the blow has run out, or in the hang before the next. A heavy weapon may do both when half a second or more lies between them. Separate keys for the run-out, the lift and the cock each brake it, and people see "a choppy axe head". `curves.carry_on()` takes the poses on the way and makes one run of them, from the hit's speed down to the hang; its first poses must lie in the stroke's own plane. Where the way turns back (a cut, then a thrust) write the rest low and one draw back as keys instead: `examples/cut_thrust`; `curves.run_out()` is the same for one distance. Do it for the first wind-up out of the idle as well. `check.py` fails a weapon that rests again and again.
- **A cut runs out in its own line.** A chop ends low in front of him with the point just over the floor, a slanted cut low beside the other leg; only then does the weapon turn into the next wind-up. A chop came straight down and then pushed the blade out to his right: "doesn't make any sense at all". `check.py` fails a weapon that leaves the plane of its stroke by more than 35 deg while it still runs (blows people liked: 1 to 14). Two causes, both a goal the arm cannot do, so that the solver slips aside:
  - the point was asked under the floor. Fist height, minus the blade's length times how steep it points, must stay above 10 cm;
  - the wrist was at its end. Some 65 deg past the hit is as far as one hand carries the blade in line; after that the forearm rolls over and throws it aside. Rest there, then draw back.
- **The wind-up may be slow, the cut may not.** A combo with a good wind-up was turned down as too slow: .17 s from half speed to the hit. At .08 to .1 s it was fast. Do not squeeze all keys together: write it, then `clip(fps=120)` and `timed((hit - .16, hit + .02, 1.8, .1), fps=60)` play only the cut faster. Then the feet must land earlier (.16 s before the hit) and the back heel lift earlier, or they pop. `check.py` prints the time.
- **A hand that lets go goes home in one move.** When the grip's goals fade out and the resting pose's goals fade in, first one and then the other pulls the arm: upper arm, stop, forearm, stop, both again. It was seen as "elbows pop when coming back to idle". `p.glide("l", start, stop, leave=...)` after `arms()` takes the whole arm there, every joint speeding up once and slowing down once; do it for the weapon's arm too. `check.py` fails the burst.
- **A blade that struck something slows down.** A two-cut combo with every joint, foot and peak in order was turned down flat: its blade kept 80-88% of its pace and turned 127-132 deg in the .2 s after each hit, as if there had been nothing there. Blows people liked turn 43-96 deg and keep 31-69%. `check.py` fails more than 110. The same clip also had no rest in it, a free arm that did nothing, and hips, chest and hand that peaked within .05 s of each other. What replaced it (`examples/sword_combo`): both hands on the grip, hips .13 s, chest .10 s and hands .07 s ahead of the blade, a run-out that drifts .2 s before the lift, a rest over the blade, then a last pose of its own: tall, feet apart, one hand off the hilt. Ending in the guard he began in was called no ending.
- **The arm runs out as smoothly as the weapon.** A swing whose axe head slowed down perfectly still got "the right wrist still pops on the follow through": wrist, forearm and upper arm were all pushed on again .2 s after the hit, by only 1.2 to 1.7 deg a frame. `check.py` fails that (all three over .5) and prints how the fist turns round the handle. What caused it, and what cured it:
  - the arm ran on until it was straight (18 deg) and folded back to 50. Fold it in one go from its bend at the hit;
  - the elbow swung out and back round the line from shoulder to fist. Keep it on one course and let it come down late and slowly;
  - the fist had been held in the strike and made up for it afterwards, 60 deg in 20 frames. Spread its turn from the wind-up on: under 2 deg a frame in the run-out, over 3 looks like a snap;
  - with two hands both palms need a goal until the next move begins, or the one without keeps turning on a weapon that lies still.
- **No hop in the run-out.** The head slowed to 4 m/s after the hit, shot up to 8 and slowed again: no single frame jumped, and it was seen at once as "a pop on the follow through". `check.py` fails it. The cause was a condition let go by a weight **inside** a repeated solve: six rounds at weight w leave (1-w)^6 of the error, so a release over 15 frames happened in the last 5. Solve the whole correction first, then blend it out once.
- **The run-out of a heavy weapon is long**: about 100-110 deg beyond the hit and .5 s before the next wind-up begins. Shorter was called rushed.
- Haft angle, fist and the weapon's own turn share that one clock. The fist goes round later than the weapon (about half way when the weapon is at two thirds), or the far arm is not long enough just after the hit.
- Think in weapon, not hand: where the hitting point is and which way the weapon points. The arm follows.
- A downward cut is loaded behind the body. The hang is its highest point.
- **Diagonal or downward cuts** end at hip height with the blade forward and slightly down. Ending at shoulder height bends the wrist 90 deg.
- **Level cuts**: open the arm wide first, cock in the plane of the swing (haft about 24 deg up; upright looks like a baseball bat), and stop before the arm wraps round the far shoulder.
- **Overhead**: hands go up on the weapon's side of the head, the lifting elbow at least 20 cm out from its shoulder.
- **The way counts as the player sees it.** A level cut is a flat line across the screen, within 2-3% of half the picture's height; a chop falls straight, within 1% of half the width. A path that is flat in the room is not flat from an eye that moves with the chest. Write the head's way on the screen first, arms after, and bring the weapon into that line during the wind-up, never in the last 10 frames. `check.py --eye` measures it.
- **Thrust**: one pose slid along the blade's own line. On line 15 frames before, creep back 3 cm, then 46 cm in 4-5 frames. The angle between blade and travel stays under 35 deg; at 74 it reads as a slash. The point goes 7-9 m/s, not 20-30, and needs no 5-7 times wind-up: what sells it is the straight line, the shoulder behind it and the rear leg stretching (knee under 35 deg by the hit).
- **A swipe with an empty hand** (claw, slap) was turned down as "more of a jab than a swipe": the hand shot at the target first and went sideways after, a corner of 72 and 117 deg in single frames, elbow 133 to 22 deg in one. Give the arm no key at the target. Open it in the wind-up (elbow 30-55 deg, changing slowly), write its line from the shoulder as one arc on one clock from high outside to low on the other side, and let step, hips and chest turn him 90 deg or more. The hit is where the arc crosses the middle. `check.py --as swipe`.
- **A leaping overhead**: the body carries the blow. The arms rear up **in** the leap, not before it, and come down as the feet land: hit .1 s before to .1 after the landing. Standing still and only bringing the arms down looked weak beside a lunging swipe. `check.py` prints when the foot of the step lands.

## Two hands, two elbows
**Both elbows point out to their own side in every frame, not only at the hit.** This is the fault people name first and most often: "the elbows go inside him". The solver now keeps to it by itself (`Arm.out`, on unless you set 0); a goal says how far out. Every joint can be within its limits and the solver content while an elbow folds in before the chest.
- Measure the elbow's turn about the line from shoulder to wrist: 0 hangs, + is out, 180 is up. Keep 45-110; `check.py` prints it for both arms ("elbows' side") and fails two hands on one handle under -10 or over 155.
- Key it: `p.elbow_out(side, wrist, degrees)` as the arm's `elbow` goal, all the time. Wrist limits come second to it.
- After an overhead the arms are nearly straight and the elbows can no longer open: the fists lie one behind the other and the forearms run into each other. Bring the lower fist to its own side of the body's middle and let the haft turn 15-20 deg the other way in the .2 s after the hit: 7 cm between the bones become 12-15.
- Armour is 5-6 cm thick round a forearm: 11 cm between the bones, and 18 cm from the spine's line to the elbow half of an upper arm that lies across the chest.
- Where the forearms cross (the axe carried round to the far side), lift the upper arm's elbow to 75-95 and hang the lower one at 45-50: 5-7 cm stay between the bones. Less and one arm goes through the other.
- **An overhead with a long haft**: both fists over the head and a hand's width ahead of it, both elbows open 95-115, the haft hanging down behind, the chest leaning back 12-18 deg, then folding forward to +40 through the blow (past 48 the back humps). The head comes down at up to 35 m/s, goes through the mark at nearly full speed and is slow .15 s later. It needs about .3 s more than a wind-up by the shoulder. A haft over the middle of the head goes through a helmet's crest: hold the fists 4-10 cm to the side.

## The legs under a cut
- **Step into it, do not sink into it.** The front foot lands 55-65 cm ahead of the rear one, about .1 s before the hit; hips go down only 3-5 cm. Feet close together and hips dropping 12 cm looks like sitting down on the blow.
- The rear heel is up 35-50 deg at the hit and the rear knee straightens as the hips pass over. After a lunge walk **through** into the next guard: a jump back from 85 cm needs legs nobody has.
- Order at the start of the cut: hips .04 s, chest .015-.02 s earlier than the numbers you would write by feeling, weapon last.
- After the hit the sword elbow is bent again (over 10 deg) within .1 s.

## The contact
- Decide the **hitting point on the weapon**: middle of the edge for a sword or axe, the ball of a mace, the tip for a thrust. That point is at the target at the hit, not "the sword".
- The weapon passes its mark at three quarters of its peak or more, then stops within about .15 s. A chop may brake hard after it (a quarter of its speed left after .05 s was called right); what looks dead is a goal that stands still *at* the hit. `check.py` fails that.
- For a first-person game put the contact on the camera's forward line at the swing's furthest reach. That is where the player aims.
- Arm length at the hit: 90-98%. 93% is an elbow of 137 deg and still looks bent; above 98.5% it locks and pops when it bends again.
- Reach is fixed by moving the body or the target, not by a stronger goal. Missed by more than 5 cm: step further, turn the chest further.
- **The edge leads.** Keep it within a few degrees of the direction of travel while the weapon is faster than 40% of its peak; below that stop following, or the blade flips. Over a whole combo a double-edged sword should roll no more than about 70 deg about its length: cut with whichever edge already leads.

## Hit windows and events
- Store times in the clip's own seconds or frames, so they stay right at any playback rate.
- Open the window as the strike starts, but not while the blade is still behind the body (it would hit the wall behind). Close it about .1 s after contact.
- Sweep the weapon's volume from the last pose to this one, in steps no longer than its thickness. Testing single poses misses fast weapons: an axe head moves up to .9 m in a frame at 30 fps.
- Name the events so that `check.py` can use them: every event beginning with `hit` gets a report.

## By kind of weapon
- **A light blade needs the same coil as an axe**: chest 30 deg, weapon behind the body, a hang of 3-5 frames. With less "it wouldn't even cut a piece of paper".
- **Loading a downward cut** is done by shoulders and back, not by lifting the hands beside the face: shoulder line side-on, rear elbow up and behind, front arm long across the chest, hands behind the rear shoulder. The measure that was liked in first person: chest 30-35 deg, front shoulder at most 12-14 cm forward and 4 up.
- **A stab stays in** for about 9 frames (at 60), creeping on 1 cm a frame, then leaves to the side as the next wind-up.
- **A long, top-heavy weapon at rest**: one hand near its head, the haft across the chest and nearly parallel to it. Carried high in the air, or pointing outward, it looks top-heavy and tiring. The hand slides down only as the attack begins.
- Ask which weapon of the game sets the pace before you take one as the measure: some are fast on purpose.

## Combos
- **One long clip holds the whole combo**, cut by events: hit window opens and closes, "may chain from", "may chain until". Follow-through then flows into wind-up by construction, with nothing blended.
- If the player does not go on: hold the clip where it is and blend the layer out to the idle (.3-.6 s). End the last clip on its follow-through and let that blend do the return.
- Later wind-ups are shorter than the first: the body is already coiled.
- **A held pose is never one pose repeated.** Everything at 0 cm/s for .45 s at the bottom of a chop: "it doesn't feel natural because it holds exactly in the same spot". Let the weapon sink on, slower and slower (the last 7 deg over half a second, never under some 5-10 cm/s), the chest settle a few frames after the arms and start up again first, the weapon's head drag behind last. Only onward or down, no sway to the side, at most one small rebound. `check.py` fails a frozen hold.
- Every one- or two-frame hold between blows is seen as a stutter. If the weapon's speed touches zero in the middle of a combo, a key is there twice: delete one.
- Attacks begin and end on the idle's first frame unless they chain.
- **An action the player repeats needs an entry point of its own**: the next shot of a bow, the next cast, blends from its own follow-through into its next draw. By way of the idle it feels terrible.

## Blocks, parries, reactions
- A two-handed sword's block that was liked at first sight: both hands on the grip, blade nearly level and held outward, from low on the right up to high on the left.
- A cut out of a block takes a normal swing's time and needs a real wind-up. Made quick because it was asked for quick, it was "way too fast"; its point must still cut through the crosshair.
- A heavy weapon blocks, it does not flick: shaft across, sink under the blow, hold .25-.3 s, heave off.
- A blocked attack can simply play **backwards** from the moment it is stopped (.8 of the speed), hits off. It is cheap and reads well, if the wind-up has no pop and no prop changes hands in it. Mute its sound events in reverse.
- The one who is hit answers in the same frame, but a throw needs about 4 frames to develop.
- A flinch as an additive layer: peak on frame 3 (30 fps), a small rebound at 12, zero at 15; the head a frame or two after the chest.
- **A blow does not change who he is.** A stooped creature thrown back until it stood upright (33 deg of stoop, then -2) looked like another creature. Keep half of the stoop at least (20 of 33 read well) and show the blow elsewhere: the head snaps back and aside, the chest twists, half a step, arms late. `check.py --as reaction`.

## Two hands on one weapon
Example: `examples/two_handed/heavy_blow.py`. In the library: `both=("r", "l", slide, on)`.
- Write **the weapon**: where the leading fist is and where the haft points. The second hand is a distance along the haft, never a second free goal.
- The grip may turn about the haft, and the haft may lie aslant in the palm (a direction such as `(.4, .92, 0)` in the hand's own axes, about 20 deg). This alone removes most broken wrists.
- Give both arms `edge=` (how the edge looks in each hand's own axes), or each fist turns the haft for itself: 20 degrees apart were measured. `open=30` keeps a blow at full reach from snapping the elbow straight; the collar bones then bring the rest.
- A hand that slides along the haft keeps its fingers closed. Opened by only 20 degrees it reads as a grip that lets go.
- The hands cross the body with the weapon and are fastest at the hit (4 m/s and more). Hands that stand still there make 20 m/s of a head that should do 30.
- The free hand may slide along the haft: .34 m from the other in normal swings, nearly together in an overhead with a long axe.
- Too near is as impossible as too far: fists about 45 cm ahead of the shoulders at hip height.
- In a game engine put the weapon on one hand and correct the other hand at run time with a two-bone solve after all blending. Two blended poses do not agree about where the haft is: 9 cm of gap were measured halfway through a blend.
- **On the way back to the idle that solve drags the second arm.** One hand carries the weapon, the other is pulled past its reach, locks straight and snaps back. **It snaps when the blended handle is out of the arm's reach.** Halfway from the end of a swing to the idle a haft lay 24 cm too far: the arm locked at 179 deg and the elbow jumped 7 cm in one frame. It is worst when the second hand holds the handle in very different places (from about 30 cm), but it also happens with the hands in the same place, so check it always: `check.py --back`. Elbow at most 2 cm a frame at 60, arm at most 165 deg straight, handle never out of reach.
- **The hands hold the same places in both poses (a sword): bring the handle nearer.** The second arm never opens past 155 deg, or past what the blend gives it. The leading hand moves by just that much, never further from its own shoulder than the blend has it, and the weapon keeps its direction: `way_back(nearer=155)`, `--nearer 155`. A block let go: 3.4 to 1.6 cm a frame in the game; swings that bounced off a wall: 1.7-3.4 to 0.7-1.2. Seen beside the old way and picked. Leave a swing's own poses alone: the rule is for the blend after an end, a bounce or a block.
- **The second hand slides far along the handle (30 cm and more, an axe): both arms share the way.** Bringing it nearer leaves 3.6 cm a frame there. The handle turns .6 of the way to the line through both blended palms, each palm goes half the way, and neither hand gets further from its shoulder than the blend has it; then both arms are solved. `blends.way_back(meet=True)` is the calculation to copy into the game: in the game the second elbow's worst step fell from 6.6 to 0.7 cm a frame at 60, and its hand, 22.5 cm off the haft before, stayed on it. Seen beside the old way and approved for three swings of three. Over every place those swings can be stopped, both elbows counted: 7.3 before, 1.8 after.
- **A swing that hit nothing hangs, then goes home on its own side.** A last pose stopped and faded to the idle is the wrong default. It should go "from a hanging follow through (not completely stopped) back to idle", and "the blade shouldn't be going back to the center of the crosshair before returning to idle": he has already swung.
  - The weapon drifts on in its own direction, slower and slower, dying away in about .1 s; the way home starts late and gently (`blends.HOME`, `--home`). Give the hands some .3 s more to settle.
  - Where the straight blend crosses the middle of the view, go by a low pose on that side: there by 62% of the time, on to the idle from 30%, overlapping (`--low <second of the clip>`).
  - `check.py --back idle.npz --eye .02,.07` fails a blade that comes within 30 deg of the middle (turned down: 16 and 26; picked: 33 to 51) and a tip under 10 cm/s before it goes home (turned down: 8; picked: 14 and more). An idle that itself points at the middle is not judged.
  - **The next action out of the hang is at full weight before it can hit or block anything**, at every speed, pressed early or late: the blend's time shrinks with the action's speed. Softer looked better and let a block count while the sword was still a metre away. `blends.hand_over()`: the tip against the action alone as the window opens, 0 cm.
  - **A swing stopped by a wall or a block bounces back.** Do not soften it, stick it or let it hang unless somebody asks: that was offered and turned down for every weapon.
- **A change of grip is no slide.** A hand on the blade in a block and on the hilt in the idle: the handle's line tipped over by 176 deg in it between the two poses, the blended place swung through an arc 34 cm out of reach, and the elbow jumped about 20 cm in one frame. Sharing the way makes that worse. Over about 90 deg (`check.py --back` says so; a fist only rolling round the handle does not count, and good swings tip at most 26) turn the solve off for this blend: the hand lets go, follows the plain blend and takes hold where it arrives (`--let-go`): 2.8 cm a frame there, over .24 s.

## Mistakes that cost rounds
| You see | It was | Do |
|---|---|---|
| weapon stops dead at the hit | the goal stands still there | let it move through the target |
| all joints fine, no force | hands low, slow, elbows tucked, no coil | compare speed, reach and coil with a good clip before touching wrists |
| a slash made by the wrist | elbows bent until just before the hit; hands peak early | chest and arms carry it; peaks together |
| a shoulder fills the first-person view | "more body" overdone | chest 30-35 deg each way, shoulder at most 12 cm ahead of the eye |
| the elbow darts 10 cm in a frame | best elbow chosen frame by frame, or arm straight | one solve over the clip; reach under 98% |
| choppy wind-up | every joint turns in its own few frames | all parts share the same progress along the path |
| a stab that looks like a slash | the point sinks and drifts | slide one pose on its own line |
| blade flips over | the edge follows slow or returning travel | follow only above 40% of the peak |
| axe asks the wrist for 168 deg | one-edged weapon in a sword's grip, edge to the user | turn the grip half round the haft |

Every complaint invites overcorrection. Keep the numbers of each version, and when two versions fail in opposite ways, go between them.
