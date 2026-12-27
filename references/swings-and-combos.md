# Weapon arcs, hit frames, combos

Worked examples: `examples/sword_combo/sword_combo.py` (two cuts), `examples/cut_thrust/cut_thrust.py` (a steep cut and a lunging thrust, 60 frames a second). Timing: timing-and-weight.md.

## The path
- **The weapon's head travels one curve that never goes back along itself.** The wind-up is an unbroken curve that ends as the strike, and **each follow-through is the first half of the next wind-up**. A head that returns along its own line reads as a machine. No time for a loop? A short curved lift does it. Look at the path with `render.py --trail` from the front and the side: no cusps.
- **Between two hits the head rests once.** Separate keys for the run-out, the lift and the cock each brake it, and people see "a choppy axe head". Write the way from the hit to the back as one list of points (haft angles and fist together), then let the clock follow the speed: `curves.run_out()` starts at the hit's speed and only falls; the last .2 s are a slow creep. Do the same for the first wind-up out of the idle. `check.py` names every rest when there is more than one.
- Haft angle, fist and the weapon's own turn share that one clock. The fist goes round later than the weapon (about half way when the weapon is at two thirds), or the far arm is not long enough just after the hit.
- Think in weapon, not hand: where the hitting point is and which way the weapon points. The arm follows.
- A downward cut is loaded behind the body. The hang is its highest point.
- **Diagonal or downward cuts** end at hip height with the blade forward and slightly down. Ending at shoulder height bends the wrist 90 deg.
- **Level cuts**: open the arm wide first, cock in the plane of the swing (haft about 24 deg up; upright looks like a baseball bat), and stop before the arm wraps round the far shoulder.
- **Overhead**: hands go up on the weapon's side of the head, the lifting elbow at least 20 cm out from its shoulder.
- **Thrust**: one pose slid along the blade's own line. On line 15 frames before, creep back 3 cm, then 46 cm in 4-5 frames. The angle between blade and travel stays under 35 deg; at 74 it reads as a slash. The point goes 7-9 m/s, not 20-30, and needs no 5-7 times wind-up: what sells it is the straight line, the shoulder behind it and the rear leg stretching (knee under 35 deg by the hit).

## Two hands, two elbows
**Both elbows point out to their own side in every frame, not only at the hit.** This is the fault people name first and most often: "the elbows go inside him". Every joint can be within its limits and the solver content while an elbow folds in before the chest.
- Measure the elbow's turn about the line from shoulder to wrist: 0 hangs, + is out, 180 is up. Keep 45-110; `check.py` prints it for both arms ("elbows' side") and fails two hands on one handle under -10 or over 155.
- Key it: `p.elbow_out(side, wrist, degrees)` as the arm's `elbow` goal, all the time. Wrist limits come second to it.
- After an overhead the arms are nearly straight and the elbows can no longer open: the fists lie one behind the other and the forearms run into each other. Bring the lower fist to its own side of the body's middle and let the haft turn 15-20 deg the other way in the .2 s after the hit: 7 cm between the bones become 12-15.
- Armour is 5-6 cm thick round a forearm: 11 cm between the bones, and 18 cm from the spine's line to the elbow half of an upper arm that lies across the chest.
- Where the forearms cross (the axe carried round to the far side), lift the upper arm's elbow to 75-95 and hang the lower one at 45-50: 5-7 cm stay between the bones. Less and one arm goes through the other.
- **An overhead with a long haft**: both fists over the head and a hand's width ahead of it, both elbows open 95-115, the haft hanging down behind, the chest leaning back 12-18 deg, then folding forward 20-28 into the blow. It needs about .3 s more than a wind-up by the shoulder. A haft over the middle of the head goes through a helmet's crest: hold the fists 4-10 cm to the side.

## The legs under a cut
- **Step into it, do not sink into it.** The front foot lands 55-65 cm ahead of the rear one, about .1 s before the hit; hips go down only 3-5 cm. Feet close together and hips dropping 12 cm looks like sitting down on the blow.
- The rear heel is up 35-50 deg at the hit and the rear knee straightens as the hips pass over. After a lunge walk **through** into the next guard: a jump back from 85 cm needs legs nobody has.
- Order at the start of the cut: hips .04 s, chest .015-.02 s earlier than the numbers you would write by feeling, weapon last.
- After the hit the sword elbow is bent again (over 10 deg) within .1 s.

## The contact
- Decide the **hitting point on the weapon**: middle of the edge for a sword or axe, the ball of a mace, the tip for a thrust. That point is at the target at the hit, not "the sword".
- For a first-person game put the contact on the camera's forward line at the swing's furthest reach. That is where the player aims.
- Arm length at the hit: 90-98%. 93% is an elbow of 137 deg and still looks bent; above 98.5% it locks and pops when it bends again.
- Reach is fixed by moving the body or the target, not by a stronger goal. Missed by more than 5 cm: step further, turn the chest further.
- **The edge leads.** Keep it within a few degrees of the direction of travel while the weapon is faster than 40% of its peak; below that stop following, or the blade flips. Over a whole combo a double-edged sword should roll no more than about 70 deg about its length: cut with whichever edge already leads.

## Hit windows and events
- Store times in the clip's own seconds or frames, so they stay right at any playback rate.
- Open the window as the strike starts, but not while the blade is still behind the body (it would hit the wall behind). Close it about .1 s after contact.
- Sweep the weapon's volume from the last pose to this one, in steps no longer than its thickness. Testing single poses misses fast weapons: an axe head moves up to .9 m in a frame at 30 fps.
- Name the events so that `check.py` can use them: every event beginning with `hit` gets a report.

## Combos
- **One long clip holds the whole combo**, cut by events: hit window opens and closes, "may chain from", "may chain until". Follow-through then flows into wind-up by construction, with nothing blended.
- If the player does not go on: hold the clip where it is and blend the layer out to the idle (.3-.6 s). End the last clip on its follow-through and let that blend do the return.
- Later wind-ups are shorter than the first: the body is already coiled.
- Every one- or two-frame hold between blows is seen as a stutter. If the weapon's speed touches zero in the middle of a combo, a key is there twice: delete one.
- Attacks begin and end on the idle's first frame unless they chain.

## Blocks, parries, reactions
- A heavy weapon blocks, it does not flick: shaft across, sink under the blow, hold .25-.3 s, heave off.
- A blocked attack can simply play **backwards** from the moment it is stopped (.8 of the speed), hits off. It is cheap and reads well, if the wind-up has no pop and no prop changes hands in it. Mute its sound events in reverse.
- The one who is hit answers in the same frame, but a throw needs about 4 frames to develop.
- A flinch as an additive layer: peak on frame 3 (30 fps), a small rebound at 12, zero at 15; the head a frame or two after the chest.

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
