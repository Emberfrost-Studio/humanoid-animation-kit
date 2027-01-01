# Hands, grips, held things

## Wrists
- Measure from the **straight** wrist, never from some idle: a borrowed idle used as "neutral" was itself bent 57 deg.
- Comfortable: about 20 deg bend, forearm turned within 65-75. Real limits: 60 toward the palm, 65 toward the back, 24 to the thumb's side, 38 to the little finger's. Idles and holds stay in the comfortable part; a fast swing may touch the limit for a frame or two.
- **The body leads, the weapon follows.** Placing the weapon first and letting the wrist take up the rest gave 98 deg wrists and axes without weight.
- No wrist can hold: a blade pointing ahead with the fist at shoulder height; a blade along its own forearm; something upright with the hand *behind* the hip. Move the hand.
- Keep the wrist at least 27 cm from its own shoulder, or the arm folds shut and the elbow is thrown about.
- Share the palm's turn along the arm. The forearm takes the roll, the wrist only bends. With twist bones: one bone takes about 75% of the hand's roll (the baker does it).

## A fist round a handle
A hand that holds a weapon closes round it by itself (`hands.HOLD`, measured on a slanted grip) unless you set its fingers. That passes the checks; the steps below make it fit your weapon.

1. Say how the handle lies in the palm: `bar=(.36, .93, 0)` is 21 deg aslant toward the fingers, as people hold a sword; `(0, 1, 0)` is square.
2. Start from `grip(side, wide)`. `wide` may be four numbers, index to little finger, because a slanted handle is not equally far from each.
3. Bake, then `grip_check.py`. Fingers between -.4 and +.3 cm of the surface are a real grip; below -.6 the handle is inside. Correct the widths. Two rounds are normally enough.
4. Look at the four close pictures. Check the thumb against everything it could touch: round a bottle it went through the cap while the body of the bottle was clear. The thumb lies **across**, over the first two fingers or along the handle. A straight thumb, or one turned out only at its root, is the first thing people see.
5. Do not move the weapon to fix a grip once its motion is approved. Change only fingers, thumb and the arm that does not carry it.

Curl of a fist (knuckle, middle, tip joint): round a sword grip 55-68, 82-85, 48 deg; round a thin wire 68-78, 92-98, 50. The curl grows from index to little finger. Measure to the skin, not to a bone or a plane: a thumb 2 cm off passed a plane test. Gloves are thicker: check with the thickest pair, and leave 1 cm to glass.

## Hands without a weapon
- Give a hand .15-.25 s to open or close. Begin to open before it arrives. Never change in one frame.
- Reaching: the forearm does it, the wrist stays nearly straight. Let the hand come to the thing, **then** close.
- **A long reach comes from the body.** Turn and lean the chest into it and put the goal where the elbow stays bent. A hand held out at the arm's full length takes its last centimetres from the collar bone, and the shoulder comes 10 cm out of the armour: turned down as an arm going through the breastplate. `check.py` fails it, and the solver names a goal held out of reach before it starts.
- A free hand held before the chest gets its goal from the chest (`p.from_chest(...)`), never from the room: the chest leaned forward 10 cm and a forearm that stood still ended inside the breastplate. Then `touch.py --around` on the bulkiest armour (checking.md, 1b), and look: a hand wholly under a plate reads as touching it.
- Fingers never move together; ripple them by 1-9 frames.
- A free hand has a job in every pose: guard, balance, pointing the attention. A forgotten free hand hangs like a glove. In a one-handed blow it is thrown back as the weapon goes out.
- Two hands that meet must press against a common plane, not pass each other.

## Held things: times and places that worked
| Thing | Numbers |
|---|---|
| drinking, 2.5 s | rim at the lips .65 s, empty 1.75, back 2.5; bottle tilts 86 to 126 deg with small returns between gulps; trunk leans 7 deg at most. Key the rim at the mouth and derive the hand |
| throwing something small | wind-up .3 s (chest 24 deg round, 5 back), throw .55 s, let go .1 s into it, hand about 15 m/s and still going forward after it |
| pouring something out, kneeling | one knee down in 1.4 s, 10 s in all, up again in 2. The bottle tips over 91 deg in .9 s, and forearm and elbow turn it: the wrist bent 14 deg at up to 59 deg/s; 38 at 121 was turned down as "a bit much". It goes on tipping slowly (to 129) while it empties. Give the mouth the goal and derive the hand; a round thing also needs the fingers' way (one `Goal((1, 0, 0), ...)` in `ways`), or the hand rolls round it and back |
| shield | up in .25 s; a blocked blow pushes it back 10 cm in 4 frames, recovered by .4 s. Roll a round shield until the knuckles line up with the forearm |
| lantern | hangs on its own pivot about the wire and swings as a pendulum (about 1 Hz); no fixed grip stays plumb in both a low and a raised hold |
| bow | bow arm 95-98% straight, wrist straight, drawing fist under the jaw, that elbow in line with the arrow. Drive the string from the arrow's nock, never key it. After the loose the bow fist jumps ahead, then rocks back |
| bandage | a forearm cannot go round in a full circle: swing the palm down, side, up and back while the roll goes round; the other fist gives about 1 cm |
| drawing a sword | trunk turned 30-36 deg toward the hip, scabbard tip back; hand on hilt to blade clear .4 s |
| drawing a sword off the back | `examples/draw`, its way searched, not written (below). By numbers: elbow out to the side at shoulder height, hand 20 cm above and behind the shoulder joint, thumb toward the blade. 16 cm out along the blade, then the forearm rises, thumb back and palm toward the head, over the shoulder (the grip 20 cm above the eyes, 35 cm out) and down into the guard; .8 s without a stop. Steer the elbow by a direction (outward), not by its turn about the arm: that turn changes its sign behind the shoulder. Look at horns, shoulder plates and how far the armour holds the sword off the back |
| casting | pull back 24 cm with the chest, 37 cm forward with a 46 deg flick; fingers claw in, then snap open index first; the hand goes on down and away |
| gathering before a cast, first person | the hand sinks about 12 cm from the idle, then rises at one even speed (an eighth of the time to start, a fifth to stop) and never leaves the view. 25 cm down was turned down: "goes downwards too far, causing the cast hand to rise too fast". Judge it at the SHORTEST cast, there it is worst: 1 m/s was picked, 2.8 turned down, and the same clip at four times the length looked calm (.5). `check.py --raise r --speed ...`. One pick for one gesture: a default, not a law |
| a heavy thing onto the shoulder | knees sink .4 s, heave .9 s, second hand lets go .6 s later. Then the haft must **lie** there: its line 7-8 cm above the shoulder joint, seen from the side and from behind, not at the height of the jaw. The elbow hangs at the ribs, the fist stays high in front of the breast; if the wrist still runs out, let the haft lie up to 20 deg aslant in the palm |

## A way nobody can write: search it
Over the shoulder, out of a sheath, round the head: you know where the hand begins and ends, and every path you write runs a joint out. `hak.search.hand_way()` looks for one in about 10 s: joints inside their limits, elbow on its own side, weapon, guard and forearm clear of head, trunk, legs and whatever you name in `keep` (a horn, a shoulder plate). `follow()` makes the arm of it; the timing stays yours.
- Leave the third part of an end pose `None` and the arm chooses how the hand sits round the grip. If `way.over` names a joint at progress 0 or 1, no way can help: move that end. The wrist wants 25 cm or more from its own shoulder.
- Give the empty hand's way to the hilt the same treatment, from a pose with the hands up in front. From a hanging arm the shortest way goes behind the back, and nobody draws like that.
- One start always ends in the same dead end: three runs agreed to a hundredth on a way with the wrist 28 deg too far, and another start found one with nothing over. So it begins six ways.

## Solving a hard hand
The right hand's own axes are mirrored (their determinant is -1): to build that hand from a handle and an edge, take `-cross(bar, edge)` as the third axis, or it comes out half a turn wrong.

If the arm must reach a fixed place (a wall, another body, a second grip), there are two free turns left: the hand about the handle and the elbow about the shoulder-wrist line. Choose both **for the whole clip at once**, by dynamic programming over a grid (hand turns of 10 deg, elbow steps of 10-15) with a price on strain and on change per frame, then smooth lightly. Choosing the best angle in each frame alone gives flips of 26 deg. `hak/flow.py` does the equivalent with smooth curves.
