# Cloth, capes, hair on a moving body

`scripts/blender/cloth.py` moves bone chains. It wants a rig whose skirt, cape or hair hangs on chains of 3-6 bones, first bone parented to the body. Example settings: `rigs/box_human_skirt.cloth.json`.

- **Use the same small solver in Blender and in the engine**: points at the joints, Verlet at 60 steps a second, lengths kept from the root down, capsules for the legs. What you preview is what the game shows. Bake cloth into the clip only where it lies on the floor (a death, a rise) or for film.
- **Chains**: skirt 8-14 round, robe 12, cape 5-7. Fewer than 12 round need fat legs and a flat `tent`.
- **Legs push one way.** Each front chain is pushed only forward, each rear one only back (`push`). Otherwise a fast leg passes a chain and traps it on the wrong side.
- **Hidden legs get fat capsules** (12-17 cm radius under a long robe or with few chains); thin ones slip between two chains. Bare, visible legs get their real thickness.
- **No capsule for the feet**: a hem that catches on the toes flicks up.
- **In-place walks need their real speed** (`travel`), or the cloth hangs as if he stood still. This is the most forgotten setting.
- **Loops**: play 2 laps before recording (`--laps 2`). **Clips that follow each other**: simulate one long take, then cut.
- Avoid deep crouches in a floor-length robe: half a metre of slack cloth thrashes. With hidden legs keep the knees from folding fast; a few centimetres of foot slide cannot be seen, a knee poking through can.

| | stiffness root / tip | follow | damping | max speed |
|---|---|---|---|---|
| cape | .008 / 0 | .6 | .2 | 3 |
| robe, front | .05 / .02 | .7 | .28 | 4 |
| robe, sides and back | .12 / .05 | .7 | .15 | 4 |
| sleeves | .03 / .006 | .5 | .15 | 4 |
| skirt with visible legs | .02 / .005 | .75-.8 | .25-.3 | 1.5-4 |
| hair | .10 / .04 | .6 | .2 | 3 (gravity 3) |

**Look at** mid-stride from front and side, and the frame where the thigh is highest. The script prints the hem's hardest jerk: 2-4 cm a frame is lively, over 6 flickers.

| You see | Do |
|---|---|
| thigh through the front | fatter capsule, smaller `tent`, `push` straight ahead |
| skirt puffs like a lampshade | thinner capsules, more chains |
| cloth lags and stretches in a dash | more `follow` |
| hem flickers | more damping, lower max speed |
| cloth pops where clips join | one take, then cut |

## Skin that survives animation
- The shoulder joint must sit in the middle of the shoulder ball. 7 cm too low broke every raised arm until it was moved.
- The collar bone takes about a third of the arm's lift beyond 30 deg, 18 at most. The solver does this; a rig whose shoulder skin has no collar weights will not show it.
- Spread the forearm's twist over a twist bone: weight goes over from 20 to 4 cm before the wrist, the bend from 5 before to 6 after. At most 4 bones a vertex.
- Test weights in raised-arm and mid-stride poses on a flat bright colour, before animating. Gaps never show at rest.
- If fingers do not move, the hand's skin may hang on the hand bone alone: curl one finger to 90 deg and look.
