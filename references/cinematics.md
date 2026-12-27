# Cinematic scenes

Examples for `scripts/blender/stage.py`: `examples/scene/shots.json` (a walk-up and a throw, five shots).

## Order of work
1. **Clock file**: every named moment of the scene in seconds. Motion, cameras, sound and effects all read it.
2. Each performance as a clip, checked alone.
3. **Grey film**: the whole scene, real cameras, all motion, plain light, no shadows, the time burnt in. First a sheet of stills (`stage.py` without `--mp4`), then the film. Get a yes to *this*. Motion, timing and cameras change here for the price of seconds; after lighting they cost hours.
4. One rough still for any new look (light, colour, set), and a yes to that.
5. Only then: costume and cloth over the approved motion, light, a half-size rehearsal of the whole scene, the final render.
6. Check the frames: missing, doubled, flickering, single frames that fit neither neighbour.

After grey, look again for what grey could not show: weapons through helmets and props, things that existed only as stand-ins, the set seen from its open side.

## Camera
- Full-frame lenses (36 mm sensor): first person 18, wide action 20-26, a person 28-39, a held close shot about 45.
- Put the lens where the weapon's **whole arc** and the contact are in the picture, between the two people. Most "failed" hits in reviews were good hits outside the frame or behind a back. Move the camera, the time by .2 s or the actor by .8 m.
- Stay on one side of the line between two people, so each keeps his side of the picture. If shot 2 looks back at shot 1, its camera is on the same side.
- Calm scenes: level, no roll, walking pace, 3 s a shot. Fights: a little hand movement (`shake` .3-.5).
- On a reveal the camera holds still and the creature moves.
- Low camera and a tall stance for a hero; leave room for raised weapons.
- An impact: the body that is hit, the bite of the weapon, a jolt of the camera (.25-.8 deg, gone after .13 s), in that order of worth.

## Cuts
- Cut on movement: the action begins before the cut and ends after it. A change of clip for the same person hides exactly there.
- **Nobody is somewhere else after a cut.** Print where everybody is on both sides of it; more than .7 m of unseen travel must be meant.
- Put hits and cuts on moments that exist in both rates (clips 30, film 24: sixths of a second). When you resample motion, blend neighbours; the nearest frame stutters.
- Things that appear or vanish at a cut switch between two frames, or motion blur smears them.
- Fades .25-1.2 s. The last look: 2-3 s.

## Film fights
- Few heavy blows, real rests. Guard - wind-up - held breath - strike - bite - follow-through - slow recovery.
- Two different guards in turn (weapon on the shoulder, low beside the leg). No twirls, no figure eights; the weapon's head turns 200 deg at most in one go.
- **Shoulders quiet, elbows wide**: collar bones up at most 14 deg (20 at the top of an overhead), elbows 30 cm or more from the spine.
- While the arm rests, the rest lives: small steps, breath, the gaze going to the next opponent.
- The background counts. One quick figure far back drew every eye. Compare how many *pixels* a frame each hand and blade moves.
- Leaps: knees load, legs stretch fully, 20-30 cm of height, one leg leads.

## Changing an approved scene
- **Change only what was named.** Lay the new shot beside the approved one at the same moments before you send it.
- Mend a stretch: solve only that stretch and blend it into the approved clip over .15 s at both ends. A full new solve never lands on quite the same motion, and people notice.
- "Slower" and "faster" change the time map, never the poses.
- If a wish can be read in two ways, say it back in plain words or show a still first.
- One table holds order, lengths and fades of the scenes.
