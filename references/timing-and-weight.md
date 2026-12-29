# Timing and weight

## Contrast, not top speed
The same peak speed looks strong after a slow wind-up and weak after an even one. **A strike's peak should be 5-7 times the wind-up's typical speed.** Evenly spaced keys give about 2.5 times and read as one speed. `check.py` prints this for every event named `hit...`.

Shape of a blow:
1. Wind-up, a little slow, along one curve **and in one move**: it speeds up once and slows down once, into the hang. A raise with several bumps of speed stutters; every third frame on a sheet does not show it, every frame does. `check.py` fails it.
2. **Hang**: the last 3-6 frames (at 60 fps) creep at 1-3 m/s. Never frozen. Heavy two-handed blows want .25 s or more at the top; .10-.15 s was tried and read as rushed. "Too slow" and "I could not see it coming" have one cure: hold the hang a little longer, then let go quicker.
3. Strike, over in .10-.17 s.
4. Follow-through nearly as fast for 4-5 frames, then it drifts out.
5. Recovery, slow. This is where the weight is told.

## What sells weight
- **The hips.** A one-handed slash: hips 13 cm back in the coil, 23 cm forward through the blow, 17 cm down. A heavy two-handed slam drops them 25-30 cm.
- **The step lands just before the hit** (.03-.12 s), and the hit goes over that foot. Long before: a step and a blow, two separate things.
- **Hands, chest and weapon peak within 2-3 frames of the hit.** When the hands peaked early, the wrists did 67% of the work and it looked like a flick; aligned, 36%.
- **The chest turns** 80 deg or more through a slash, 45-50 deg of it beyond the hips in the coil.
- **The weapon trails the hand** (80-105 deg to the forearm when cocked) and passes it only in the last frames.
- **It bites and goes on.** At contact the weapon may lose half its speed for 2-3 samples; that jerk is the impact. Then it runs on at 70% or more. A weapon that stops at the hit is the most common fault of scripted blows: it comes from a goal that stands still at the hit. Let the goal move through (`target + (t - HIT) * velocity`).
- **Rests.** The hand of a good film fighter is slower than .5 m/s about 45% of the time. One that everybody called frantic, with every contact and joint correct, rested 6%. Few heavy blows with real rests between beat many.
- A heavy weapon never stops dead at the end either: overshoot for 6 frames, nearly at rest after about 12, and then it **drifts** on, slower and slower, until the next motion takes it. Arms, chest and weapon stop one after the other and start one after the other: see swings-and-combos.md, Combos.

## Speeds that looked right (kit-sized man, tip of the weapon)
| | Wind-up m/s | Hang | Peak | Start to hit, s |
|---|---|---|---|---|
| one-handed sword, fast game | 8 | 1 | 38-46 | .4-.55 |
| mace | 3-7 | 2-3 | 28-38 | .70-.76 |
| one-handed axe | 3-7 | 1-3 | 37-44 | .52-.65 |
| two-handed axe | 1-5 | 1-2 | 28-41 | .9-1.1 |
| film: heavy two-hander | 1-3 | <1 | 17-21 | .8-1.1 |
| film: one-handed mace | hand under 1.8 | | head 10-14 | .65-.85 |

Games play faster than film. Over 26 m/s in a film shot reads as a cut frame.

## Retiming
Design the path first, then the timing. A separate monotone curve from clip time to path time lets you slow the wind-up or burst through the hit without touching a pose. "Slower" and "faster" change that map only. **"The swing" is the strike only**, from the end of the wind-up through the hit: asked for swings 15% slower, people did not mean wind-up or follow-through. Ask when it is not clear. When someone asks for "15% slower between the blows", stretch only from the end of one follow-through to the start of the next strike.

Slow motion in film is the same thing for everybody in the scene, debris included: .08-.18 of normal speed at a contact, .25-.35 for a raised blade.

## Physics that comes free
- The body falls over unless its centre of mass is where the feet can hold it. `Stand` and `Walk` solve that over the whole clip (x'' = g/h (x - pressure)): sway, the lean before a step and the settling come out by themselves. Hand-keyed hips look like sliding.
- He leans away from what he holds out. Call `balance(weapon_middle, share)` after the arms and solve the arms again.
- In the air there is only gravity: a run or leap whose height is a sine looks like skating. `Run` uses free fall between a half-sine of push.
- What hangs lags and overshoots: `spring(signal, hertz, damping)`: head 3.4-4.2 Hz, chest 1.6-1.9, a held object 2.8-3.4, damping .7-.9.
