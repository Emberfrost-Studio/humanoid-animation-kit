# Examples

Each is one file that writes a `.npz` clip; the GIF beside it is that clip on the plain test humanoid. The motion is written from numbers, no capture and no store clips, under the same licence as the code.

| Folder | What it shows | Seconds |
|---|---|---|
| `first_clip/punch.py` | the smallest whole clip; copy this | 1.6 |
| `first_clip/swipe.py` | a rake with an empty hand: a hang, one arc across, a step under it, a run-out past his other side | 2.8 |
| `walk/stride.py` | a steady walk at any pace that loops, from its joints; `--speed --cycle --arms --lean --way`, `--aimed` for games that hold the chest to the aim | 0.6-1.5 |
| `walk/walk.py` | a loop from footsteps; `--mood calm, brisk, heavy`, `--beat --stride --width --swing`, `--limp .1` | 1.2 |
| `run/run.py` | a loop with real flight | .66 |
| `sword_combo/sword_combo.py` | two heavy cuts that chain, two hands, a rest, one hand lets go, a tall last pose | 5.8 |
| `cut_thrust/cut_thrust.py` | a steep cut, then a lunging thrust, one-handed heavy sword; by an agent who knew only this kit | 3.6 |
| `two_handed/heavy_blow.py` | both hands on one haft, body behind the blow, a long rest, he rises over his front foot and stands | 4.6 |
| `draw/draw.py` | a sword drawn from the back, over the shoulder: the hand's way is searched, not written; the sword hangs on him until he takes it | 2.3 |
| `throw/throw.py` | a grab, lift and throw: one written, one simulated from his hands (needs both rigs) | 4.2 |
| `duel/duel.py` | **a fight of two**: a finished performance (`axe_fighter.npz`) gets an opponent, contacts read from his clip; lock, kick, last blow, simulated fall | 5.2 |
| `scene/shots.json` | a grey film with cuts from the clips above, for `stage.py` | 8 |

Run: `python examples/walk/walk.py rigs/hero.json out/walk.npz`. The throw takes `attacker_rig victim_rig out_attacker out_victim`. The scene wants the clips in `out/` as the self test writes them.

## `film/`: finished performances, motion only
Keyed by hand and by code for a game's title film and character screen, then solved again on the plain humanoid. No source script goes with them. Use them as they are, bake them on your rig, take them apart with `check.py` and `render.py`, or write an opponent for them as `duel.py` does.

| Clip | What it shows | Seconds |
|---|---|---|
| `walk_up_wary` | a wary walk up to camera, lantern out in front, sword low; a stop at a sound, a look, on again | 13 |
| `act_axe_to_shoulder` | acting: comes in three steps, sinks under a heavy axe, heaves it out of the legs onto the shoulder, stands tall | 8.6 |
| `act_mace_to_sky` | acting: comes, stands still, one long sweep of the arm to the sky, eyes on it, down again | 10.2 |
| `act_open_book` | acting: a wizard: his book stays hanging in the air by magic when he lets it go, hands part, come together, are thrown apart, the book sinks back | 10 |
| `act_blade_in_fist` | acting: lays the blade in the other hand and draws it through slowly, eyes on the viewer | 9 |
| `charge` | a full run behind a shield, sword raised; irregular on purpose, no loop | 5 |

All six pass `check.py`; the pops it lists are feet in quick steps and hands that let go. `duel/axe_fighter.npz` comes from the same film and has one wrist 3 degrees past its limit for a tenth of a second.
