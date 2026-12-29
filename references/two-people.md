# Two people: grabs, throws, fights

Examples: `examples/throw/throw.py`, a grab, lift and throw: one acts, one is simulated. `examples/duel/duel.py`: an opponent for a performance that is already finished.

## The method
1. **One clock, one space, one file.** Both bodies are written together. Cut into clips afterwards.
2. **The active one first**, against the place where the other will stand. His hands go to a spot on the other's body, not to a spot in the air.
3. **The passive one is derived from him.** From the grip on, the victim hangs from the attacker's finished hands (`Ragdoll.hold`) and is simulated with muscles. Hand and chest cannot separate, and the fall has real weight.
4. **Muscles, not a limp doll.** A limp body looks dead, a keyed fall looks placed. Give the simulation shapes to pull toward (`shape`, `shapes`: kicking, clutching, guarding the head, lying) and change the strength over time: legs 1 while he struggles, .4-.8 in the air, neck 1.5 just before the floor so that the head is guarded, all of it .2-.4 once he lies.
5. **Contact in more than one place.** Two fists on the chest alone make him swing like a coat on a hook. In the example the forearms bear against the ribs, his hands hang on to the attacker's arms, and the attacker's legs and trunk are solid (`beside`). His hands take the arms from the outside, 6 cm off their middle line, or four forearms run through each other.
6. The attacker carries the load near his body, elbows bent, and leans back against it (`balance(where, share)`).

7. **A grab begins at arm's length and stays there a moment**: elbows 40-50 deg at the grip, bent to 100 over .5 s, first up, then in. Pulled in at once, the two heads meet (it happened at .18 s after the grip). Stiff neck and trunk of the victim until he hangs (4-5 times the usual strength).

## Timing that reads
See it coming (.3 s of reach at least; a game needs far more: 1.5-1.8 s before a grab that hurts) - grip, and everything gives a little - lift .5 s - a hold long enough to understand, .4 s in a fight, 2-3 s for a monster showing off - wind back .3-.5 s - throw .25-.35 s with a step - hands open a frame or two before the arms are straight - he follows through and watches.

The victim's side: kicks out of phase (about 2 Hz), clutches the wrists that hold him, folds round the pull. Order on the floor: shoulders and palms, hips, head, then the legs slap down. If he must get up again, let the palms land beside the hips, fingers toward the feet: beside the head they turn the arms inside out on the way up.

## Contact in general
- A glancing look says "touching"; measure it. Fists and chest under 1.5 cm at the grip; `check.py --partner` lists the nearest parts of the two bodies (negative = inside each other; the kit's capsules are round, so 5-8 cm of overlap at a tight grip can still look right: look at a close picture).
- Animate against the other's **real** motion, not a stand-in, and run it again after every change of his path.
- Different sizes: the tall one must bend his knees and trunk until the hands meet the other at chest height. A 3 m body reaching a 1.8 m man went down half a metre.
- Things that happen between two people (hit, block, grip, let go) stand in one table of seconds; motion, sound and effects all read it.

## In a game
- The server decides that the grab succeeds. **One message starts it and every machine plays both sides from the same start time.** On each screen the victim hangs from the attacker as shown *there*.
- Slide the victim to the authored distance over the first frames. Turn his own input, look and weapon off.
- The grabbing clip played on without a victim is the miss: write it so that the fist closes on air and the body overbalances.
- Death, disconnect and interruption all go through one clean-up, with a time limit behind it.
- Victim's camera: do not ride the head. Glide to a clear spot at the side, 3 m off, and back at the end.

## Fights
- **An opponent for a finished performance** (`duel.py`): print the partner's path; list the contacts with second and place; make them goals **read from his clip**, not numbers typed in; between them give the new man his own weight, steps and eyes. In the example the blade follows a point on the axe's haft within 1.7 cm for a second of shoving.
- While weapons are locked the one gives way as the other presses, a little less and a little later. Two people who push and do not move are made of wood.
- The one who is hit moves because of the hit: the kick's foot is at the belly at that frame, the trunk folds 30 deg within .1 s, the feet are thrown back after it. Belly and sole 25 cm apart looked like a mime; 15 is contact once the body has thickness.
- From the blow that ends it, simulate: a push of .1 s at the point that was hit (900 N; 1.8 kN threw his hips from under him, and the dead man sat up). Push at the lower ribs and a little downward: he topples as one piece, head on the floor .6 s later, and never rises again. Then strength out of the legs first (1 to .1 in .7 s), arms, trunk, neck last.
- **The dead let go.** A weapon left in a simulated hand stands in the air like a flagpole. Let it fall by itself .1 s after the blow, turning evenly (300-450 deg/s) about its balance point, one bounce of 4 cm, flat.
- **Once he lies, stop acting.** Take the shape he has at that moment as the muscles' goal and keep a fifth of the strength. Pulled toward another pose, a lying man rolls and kicks.
- **Nothing stops on the way down.** Propped on a hand, nearly still for .37 s, he looked stuck; .2 s was enough, with the head sinking and the arm giving way. Hips, chest, head and legs land one after the other.
- **At rest he is only weight.** Wrists 5 cm up with the fingertips on the floor look alive. One hand rolls over on its back, the other lies on its heel, fingers uneven; forearms and shins rest on the floor or on him; nothing under the floor. At the end nothing moves at all: `clip.comes_to_rest()` runs a simulation down, which else creeps on. `check.py --as death`; the throw's victim, cut off while he still settles, does not pass it.
- Name every contact in a table: second, kind, who, which point. Two blows in three seconds are plenty for heavy weapons.
- A blow passes the other by 5-45 cm when it misses, touches within 5 cm when it hits.
- He who waits, waits at a distance with his guard up and moves; nobody swings at nothing or stands with hanging arms.

## Settings of the ragdoll
Position-based dynamics, 960 steps a second, 8 s of processor time a second or less. Masses for 80 kg from body tables; `girth` for armour. If it explodes: a hold that starts far from the body. Close the first gap over .1 s (`slack` in the example). If it jitters while lying: less tone, more friction. If it folds like a cloth: a third contact, more trunk tone.
- **Pull slowly at first.** Fists that go back 18 cm in .15 s take the chest along and leave the hips: the man folds 45 deg and springs up again, which reads as a headbutt. Over half a second he comes in one piece (15 deg at most).
- **A dead arm still needs a goal.** With no muscle it is flung up when the body lands and stands in the air like a greeting. Give it a place on the ground or across the belly, seen from how he *lies* (on his right side "out to the left" is up), and a tone of about .5 for the first second, then .1.
