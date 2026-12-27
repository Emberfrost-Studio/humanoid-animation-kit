# Reading reference video

Use before you animate anything you have not measured before. The aim is a table of numbers, not a mood.

## How
1. `python scripts/tools/video_frames.py ref.mp4 sheets --fps 2` for the whole clip, to find the move.
2. The move alone at 12-15 fps (`--start --end`), 24 pictures a sheet.
3. The quarter second round each contact at the video's own frame rate, cropped (`--crop w:h:x:y`) and large.

At thumbnail size agents mix up left and right limbs and near and far arms. **Enlarge before you name a limb**, and say which side the camera is on. If the clip is mirrored (`--mirror` undoes it), write that down first.

## What to write down
| For a walk or run | For a blow | For acting |
|---|---|---|
| seconds between footfalls | second of: start, coil done, hang, contact, slowest after it, back | second of: trigger, eyes, head, chest, hand, final pose |
| step length against leg length | how far hips and chest turn, in which order | how much of the look is eyes, head, trunk |
| feet: distance from one line across | where the hand and weapon are at each of those moments | what keeps moving during the pauses |
| upper arm and elbow at both extremes, and with which foot | elbow at the coil and at contact | how long nothing new happens |
| when the rear foot leaves, compared with the weight shift | which foot steps, and how long before contact it lands | |

Measured on a filmed brisk walk: upper arm 20 deg behind to 17 ahead, elbow about 15 to 40, each arm with the opposite foot, feet 10-16 cm apart across, .65 s a step. A first animated version beside it had elbows held at 45-86 deg and feet 17-26 cm apart: the table named the fault ("stiff") at once, after pictures alone had not.

## Using it
- **A reference gives ranges; the character gives the dose.** The full arm swing of that brisk walk was far too cheerful for a grim fighter. A third of the swing with the same legs and feet was right.
- Measure your own best clip too, with `check.py`. It is the most useful yardstick for the next one: same camera, same body, already liked.
- Scale by leg length, not by height. The library does this for you (all its lengths are for a leg of 80.6 cm).
- Learn timing and mechanics from footage; write your own motion. Do not trace someone's animation frame by frame into a product.
