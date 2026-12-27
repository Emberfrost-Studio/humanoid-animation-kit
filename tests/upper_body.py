"""python upper_body.py rig.json out.npz: a two-handed blow on the upper body only, over a given standing pose. The legs stay as they were, both fists turn the haft as one, no elbow snaps straight."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hak.arms import dot, norm                                 # noqa: E402
from hak.body import Rig, standing                             # noqa: E402
from hak.curves import clock, key                              # noqa: E402
from hak.flow import Arm, Goal                                 # noqa: E402
from hak.performance import UpperBody                          # noqa: E402

rig, t, apart = Rig(sys.argv[1]), clock(0, .8), 16.
base = standing(rig)
p = UpperBody(rig, t, base, key(t, .04, (0, -30, 0, 0), (.4, 15, 8, 0), (.8, 30, 8, 0)))
around = np.radians(key(t, .03, (0, 80), (.4, -5), (.8, -80)))                 # from his right to his left
haft, lead = np.column_stack([-np.sin(around), 0 * t + .15, np.cos(around)]), np.column_stack([np.cos(around), 0 * t, np.sin(around)])
grip = p.eye + np.column_stack([-22 * np.sin(around), 0 * t - 30, 20 + 40 * np.cos(around)])      # further than he can reach
arms = {s: Arm(spots=[Goal(0, grip + norm(haft) * d, 1)], ways=[Goal("bar", norm(haft), 3), Goal((1, 0, 0), lead, .5)], edge=(1, 0, 0), open=30) for s, d in (("l", 0), ("r", apart))}
p.arms(arms, both=("l", "r", apart, 1.))
p.fingers("l", (0, "grip", 0)), p.fingers("r", (0, "grip", 0))
p.held("axe", "l", length=130, back=10, width=45, kind="double axe")
p.save(sys.argv[2], fps=60, name="upper_body")
(at_l, up, edge_l), (at_r, _, edge_r) = p.fist("l"), p.fist("r")
apart_by = np.linalg.norm(at_r - at_l - up * apart, axis=1).max()
turned = np.degrees(np.arccos(np.clip(dot(edge_l, edge_r), -1, 1))).max()
long = max(np.linalg.norm(q.at[f"hand_{s}"] - q.at[f"upperarm_{s}"]) for q in p.poses for s in "lr") / (rig.upper + rig.fore)
still = max(np.abs(q.at[b] - base.at[b]).max() for q in p.poses for b in ("pelvis", "foot_l", "foot_r"))
print(f"fists off the haft {apart_by:.1f} cm, turned against each other {turned:.0f} deg, longest arm {long:.0%}, legs moved {still:.2f} cm")
assert apart_by < 2 and turned < 20 and long < .99 and still < 1e-6
