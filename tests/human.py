"""Does the reader of recorded movement give back what went in? Writes one of our own clips as a BVH of another size, facing another way, with other names and at another rate, and as a neutral table,
and compares every curve with the clip's own. Then: a clip lies inside its own range, and a different walk does not.

    python human.py walk.npz other.npz [out_folder]"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from hak import human                                          # noqa: E402
from hak.body import ry                                        # noqa: E402
from hak.clip import Clip                                      # noqa: E402

NAMES = {"thigh": "Hip", "calf": "Knee", "foot": "Ankle", "toe": "Toe", "upperarm": "Shoulder", "forearm": "Elbow", "hand": "Wrist"}


def write_bvh(clip, path, size, heading, fps, times=4):
    c = clip.repeated(times) if clip.loop else clip
    x = np.arange(0, len(c) - 1, c.fps / fps)
    i, k = x.astype(int), (x % 1)[:, None]
    turn = ry(heading)
    at = {s: ((c.place(s)[i] * (1 - k) + c.place(s)[i + 1] * k) @ turn.T) * size for s in human.SPOTS}
    # a joint's own axes: Y down its bone; so the file has real turns in it, not only places
    tree = [("Hips", None, (at["thigh_l"] + at["thigh_r"]) / 2, None)]
    for s, side in (("l", "Left"), ("r", "Right")):
        for chain in (("thigh", "calf", "foot", "toe"), ("upperarm", "forearm", "hand")):
            for n, p in enumerate(chain):
                tree.append((side + NAMES[p], "Hips" if n == 0 else side + NAMES[chain[n - 1]], at[f"{p}_{s}"], at[f"{chain[n + 1]}_{s}"] if n + 1 < len(chain) else None))
    R, place, lines, rows = {}, {n: a for n, _, a, _ in tree}, [], []
    for n, up, a, end in tree:
        R[n] = np.tile(np.eye(3), (len(x), 1, 1))
        if end is not None:
            y = end - a
            y /= np.linalg.norm(y, axis=1, keepdims=True)
            z = np.cross(turn @ [1., 0, 0], y)
            z /= np.linalg.norm(z, axis=1, keepdims=True)
            R[n] = np.stack([np.cross(y, z), y, z], -1)

    def zxy(M):
        return np.degrees(np.column_stack([np.arctan2(-M[:, 0, 1], M[:, 1, 1]), np.arcsin(np.clip(M[:, 2, 1], -1, 1)), np.arctan2(-M[:, 2, 0], M[:, 2, 2])]))

    def joint(n, up, deep):
        pad, local = "\t" * deep, place[n] if up is None else np.einsum("nji,nj->ni", R[up], place[n] - place[up])
        rows.extend([local, zxy(R[n] if up is None else np.einsum("nji,njk->nik", R[up], R[n]))])
        lines.extend([f"{pad}{'JOINT' if up else 'ROOT'} {n}", pad + "{", f"{pad}\tOFFSET 0 0 0", f"{pad}\tCHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"])
        kids = [m for m, u, *_ in tree if u == n]
        for m in kids:
            joint(m, n, deep + 1)
        if not kids:
            lines.extend([f"{pad}\tEnd Site", pad + "\t{", f"{pad}\t\tOFFSET 0 1 0", pad + "\t}"])
        lines.append(pad + "}")
    joint("Hips", None, 0)
    table = "\n".join(" ".join(f"{v:.5f}" for v in r) for r in np.column_stack(rows))
    Path(path).write_text("HIERARCHY\n" + "\n".join(lines) + f"\nMOTION\nFrames: {len(x)}\nFrame Time: {1 / fps:.7f}\n{table}\n")
    with open(Path(path).with_suffix(".csv"), "w") as f:
        f.write("second," + ",".join(f"{s} {a}" for s in human.SPOTS for a in "xyz") + "\n")
        for j in range(len(x)):
            f.write(f"{j / fps:.5f}," + ",".join(f"{v:.5f}" for s in human.SPOTS for v in at[s][j]) + "\n")


def main():
    clip, other = Clip.load(sys.argv[1]), Clip.load(sys.argv[2])
    folder = Path(sys.argv[3] if len(sys.argv) > 3 else tempfile.mkdtemp())
    folder.mkdir(parents=True, exist_ok=True)
    write_bvh(clip, folder / "walk.bvh", size=.031, heading=143, fps=60)
    own = human.summary(human.steps(human.of_clip(clip)))
    for name, move in (("bvh", human.of_bvh(folder / "walk.bvh")), ("table", human.of_table(folder / "walk.csv"))):
        read = human.summary(human.steps(move))
        far = {n: float(np.abs(np.subtract(read["curves"][n]["middle"], own["curves"][n]["middle"])).max()) for n in own["curves"]}
        worst = max((far[n], n) for n in human.ANGLES), max((far[n], n) for n in human.LENGTHS)
        print(f"{name}: {read['steps']} steps, {read['seconds']['middle']:.3f} s each (clip {own['seconds']['middle']:.3f}), foot leaves at {read['lifts']['middle']:.0%} ({own['lifts']['middle']:.0%}), {read['speed']['middle']:.2f} legs/s ({own['speed']['middle']:.2f}); "
              f"farthest curves: {worst[0][1]} {worst[0][0]:.2f} deg, {worst[1][1]} {worst[1][0]:.4f} legs")
        assert worst[0][0] < 2 and worst[1][0] < .012, sorted(far.items(), key=lambda x: -x[1])[:5]
        assert abs(read["seconds"]["middle"] - own["seconds"]["middle"]) < .02 and abs(read["lifts"]["middle"] - own["lifts"]["middle"]) < .03 and abs(read["speed"]["middle"] - own["speed"]["middle"]) < .03
    human.save(folder / "figures.json", {"walk": own})
    figures = human.load(folder / "figures.json")["walk"]
    assert not human.against(human.of_clip(clip), figures), "a clip must lie inside its own range"
    out = human.against(human.of_clip(other), figures)
    print(f"the other walk is outside at {len(out)} places, worst: {out[0][1]} {out[0][3]:.0f}-{out[0][4]:.0f}% of the step, {out[0][5]:.0f} against {out[0][6]:.0f}")
    assert out


if __name__ == "__main__":
    main()
