"""A finished clip in a form every rig can play: for each part the turn of its ANATOMICAL axes (body.Rig._anatomy), so a clip written on one rig bakes onto another."""
import json
from pathlib import Path

import numpy as np

from .arms import norm
from .body import Pose, Rig
from .curves import ease


class Clip:
    """parts: names. A: (frame, part, 3, 3) anatomical axes in the world. at: (frame, part, 3) pivots, kit cm. fingers: {joint: (frame, 3) direction in the hand's own axes}.
    props: {name: dict(at, R, hand, kind, size)}. events: {name: second}. down: {"l"/"r": (frame,) is the foot planted}."""

    @classmethod
    def of(cls, rig, poses, fps, props, events, loop, name, down=None):
        c = cls()
        c.fps, c.props, c.events, c.loop, c.name, c.rig_name = fps, props, events, bool(loop), name, rig.name
        c.parts = list(rig.parent)
        c.A = np.array([[p.R[b] @ rig.F0[b] for b in c.parts] for p in poses])
        c.at = np.array([[p.at[b] for b in c.parts] for p in poses])
        c.fingers = {b: np.array([p.fingers[b] for p in poses]) for b in (poses[0].fingers if poses else {})}
        c.down = down or {}
        c.hand = {s: rig.F0[f"hand_{s}"].T @ rig.hand[s].own for s in "lr"}                # from the anatomical axes to fingers, thumb side, palm
        return c

    def __len__(self):
        return len(self.A)

    @property
    def t(self):
        return np.arange(len(self)) / self.fps

    def part(self, b):
        return self.parts.index({"chest": max((p for p in self.parts if p.startswith("spine_")), key=lambda n: int(n[6:]))}.get(b, b))

    def place(self, b):
        return self.at[:, self.part(b)]

    def axes(self, b):
        """Anatomical axes; for trunk and head these are left, up, forward."""
        return self.A[:, self.part(b)]

    def own(self, s):
        """A hand's fingers, thumb side and palm, as columns."""
        return self.axes(f"hand_{s}") @ self.hand[s]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        head = dict(fps=self.fps, loop=self.loop, name=self.name, rig=self.rig_name, events=self.events, parts=self.parts, fingers=list(self.fingers), props={n: dict(hand=p["hand"], kind=p["kind"], size=list(p["size"])) for n, p in self.props.items()})
        np.savez_compressed(path, head=json.dumps(head), A=self.A.astype(np.float32), at=self.at.astype(np.float32), hand_l=self.hand["l"], hand_r=self.hand["r"],
                            **{f"finger_{b}": v.astype(np.float32) for b, v in self.fingers.items()}, **{f"prop_{n}_{k}": p[k].astype(np.float32) for n, p in self.props.items() for k in ("at", "R")}, **{f"down_{f}": v for f, v in self.down.items()})
        print(f"wrote {path}: {len(self)} frames at {self.fps}")

    @classmethod
    def load(cls, path):
        d, c = np.load(path), cls()
        h = json.loads(str(d["head"]))
        c.fps, c.loop, c.name, c.rig_name, c.events, c.parts = h["fps"], h["loop"], h["name"], h["rig"], h["events"], h["parts"]
        c.A, c.at, c.hand = d["A"].astype(float), d["at"].astype(float), {"l": d["hand_l"], "r": d["hand_r"]}
        c.fingers = {b: d[f"finger_{b}"].astype(float) for b in h["fingers"]}
        c.props = {n: {**p, "at": d[f"prop_{n}_at"].astype(float), "R": d[f"prop_{n}_R"].astype(float)} for n, p in h["props"].items()}
        c.down = {f: d[f"down_{f}"] for f in "lr" if f"down_{f}" in d}
        return c

    def played(self, speed):
        """What the player sees when the game plays it `speed` times faster: the same rate, fewer frames."""
        if speed == 1:
            return self
        return self._seen(np.linspace(0, len(self) - 1, max(round((len(self) - 1) / speed), 1) + 1), lambda s: s / speed)

    def timed(self, *faster, fps=None):
        """The same motion with parts of it played faster or slower: only the cut quick, the wind-up as it was. faster: (from, to, how many times, seconds it takes to get there and back) in this clip's own time.
        fps: of the result; write the clip at 120 and ask for 60, then nothing is lost where it runs fast. Events move along."""
        fps = fps or self.fps
        s = np.linspace(0, (len(self) - 1) / self.fps, 8 * len(self))
        pace = np.ones(len(s))
        for start, stop, much, soft in faster:
            pace *= much ** (ease(s, start - soft, start) * (1 - ease(s, stop, stop + soft)))
        seen = np.r_[0, np.cumsum((1 / pace[1:] + 1 / pace[:-1]) / 2 * np.diff(s))]      # when the player sees what the clip shows at s
        n = round(seen[-1] * fps) + 1
        out = self._seen(np.interp(np.arange(n) / fps, seen, s) * self.fps, lambda q: float(np.interp(q, s, seen)))
        out.fps = fps
        return out

    def turned(self, degrees, start, stop):
        """The clip while the game turns the character on the spot, evenly in and out (SmoothStep), from `start` to `stop`: what is seen in the world. Write a turn in the world, feet planted, then .turned(-90, ...) takes the
        game's turn out again: that is the clip to export. The other way round, a planted foot is dragged about."""
        k = np.clip((self.t - start) / (stop - start), 0, 1)
        way = np.radians(degrees) * k * k * (3 - 2 * k)
        R = np.zeros((len(self), 3, 3))
        R[:, 0, 0] = R[:, 2, 2] = np.cos(way)
        R[:, 0, 2], R[:, 2, 0], R[:, 1, 1] = np.sin(way), -np.sin(way), 1
        out = Clip()
        out.__dict__.update(self.__dict__)
        out.at, out.A = np.einsum("nij,npj->npi", R, self.at), np.einsum("nij,npjk->npik", R, self.A)
        out.props = {n: {**p, "at": np.einsum("nij,nj->ni", R, p["at"]), "R": R @ p["R"]} for n, p in self.props.items()}
        return out

    def comes_to_rest(self, seconds=.4, lies=.4):
        """The clip run down to a dead stop over `seconds`, then `lies` seconds without any motion: for a body that is dead. A simulation creeps on for ever."""
        slow, start = seconds * self.fps, len(self) - 1 - seconds * self.fps / 2
        i = np.arange(round(start + slow + lies * self.fps) + 1)
        k = np.clip(i - start, 0, slow)
        x = np.minimum(i, start) + k - k ** 2 / (2 * slow)
        return self._seen(x, lambda s: float(np.interp(s * self.fps, x, i) / self.fps))

    def _seen(self, x, when):
        """Its frames at x (fractions between two frames are fine); when: an event's old second to its new one."""
        i = np.minimum(x.astype(int), len(self) - 2)

        def at(v):
            k = (x - i).reshape(-1, *[1] * (v.ndim - 1))
            return v[i] * (1 - k) + v[i + 1] * k

        def turn(v):                                                  # the mean of two turns, made a turn again
            a, _, b = np.linalg.svd(at(v))
            return a @ b
        fast = Clip()
        fast.__dict__.update(self.__dict__)
        fast.at, fast.A, fast.fingers = at(self.at), turn(self.A), {b: norm(at(v)) for b, v in self.fingers.items()}
        fast.props = {n: {**p, "at": at(p["at"]), "R": turn(p["R"])} for n, p in self.props.items()}
        fast.down, fast.events = {f: v[np.round(x).astype(int)] for f, v in self.down.items()}, {n: when(s) for n, s in self.events.items()}
        return fast

    def repeated(self, times):
        """A loop played several times in a row, travelling on."""
        assert self.loop, f"{self.name} is no loop"
        many, go = Clip(), (self.place("pelvis")[-1] - self.place("pelvis")[0]) * [1, 0, 1]
        many.__dict__.update(self.__dict__)
        join = lambda x: np.concatenate([x[:-1]] * (times - 1) + [x])
        far = lambda x: np.concatenate([x[:-1] + go * k for k in range(times - 1)] + [x + go * (times - 1)])
        many.A, many.at, many.fingers, many.down = join(self.A), far(self.at), {b: join(v) for b, v in self.fingers.items()}, {f: join(v) for f, v in self.down.items()}
        many.props = {n: {**p, "at": far(p["at"]), "R": join(p["R"])} for n, p in self.props.items()}
        return many

    def on(self, rig):
        """[{part: rotation since that rig's rest}], [middle of the hips] for playing the clip on `rig`. Missing spine or neck bones are filled in between."""
        from .body import between
        out, chest = [], self.part("chest")
        for i in range(len(self)):
            R = {b: self.A[i, k] @ rig.F0[b].T for k, b in enumerate(self.parts) if b in rig.F0 and not b.startswith(("spine_", "neck_"))}
            top, P, H = self.A[i, chest], R["pelvis"], R["head"]
            mine = [b for b in self.parts if b.startswith("spine_")]
            for j, b in enumerate(rig.spine):
                R[b] = self.A[i, self.part(b)] if len(mine) == len(rig.spine) else between(P, top, (j + 1) / len(rig.spine))
            for j, b in enumerate(rig.necks):
                R[b] = between(top, H, (j + 1) / (len(rig.necks) + 1))
            out.append(R)
        return out, self.place("pelvis")
