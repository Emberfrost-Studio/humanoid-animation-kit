"""Cloth (skirt, cape, sleeves, long hair) as bone chains that hang from an animated body: a small Verlet solver at 60 steps a second. Run it on a file that bake.py wrote.

    blender -b --factory-startup baked.blend --python cloth.py -- config.json --out dressed.blend [--rig rig.json] [--laps 2]

config.json: {"chains": [{"root": "skirt_front_1", "push": [0, 0, 1]}, ...], "capsules": [["thigh_l", "calf_l", 0.09], ...]}
  chains    root: the first bone of a chain; its parent is what it hangs from. Any of DEFAULTS may stand beside it. "all": {...} at the top changes the defaults of every chain
  capsules  [from bone, to bone, radius in metres]: the legs. With --rig the part names of rig.json may be used, else bone names. Hidden legs under a long skirt: 0.11-0.17 (thin ones slip between
            two chains); bare legs: their real thickness. No capsule for the feet: a hem that catches on the toes flicks up
  push      "out" (away from the body's middle) or the one way (left, up, ahead of the character) that legs push this chain. Without it a leg can trap a chain on its wrong side
--laps: for a loop: it is played that many times first, so that the cloth closes too. Clips that follow each other: simulate them as ONE long take and cut it afterwards.
An in-place walk must be given its real speed ("travel": [0, 0, 1.2] m/s: left, up, ahead), or the cloth hangs as if he stood still.
The same few lines of maths run easily in a game engine; then only bake cloth that lies on the floor."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *                                                               # noqa: E402,F403

STEP = 1 / 60
CUSHION = .05                                                  # metres before the touch where the leg starts to push
DEFAULTS = dict(stiffness=.02, tip=.005, follow=.7, damping=.2, max_speed=3., gravity=9.81, radius=.015, floor=None, push=None, pinned=1, tent=1.5)
# stiffness, tip: how much of the way back to its rest shape it goes each step, at the root and at the end (cape .008/0, robe .05/.02 in front and .12/.05 behind, skirt .02/.005)
# tent: how steeply the cloth falls off beside a leg that pushes it: fewer chains, flatter (8 chains around: .8)
# follow: how much of the body's motion it takes over at once. floor: metres over the ground where it lies down. pinned: how many bones from the root only follow the body


def v3(x):
    return np.asarray(x, float)


class Chain:
    def __init__(self, obj, root, opts):
        self.o, bones, b = {**DEFAULTS, **opts}, [], obj.data.bones[root]
        self.anchor = b.parent.name
        while b:
            bones.append(b)
            b = b.children[0] if b.children else None
        self.names = [b.name for b in bones]
        rest = [np.array(b.matrix_local) for b in bones]
        up = [np.array(bones[0].parent.matrix_local), *rest[:-1]]
        self.local = [np.linalg.inv(a) @ b for a, b in zip(up, rest)]              # each bone in its parent
        self.end = np.array([0, bones[-1].length, 0, 1.])
        k = obj.matrix_world.to_scale().x
        self.long = [np.linalg.norm(b[:3, 3] - a[:3, 3]) * k for a, b in zip(rest, rest[1:])] + [bones[-1].length * k]
        n = len(bones) + 1                                                          # a point at every joint and one at the end
        self.pin = max(1, self.o["pinned"] + 1)
        self.stiff = np.linspace(self.o["stiffness"], self.o["tip"], n)
        self.p = self.was = None

    def rest(self, anchor):
        m, frames = anchor, []
        for x in self.local:
            m = m @ x
            frames.append(m)
        return frames, np.array([f[:3, 3] for f in frames] + [(m @ self.end)[:3]])


class Cloth:
    def __init__(self, obj, chains, capsules, turn):
        """turn: 3x3, from (left, up, ahead) to the world."""
        self.obj, self.chains, self.caps, self.turn, self.rest_t = obj, chains, capsules, turn, 0.

    def bone(self, n):
        return np.array(self.obj.matrix_world @ self.obj.pose.bones[n].matrix)

    def snap(self, shift):
        for c in self.chains:
            c.a = self.bone(c.anchor)
            c.a[:3, 3] += shift
            _, c.p = c.rest(c.a)
            c.was = c.p.copy()

    def tick(self, dt, shift=np.zeros(3)):
        """One frame on, after the body's pose is set. shift: how far the character has travelled where the clip itself stays in place."""
        caps = []
        for a, b, r in self.caps:
            A, B = self.bone(a)[:3, 3] + shift, self.bone(b)[:3, 3] + shift
            caps.append((A, B, r))
        for c in self.chains:
            now = self.bone(c.anchor)
            now[:3, 3] += shift
            go = now @ np.linalg.inv(c.a)
            c.a = now
            f = c.o["follow"]
            for x in (c.p, c.was):
                x[c.pin:] += f * (x[c.pin:] @ go[:3, :3].T + go[:3, 3] - x[c.pin:])
            c.frames, c.goal = c.rest(now)
        self.middle = np.mean([c.goal[0] for c in self.chains], 0)
        self.rest_t = min(self.rest_t + dt, 4 * STEP)
        while self.rest_t >= STEP - 1e-9:
            for c in self.chains:
                self.step(c, caps)
            self.rest_t -= STEP
        k = min(max(self.rest_t / STEP, 0), 1)
        for c in self.chains:                                                       # each bone turns toward the next point, from the root on
            at, m = c.was + (c.p - c.was) * k, c.a
            at[:c.pin] = c.goal[:c.pin]
            for i, n in enumerate(c.names):
                free = m @ c.local[i]
                nxt = (free @ (c.local[i + 1] if i + 1 < len(c.names) else np.eye(4)) @ (np.array([0, 0, 0, 1.]) if i + 1 < len(c.names) else c.end))[:3]
                a, b = nxt - free[:3, 3], at[i + 1] - free[:3, 3]
                m = free.copy()
                if np.linalg.norm(a) > 1e-6 and np.linalg.norm(b) > 1e-6:
                    q = np.array(Vector(a).rotation_difference(Vector(b)).to_matrix())
                    m[:3, :3] = q @ free[:3, :3]
                pb = self.obj.pose.bones[n]
                pb.rotation_mode = "QUATERNION"
                basis = (np.linalg.inv(free) @ m)[:3, :3]
                new = Matrix(basis).to_quaternion()
                if new.dot(pb.rotation_quaternion) < 0:
                    new.negate()
                pb.rotation_quaternion = new

    def step(self, c, caps):
        o, top = c.o, c.o["max_speed"] * STEP
        push = None if o["push"] is None else (c.goal[c.pin] - self.middle) * [1, 1, 0] if o["push"] == "out" else self.turn @ v3(o["push"])
        push = None if push is None else push / max(np.linalg.norm(push), 1e-6)
        for i in range(len(c.p)):
            if i < c.pin:
                c.was[i], c.p[i] = c.p[i], c.goal[i]
                continue
            v = (c.p[i] - c.was[i]) * (1 - o["damping"])
            size = np.linalg.norm(v)
            v = v * min(1, top / max(size, 1e-9))
            c.was[i] = c.p[i].copy()
            p = c.p[i] + v + [0, 0, -o["gravity"] * STEP * STEP]
            p += (c.goal[i] - p) * c.stiff[i]
            before, long = c.p[i - 1], c.long[i - 1]
            d = p - before
            p = before + d / max(np.linalg.norm(d), 1e-9) * long
            for a, b, r in caps:
                r, ab = r + o["radius"], b - a
                if push is not None:                                                # the cloth hangs over the leg like a tent: pushed less the further aside it is
                    flat = lambda w: w - push * (w @ push)
                    s = flat(ab)
                    u = np.clip(flat(p - a) @ s / max(s @ s, 1e-8), 0, 1)
                    q = a + ab * u
                    deep = (q - p) @ push + r - o["tent"] * np.linalg.norm(flat(p - q))
                    if deep > -CUSHION:
                        p = p + push * min(deep if deep > CUSHION else (deep + CUSHION) ** 2 / (4 * CUSHION), top)
                    continue
                u = np.clip((p - a) @ ab / max(ab @ ab, 1e-8), 0, 1)
                q = a + ab * u
                d = p - q
                if 1e-6 < np.linalg.norm(d) < r:
                    p = q + d / np.linalg.norm(d) * r
            if o["floor"] is not None and p[2] < o["floor"]:                        # it lies down at its full length, the way it already leans
                flat_ = long ** 2 - (before[2] - o["floor"]) ** 2
                d = (p - before) * [1, 1, 0]
                if flat_ > 0 and np.linalg.norm(d) > 1e-6:
                    p = before + d / np.linalg.norm(d) * flat_ ** .5
                p[2] = o["floor"]
            c.p[i] = p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"), ap.add_argument("--out", required=True), ap.add_argument("--rig"), ap.add_argument("--laps", type=int, default=0), ap.add_argument("--settle", type=int, default=60), ap.add_argument("--armature")
    args = ap.parse_args(argv())
    cfg, s = json.load(open(args.config)), C.scene
    m, turn = {}, np.column_stack([(1, 0, 0), (0, 0, 1), (0, -1, 0)])
    if args.rig:
        d = json.load(open(args.rig))
        turn = np.column_stack([d["axes"][n] for n in ("left", "up", "ahead")])
        for part, n in d["map"].items():
            m |= {part: n} if isinstance(n, str) else {f"{part}_{x}": b for x, b in n.items() if isinstance(b, str)} if isinstance(n, dict) else {}
    obj = D.objects[args.armature] if args.armature else max((o for o in s.objects if o.type == "ARMATURE"), key=lambda o: len(o.data.bones))
    chains = [Chain(obj, c["root"], {**cfg.get("all", {}), **{k: v for k, v in c.items() if k != "root"}}) for c in cfg["chains"]]
    cloth = Cloth(obj, chains, [(m.get(a, a), m.get(b, b), r) for a, b, r in cfg["capsules"]], turn)
    first, last, fps = s.frame_start, s.frame_end, s.render.fps
    go, k = turn @ v3(cfg.get("travel", (0, 0, 0))) / fps, 0
    s.frame_set(first)
    cloth.snap(np.zeros(3))
    for _ in range(args.settle):
        k += 1
        cloth.tick(1 / fps, go * k)
    # a loop that really travels (root none) jumps back at its end: carry the shift on
    hips = lambda: cloth.bone(chains[0].anchor)[:3, 3].copy()
    a = hips()
    s.frame_set(last)
    lap = (hips() - a) * [1, 1, 0]
    shift = np.zeros(3)
    for _ in range(args.laps):
        for f in range(first + 1, last + 1):
            s.frame_set(f)
            k += 1
            cloth.tick(1 / fps, go * k + shift)
        shift = shift + lap
    s.frame_set(first)
    names, worst, before = [n for c in chains for n in c.names], 0., None
    for f in range(first, last + 1):
        s.frame_set(f)
        if f > first or not args.laps:
            k += 1
            cloth.tick(1 / fps, go * k + shift)
        for n in names:
            obj.pose.bones[n].keyframe_insert("rotation_quaternion", frame=f, group=n)
        C.view_layer.update()
        tips = np.array([(obj.matrix_world @ obj.pose.bones[c.names[-1]].tail)[:] for c in chains]) + go * k + shift
        if before is not None and before[1] is not None:
            worst = max(worst, np.linalg.norm(tips - 2 * before[0] + before[1], axis=1).max())
        before = (tips, before[0] if before is not None else None)
    print(f"{len(chains)} chains over {last - first + 1} frames; the hem's hardest jerk {worst * 100:.1f} cm a frame (over about 6 it flickers: more damping, fatter legs, or a push)")
    s.frame_set(first)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.out))
    print("wrote", args.out)


main()
