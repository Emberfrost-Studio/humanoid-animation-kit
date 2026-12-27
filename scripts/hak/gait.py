"""Feet, weight and hips. Three ways to write the feet:
    Walk(rig, [Step(...), ...], t)            a walk from a list of footsteps: heel lands, foot rolls, toe leaves. Stops and uneven steps need nothing special.
    Stand(rig, [Plant(...), ...], share, t)   anything else (fight steps, turns on the spot, a lunge): where each foot stands, from when to when, and who carries the weight.
    Run(rig, t, speed=420, beat=.33)          a run: flight between the steps, so it is not a fast walk.
All give .foot, .com (centre of mass, x and z) and .pelvis (the middle of the hips), and are read by performance.Performance.

The body is balanced over its feet by physics, not by hand: x'' = g / h (x - pressure), solved over the whole clip at once. So the hips sway to the
standing foot, run ahead over both feet and slow down before a stop by themselves. Kit space, seconds."""
import math
from dataclasses import dataclass

import numpy as np

from .body import rx, ry, rz
from .curves import RATE, ease, gauss, hermite5, pchip, smooth

G = 981
DOUBLE = .20                                        # default: both feet down for this long at each step (a calm walk)
ARRIVE, LAND = 5, 6                                 # cm/s: how fast a foot still goes forward and down as it lands, over the roll onto the sole that has begun by then. More, and the knee jerks at every heel


@dataclass
class Step:
    foot: str                                       # "l" or "r"
    strike: float                                   # second the heel lands
    z: float                                        # where the ankle stands along the path, cm
    x: float = 5.5                                  # and out from the middle line, cm. Real walks keep the feet within 5-12 cm of one line across; 17+ waddles
    out: float = 7                                  # toe-out, degrees
    toe_up: float = 13                              # at landing
    lift: float = 58                                # the foot's pitch as the toe leaves
    clear: float = 3.6                              # the sole's height over the floor in the swing before it
    off: float = None                               # second the toe leaves; default: DOUBLE after the next foot lands
    take: tuple = None                              # ((second, share), ...) of the weight it takes from the foot before, for a stop
    hang: float = 0                                 # 0-1: how nearly the foot stops as it passes the other one, for a step that hesitates


@dataclass
class Plant:
    foot: str
    down: float                                     # when it touches the floor (-9 = it stands from the start)
    x: float                                        # where the ankle stands
    z: float
    yaw: float = 0                                  # where the foot points, in the world
    off: float = None                               # when it has left the floor again
    land: float = 16                                # the foot's pitch as it touches: over 0 the toes first (a step back, a fighter's step), under 0 the heel
    leave: float = 24                               # and as it leaves: over 0 the toes go last, under 0 the heel
    settle: float = .15                             # seconds to come flat
    peel: float = .17                               # seconds to lift off
    clear: float = 4                                # the sole's height over the floor on its way here
    swivel: tuple = ((0, 0),)                       # ((second, degrees), ...): how far it has turned from yaw, about its ball, while it carries him. The ankle goes round with it: 20 degrees move it 5 cm
    heel: tuple = ((0, 0),)                         # ((second, degrees), ...): how far the heel is up while the ball stays down: the rear foot of a lunge, 25-45
    air: float = None                               # the foot's pitch halfway to here. A foot hangs from its shin: the more the knee folds the more its toes point down, 35-45 in a fast step. Default: nearly level


class _Balance:
    """What both kinds share: the weight, the balance and the hips."""

    def solve_balance(self, height=90):
        """The centre of mass that stays up over the pressure under the feet. height: of the centre of mass, cm."""
        p = sum(self.load[f][:, None] * self.press[f] for f in "lr") + self.lean_in
        n, w2, dt2 = len(p), G / height, 1 / RATE ** 2
        low, mid = np.full(n, 1.0), np.full(n, -2 - w2 * dt2)
        rhs = -w2 * dt2 * p
        mid[0] = mid[-1] = 1
        up = low.copy()
        up[0] = low[-1] = 0
        rhs[0], rhs[-1] = p[0], p[-1]
        for i in range(1, n):                                             # a tridiagonal solve
            k = low[i] / mid[i - 1]
            mid[i] -= k * up[i - 1]
            rhs[i] = rhs[i] - k * rhs[i - 1]
        x = np.empty_like(p)
        x[-1] = rhs[-1] / mid[-1]
        for i in range(n - 2, -1, -1):
            x[i] = (rhs[i] - up[i] * x[i + 1]) / mid[i]
        self.pressure, self.com = p, x

    def set_height(self, hips, height, ahead=0., least=8):
        """Puts the middle of the hips under the centre of mass, `ahead` cm behind it (more when he leans forward), at `height` cm as far as the legs reach: no knee is ever
        straighter than `least` degrees. hips: yaw, pitch, roll, a row a sample. Returns what the legs took off the height (over 1 cm: your height or your step is too big)."""
        rig, n = self.rig, len(self.t)
        hips, height = np.broadcast_to(hips, (n, 3)), np.broadcast_to(height, n)
        yaw = np.radians(hips[:, 0])
        at = self.com - np.column_stack([np.sin(yaw), np.cos(yaw)]) * np.broadcast_to(ahead, n)[:, None]
        self.pelvis = np.column_stack([at[:, 0], np.zeros(n), at[:, 1]])
        turned, most = np.array([ry(h[0]) @ rx(h[1]) @ rz(h[2]) for h in hips]), np.full(n, 1e9)
        c = math.cos(math.radians(least))
        long = math.sqrt(rig.thigh ** 2 + rig.calf ** 2 + 2 * rig.thigh * rig.calf * c)
        for f in "lr":
            hip = turned @ (rig.pivot[f"thigh_{f}"] - rig.pivot["pelvis"])
            a, h = self.foot[f]["ankle"], self.pelvis + hip
            most = np.minimum(most, a[:, 1] + np.sqrt(np.maximum(long ** 2 - (h[:, 0] - a[:, 0]) ** 2 - (h[:, 2] - a[:, 2]) ** 2, 1)) - hip[:, 1])
        # Where the legs are too short he sinks into it beforehand and rises out of it slowly: in a walk he goes lower for the whole step. Dipping just where they are short yanks the hips and jerks both knees
        beat = float(np.median(np.diff([s.strike for s in self.steps]))) if isinstance(self, Walk) else .2
        wide = round(.6 * beat * RATE)
        over = np.maximum(height - most, 0)
        asked, height = height, height - gauss(over[np.clip(np.arange(n)[:, None] + np.arange(-wide, wide + 1), 0, n - 1)].max(1), .2 * beat)
        k = .25                                                           # cm over which the limit takes over
        self.pelvis[:, 1] = -k * np.logaddexp(-height / k, -most / k)
        return asked - self.pelvis[:, 1]

    def foot_turn(self, f, i):
        """(rotation of the foot, of the toes) since the rest pose at sample i."""
        side, d = 1 if f == "l" else -1, self.foot[f]
        yaw, back = ry(d["yaw"][i]), ry(-side * self.rig.out0)
        return yaw @ rx(d["pitch"][i]) @ back, yaw @ rx(d["cap"][i]) @ back

    def _lowest(self, pitch, cap):
        """How far under the ankle the lowest of heel, ball and toe tip is."""
        r, R, C = self.rig, rx(pitch), rx(cap)
        ball = R @ r.ball
        return min((R @ r.heel)[1], (ball + R @ np.array([0, -(r.sole + r.ball[1]), 0]))[1], (ball + C @ np.array([0, -(r.sole + r.ball[1]), r.toe_length]))[1])


def _even(x, at, T, first, last, seconds):
    """x, rows at the seconds `at` of a stretch that lasts T, smoothed without a corner. first, last: (place, speed) it must have at both ends."""
    grid = np.arange(-round(.3 * RATE), round((T + .3) * RATE) + 1) / RATE
    base = lambda q: hermite5(np.clip(q / T, 0, 1), T, *first, 0, *last, 0)
    rest = gauss(np.interp(grid, at, x - base(at), 0, 0), seconds)
    return base(at) + np.interp(at, grid, rest) * smooth(at / .08) * smooth((T - at) / .08)


def _lifted(high, low, over, clear, k, at, T, first, last):
    """The ankle's height in the air. The lowest point of a foot goes over from the toes to the heel within two frames as it comes level: an ankle that keeps the same air under it (`high`) stops dead there,
    and the knee pops. So it goes its own even way, and the whole of that is lifted if a toe would scrape."""
    high, bump = _even(high, at, T, first, last, min(.05, T / 7)), np.sin(math.pi * np.clip(k, 0, 1)) ** 2
    need = np.minimum(.35 * clear, over)
    return high + bump * max(0, ((need - high - low) / np.maximum(bump, .15)).max())


class Walk(_Balance):
    def __init__(self, rig, steps, t, double=DOUBLE):
        self.rig, self.t, self.steps, self.double = rig, t, sorted(steps, key=lambda s: s.strike), double
        for a, b in zip(self.steps, self.steps[1:]):
            assert a.foot != b.foot, f"two {a.foot} steps in a row at {b.strike}"
            a.off = a.off or b.strike + double
        self.steps[-1].off = self.steps[-1].off or t[-1] + 9
        self.foot = {f: self._foot(f) for f in "lr"}
        self._load()
        self.lean_in = np.zeros((len(t), 2))                              # a performance may shift the pressure, cm
        self.solve_balance()
        self.set_height(np.zeros(3), self.ride(), 2.5)

    def _stance(self, s, side, t):
        """Ankle, pitch of the foot and of the toes while the foot is down (also just past both ends, for speeds)."""
        r, yaw = self.rig, ry(side * s.out)
        flat = np.array([side * s.x, r.sole, s.z])
        land = .17                                                        # seconds from heel to flat
        rise = max(s.strike + land + .05, s.off - self.double - .42 * (s.off - s.strike))      # the heel peels off well before the other foot lands
        k = (t - s.strike) / land
        pitch = np.where(k < 1, -s.toe_up * (1 - np.clip(k, -1, 1)) ** 2 * (1 + .6 * np.clip(k, -1, 1)), 0)
        q = np.clip((t - rise) / (s.off - rise), 0, 1.3)
        pitch = np.where(t > rise, s.lift * q ** 2.1, pitch)                # half of it is there as the other heel lands
        cap = np.where(t > rise, 24 * np.clip((q - .52) / .48, 0, 1.6) ** 2.5, np.where(k < 1, pitch, 0))
        heel_at, tip_at = flat + yaw @ r.heel, flat + yaw @ np.array([0, -r.sole, r.ball[2] + r.toe_length])
        ankle = np.empty((len(t), 3))
        for i in range(len(t)):
            if t[i] <= rise:
                ankle[i] = heel_at - yaw @ rx(pitch[i]) @ r.heel
            else:                                                         # the toes stay down, then roll over their tip
                ball = tip_at - yaw @ rx(cap[i]) @ np.array([0, -(r.sole + r.ball[1]), r.toe_length])
                ankle[i] = ball - yaw @ rx(pitch[i]) @ r.ball
        return ankle, pitch, cap

    def _foot(self, f):
        side, t = 1 if f == "l" else -1, self.t
        mine, n = [s for s in self.steps if s.foot == f], len(t)
        ankle, pitch, cap, out, down = np.zeros((n, 3)), np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool)
        dt = 1 / RATE
        for i, s in enumerate(mine):
            on = (t >= (s.strike if i else -99)) & (t <= s.off)
            if on.any():
                ankle[on], pitch[on], cap[on] = self._stance(s, side, t[on])
                out[on], down[on] = s.out, True
            if i + 1 == len(mine):
                break
            b = mine[i + 1]
            air = (t > s.off) & (t < b.strike)
            if not air.any():
                continue
            T, k = b.strike - s.off, (t[air] - s.off) / (b.strike - s.off)
            k = k + b.hang / 2 * (np.sin(2 * math.pi * k) / (2 * math.pi) - np.sin(4 * math.pi * k) / (4 * math.pi))
            ends = []
            for st, at in ((s, s.off), (b, b.strike)):                    # where the foot is and how fast, as it leaves and lands
                a, p, c = self._stance(st, side, at + np.array([-dt, 0, dt]))
                ends.append((a[1], (a[1] - a[0]) / dt if st is s else (a[2] - a[1]) / dt, p[1], (p[1] - p[0]) / dt, c[1]))
            (a0, v0, p0, w0, c0), (a1, v1, p1, _, _) = ends
            w1 = 1.4 * b.toe_up / .17                                    # the foot already comes down at the speed it rolls on with: that carries the ankle forward, and the knee gives softly
            swing_z = hermite5(k, T, a0[2], v0[2], 0, a1[2], v1[2] + ARRIVE, 0)
            swing_x = a0[0] + (a1[0] - a0[0]) * smooth(k) + side * 1.6 * np.sin(math.pi * k) ** 2
            # the foot whips on past toe-off, still hangs toes-down as it passes the other leg (levelled there already, he picks his feet up like a man in mud), and is held toe-up well before it lands
            peak = min(.17, .078 / T)
            pit = _even(pchip([0, peak, .30, .50, .70, .88, 1], [p0, p0 + w0 * T * peak * .4, p0 * .86, p0 * .42, -.35 * b.toe_up, -1.25 * b.toe_up, p1], k), t[air] - s.off, T, (p0, w0), (p1, w1), .035)
            tip = pit + (c0 - p0) * (1 - smooth(k / .34)) - 7 * np.sin(math.pi * np.clip((k - .15) / .8, 0, 1)) ** 2
            low = np.array([self._lowest(a, c) for a, c in zip(pit, tip)])
            u, fall = np.clip((k - .6) / .4, 0, 1), LAND * T * .4 / b.clear
            over = b.clear * smooth(k / .4) * ((1 + 2 * u) * (1 - u) ** 2 + fall * u * u * (1 - u))      # up, held, and down onto the heel
            high = _lifted(over - low, low, over, b.clear, k, t[air] - s.off, T, (a0[1], v0[1]), (a1[1], v1[1] - LAND))
            ankle[air] = np.column_stack([swing_x, high, swing_z])
            pitch[air], cap[air] = pit, tip
            out[air] = s.out + (b.out - s.out) * smooth(k)
        return dict(ankle=ankle, pitch=pitch, cap=cap, yaw=side * out, down=down, steps=mine)

    def _load(self):
        """Who carries the weight, and where it presses under the foot: from the heel to the toes."""
        t, n = self.t, len(self.steps)
        shift = [np.ones(len(t))]                                         # how far the weight has gone over to step i
        for a, b in zip(self.steps, self.steps[1:]):
            shift.append(pchip(*zip(*b.take), t) if b.take else ease(t, b.strike, a.off))
        shift.append(np.zeros(len(t)))
        self.load = {f: np.zeros(len(t)) for f in "lr"}
        self.press = {f: np.zeros((len(t), 2)) for f in "lr"}             # x, z under each foot
        for i, s in enumerate(self.steps):
            side, mine = 1 if s.foot == "l" else -1, (t >= (s.strike if i else -99)) & (t <= s.off)
            self.load[s.foot][mine] = (shift[i] * (1 - shift[i + 1]))[mine]
            a, b = s.strike, s.off
            along = pchip([a, a + .17, a + max(.18, (b - a) * .45), b - self.double - .05, b], [-4.5, 2, 6, 12.5, 16], t[mine]) if b - a > .6 else pchip([a, b], [-4.5, 16], t[mine])
            self.press[s.foot][mine] = np.column_stack([side * (s.x - 1) + 0 * along, s.z + along])
        total = self.load["l"] + self.load["r"]
        assert total.min() > .98, f"nothing under the body at {t[total.argmin()]:.2f} s"

    def ride(self, low=76.8, high=79.2):
        """The rise and fall of a walk (hip joints above the ankle's height): one even wave a step, still falling as a heel lands, lowest a tenth of a step later, highest as the legs pass.
        Any corner in it is a jerk in both knees."""
        beats = [s.strike for s in self.steps]
        at = [a + k * (b - a) for a, b in zip(beats, beats[1:]) for k in (.1, .6)]
        turn = np.interp(self.t, at, np.arange(len(at)))                  # each whole number a turning point
        return self.rig.sole + gauss(low + (high - low) * (1 - np.cos(math.pi * turn)) / 2, .03)


class Stand(_Balance):
    def __init__(self, rig, plants, share, t):
        """share: ((second, 0-1), ...), how much of the weight the LEFT foot has. A foot in the air must have none: that is checked."""
        self.rig, self.t = rig, t
        self.steps = sorted(plants, key=lambda p: p.down)
        self.foot, self.load, self.press = {}, {}, {}
        left = np.clip(pchip(*zip(*share), t), 0, 1)
        for f, load in (("l", left), ("r", 1 - left)):
            mine = [p for p in self.steps if p.foot == f]
            mine[-1].off = mine[-1].off or t[-1] + 9
            assert all(a.off and a.off < b.down for a, b in zip(mine, mine[1:])), f"the {f} foot lands before it has left"
            self.foot[f] = self._track(mine)
            up = ~self.foot[f]["down"]
            assert load[up].max(initial=0) < .02, f"the {f} foot carries {load[up].max():.2f} of the weight in the air at {t[up][load[up].argmax()]:.2f} s"
            self.load[f] = load
        self.press = {f: self.foot[f]["press"] for f in "lr"}
        self.lean_in = np.zeros((len(t), 2))
        self.solve_balance()

    def _plant(self, p, t):
        r = self.rig
        yaw = p.yaw + pchip(*zip(*p.swivel), t)
        comes, goes = np.clip(1 - (t - p.down) / p.settle, 0, 1.3), np.clip((t - p.off + p.peel) / p.peel, 0, 1.3)
        up = pchip(*zip(*p.heel), t)
        pitch = p.land * comes ** 2 + np.maximum(up, p.leave * goes ** 2) if p.leave > 0 else p.land * comes ** 2 + up * (1 - np.minimum(goes, 1)) + p.leave * goes ** 2
        ball = np.array([p.x, 0, p.z]) + ry(p.yaw) @ [0, r.sole + r.ball[1], r.ball[2]]
        ankle, press = np.empty((len(t), 3)), np.empty((len(t), 2))
        for i, (y, a) in enumerate(zip(yaw, pitch)):
            R = ry(y)
            if a >= 0:                                                    # on its ball
                ankle[i] = ball - R @ rx(a) @ r.ball
            else:                                                         # on its heel
                flat = ball - R @ r.ball
                ankle[i] = flat + R @ r.heel - R @ rx(a) @ r.heel
            along = 4 + (8 if p.land > 0 else -7) * comes[i] + (9 if p.leave > 0 else -7) * goes[i] + 8 * min(up[i] / 25, 1) * (1 - min(goes[i], 1))
            press[i] = (ball + R @ [0, 0, along - r.ball[2]])[[0, 2]]
        return ankle, pitch, np.minimum(pitch, 0), yaw, press

    def _track(self, mine):
        t, n, dt = self.t, len(self.t), 1 / RATE
        ankle, press = np.zeros((n, 3)), np.zeros((n, 2))
        pitch, cap, yaw, down = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool)
        for i, a in enumerate(mine):
            on = (t >= (a.down if i else -99)) & (t <= a.off)
            if on.any():
                ankle[on], pitch[on], cap[on], yaw[on], press[on] = self._plant(a, t[on])
                down[on] = True
            if i + 1 == len(mine):
                break
            b = mine[i + 1]
            air = (t > a.off) & (t < b.down)
            if not air.any():
                continue
            T, k = b.down - a.off, (t[air] - a.off) / (b.down - a.off)
            (p0, q0, c0, y0, r0), (p1, q1, c1, y1, r1) = (self._plant(p, at + np.array([-dt, 0, dt])) for p, at in ((a, a.off), (b, b.down)))
            v0, v1, w0 = (p0[1] - p0[0]) / dt, (p1[2] - p1[1]) / dt, (q0[1] - q0[0]) / dt
            way = p1[1] - p0[1]
            v1 = v1 + ARRIVE * way * [1, 0, 1] / max(np.linalg.norm(way), 1e-6)
            x, z = (hermite5(k, T, p0[1][j], v0[j], 0, p1[1][j], v1[j], 0) for j in (0, 2))
            pit = _even(pchip([0, .16, .5, .8, 1], [q0[1], q0[1] + w0 * T * .06, .45 * q0[1] + .3 * q1[1] if b.air is None else b.air, .9 * q1[1] + .1 * (q0[1] if b.air is None else b.air), q1[1]], k), t[air] - a.off, T, (q0[1], w0), (q1[1], (q1[2] - q1[1]) / dt), .025)
            tip = pit + (c0[1] - q0[1]) * (1 - smooth(k / .35)) + (c1[1] - q1[1]) * smooth((k - .55) / .45)
            low = np.array([self._lowest(p, c) for p, c in zip(pit, tip)])
            u, fall = np.clip((k - .55) / .45, 0, 1), LAND * T * .45 / b.clear
            over = b.clear * smooth(k / .45) * ((1 + 2 * u) * (1 - u) ** 2 + fall * u * u * (1 - u))
            ankle[air] = np.column_stack([x, _lifted(over - low, low, over, b.clear, k, t[air] - a.off, T, (p0[1][1], v0[1]), (p1[1][1], v1[1] - LAND)), z])
            pitch[air], cap[air] = pit, tip
            turn = (y1[1] - y0[1] + 180) % 360 - 180
            yaw[air] = y0[1] + turn * smooth(k / .9)                      # it points where it will stand before it lands
            press[air] = r0[1] + (r1[1] - r0[1]) * smooth(k)[:, None]
        return dict(ankle=ankle, pitch=pitch, cap=cap, yaw=yaw, down=down, steps=mine, press=press)


class Run:
    """A run from its footfalls: thrown through the air between steps, caught and thrown again by the standing leg, the free leg folded and swung through by its joints.
    speed: kit cm a second, a number or a row a sample. beat: seconds from one footfall to the next. stance: how long a foot stays down (always less than beat, or there is no flight).
    lands: how far before the hip it lands. mean: the hips' mean height over the ankles' height. uneven: seconds of irregularity (0 for a loop: a loop is 2 beats long).
    .hips (yaw, pitch, roll, a row a sample) are the hips' own turns: add the lean to them and hand them to Performance; `height` there is only a change (0 = as it is)."""

    def __init__(self, rig, t, speed=420, beat=.33, stance=.19, first=0., foot="l", lands=25, wide=4.5, mean=74.5, seed=0, uneven=0., yaw=8., out=7):
        self.rig, self.t, r = rig, t, np.random.default_rng(seed)
        self.HIP = rig.pivot["thigh_l"] - rig.pivot["pelvis"]
        speed = np.broadcast_to(np.asarray(speed, float), t.shape)
        self.way = np.concatenate([[0], np.cumsum((speed[1:] + speed[:-1]) / 2 / RATE)])
        self.way -= np.interp(first, t, self.way)
        n0, n1 = math.floor((t[0] - first) / beat) - 2, math.ceil((t[-1] - first) / beat) + 2
        self.strikes = np.array([first + n * beat for n in range(n0, n1)]) + r.normal(0, 1, n1 - n0) * uneven
        self.feet = ["lr"[(n + "lr".index(foot)) % 2] for n in range(n0, n1)]
        self.offs = self.strikes + stance + r.normal(0, .5, len(self.strikes)) * uneven
        a = np.full(len(t), -float(G))                                    # up and down: nothing but weight in the air, half a sine of push while a foot is down. A sine bob looks like skating
        for i in range(1, len(self.strikes) - 1):
            s, e = self.strikes[i], self.offs[i]
            carries, on = (self.strikes[i + 1] - self.strikes[i - 1]) / 2, (t >= s) & (t <= e)
            a[on] += math.pi * G * carries / (2 * (e - s)) * np.sin(math.pi * (t[on] - s) / (e - s))
        v = np.cumsum(a) / RATE
        v -= gauss(v, .55)
        y = np.cumsum(v) / RATE
        self.up = y - gauss(y, .55)
        side = np.array([1 if f == "l" else -1 for f in self.feet])
        self.apart = swing = gauss(np.interp(t, self.strikes - .05, side), .035)      # -1 .. 1: which leg is ahead (left +): the thigh is farthest ahead well before its foot lands
        sway = gauss(np.interp(t, self.strikes + stance / 2, side * 1.7), .06)
        self.hips = np.column_stack([-yaw * swing, np.zeros(len(t)), gauss(np.interp(t, self.strikes + stance * .45, side * 3.6), .05)])
        self.base = np.column_stack([sway, rig.sole + mean + self.up, self.way])
        self.pelvis, self.com = self.base.copy(), self.base[:, [0, 2]]
        self.lands, self.wide, self.stance, self.out, self.uneven = lands, wide, stance, out, uneven
        self.foot = {f: self._foot(f, r) for f in "lr"}

    def set_height(self, hips, height, ahead=0., least=8):
        self.pelvis = self.base + np.column_stack([np.zeros(len(self.t)), np.broadcast_to(height, len(self.t)), np.zeros(len(self.t))])
        return np.zeros(len(self.t))

    foot_turn = _Balance.foot_turn

    def _hip(self, f, i):
        return self.base[i] + ry(self.hips[i][0]) @ rz(self.hips[i][2]) @ (self.HIP * [1 if f == "l" else -1, 1, 1])

    def _hip_at(self, f, at):
        q = (at - self.t[0]) * RATE
        i = int(np.clip(math.floor(q), 0, len(self.t) - 2))
        a, b = self._hip(f, i), self._hip(f, i + 1)
        return a + (b - a) * (q - i)

    def _stand(self, s, e, x, z, side, at):
        """A foot that is down from s to e: lands a little toe-up, is flat at once, rolls off the ball."""
        r, k = self.rig, (at - s) / (e - s)
        pitch = np.where(k < .22, -9 * (1 - np.clip(k / .22, -1, 1)) ** 2, 0)
        q = np.clip((k - .38) / .62, 0, 1.4)
        pitch = np.where(k > .38, 56 * q ** 1.7, pitch)
        cap = np.where(k > .38, 26 * np.clip((q - .55) / .45, 0, 1.5) ** 2, np.where(k < .22, pitch, 0))
        yaw, flat, ankle = ry(side * self.out), np.array([side * x, r.sole, z]), np.empty((len(at), 3))
        heel, tip = flat + yaw @ r.heel, flat + yaw @ np.array([0, -r.sole, r.ball[2] + r.toe_length])
        for i in range(len(at)):
            if k[i] <= .38:
                ankle[i] = heel - yaw @ rx(pitch[i]) @ r.heel
            else:
                ankle[i] = tip - yaw @ rx(cap[i]) @ np.array([0, -(r.sole + r.ball[1]), r.toe_length]) - yaw @ rx(pitch[i]) @ r.ball
        return ankle, pitch, cap

    def _joints(self, hip, ankle):
        """(thigh ahead of the vertical, bend of the knee) in degrees."""
        a, b, d = self.rig.thigh, self.rig.calf, ankle - hip
        L = min(np.linalg.norm(d), .999 * (a + b))
        bend = math.pi - math.acos(np.clip((a * a + b * b - L * L) / (2 * a * b), -1, 1))
        lead = math.acos(np.clip((a * a + L * L - b * b) / (2 * a * L), -1, 1))
        return np.array([math.degrees(math.atan2(d[2], math.hypot(d[0], d[1])) + lead), math.degrees(bend)])

    def _foot(self, f, r):
        side, t, n, dt = 1 if f == "l" else -1, self.t, len(self.t), 1 / RATE
        ankle, pitch, cap, down = np.zeros((n, 3)), np.zeros(n), np.zeros(n), np.zeros(n, bool)
        mine = [i for i, q in enumerate(self.feet) if q == f]
        rate = np.gradient(self.way) * RATE
        place = {i: (np.interp(self.strikes[i], t, self.way) + min(self.strikes[i] - t[0], 0) * rate[0] + max(self.strikes[i] - t[-1], 0) * rate[-1] + self.lands + 200 * self.uneven * r.normal(), self.wide + 110 * self.uneven * r.normal()) for i in mine}
        for i, j in zip(mine, [*mine[1:], None]):
            s, e, (z, x) = self.strikes[i], self.offs[i], place[i]
            on = (t >= s) & (t <= e)
            if on.any():
                ankle[on], pitch[on], cap[on] = self._stand(s, e, x, z, side, t[on])
                down[on] = True
            if j is None:
                break
            b, (zb, xb) = self.strikes[j], place[j]
            air = np.flatnonzero((t > e) & (t < b))
            if not len(air):
                continue
            T, ends = b - e, []
            k = (t[air] - e) / T
            for at, st in ((e, (s, e, x, z)), (b, (b, self.offs[j], xb, zb))):       # the joints' angles, and how fast they turn, as the foot leaves and lands
                three = np.array([at - dt, at, at + dt])
                A, p, c = self._stand(*st, side, three)
                J = np.array([self._joints(self._hip_at(f, q), a) for q, a in zip(three, A)])
                sh = J[:, 0] - J[:, 1]
                ends.append((J[1], (J[2] - J[0]) / (2 * dt), p[1] + sh[1], (p[2] - p[0] + sh[2] - sh[0]) / (2 * dt), c[1] - p[1]))
            (J0, W0, f0, g0, c0), (J1, W1, f1, g1, c1) = ends
            thigh = _spline([0, .20, .46, .74, .90, 1], [J0[0], J0[0] - 1.5, 16, 53, 44, J1[0]], k, W0[0] * T * .5, W1[0] * T * .35)
            knee = _spline([0, .16, .40, .66, .88, 1], [J0[1], 58, 110, 95, 34, J1[1]], k, W0[1] * T * .5, W1[1] * T * .35)
            plant = _spline([0, .22, .55, .85, 1], [f0, 20, -4, -6, f1], k, g0 * T * .3, g1 * T * .3)
            for m, q in enumerate(air):
                h, a, c = self._hip(f, q), math.radians(thigh[m]), math.radians(thigh[m] - knee[m])
                level = side * (smooth(k[m]) * (xb - x) + x) - h[0]       # the leg's plane leans so that the foot travels over its own track
                fall = -self.rig.thigh * math.cos(a) - self.rig.calf * math.cos(c)
                ankle[q] = h + [level, -math.sqrt(max(fall ** 2 - level ** 2, 1)), self.rig.thigh * math.sin(a) + self.rig.calf * math.sin(c)]
                pitch[q] = -math.degrees(c) + plant[m]
                cap[q] = pitch[q] + c0 * (1 - smooth(k[m] / .25)) + c1 * smooth((k[m] - .8) / .2)
        return dict(ankle=ankle, pitch=pitch, cap=cap, yaw=np.full(n, side * float(self.out)), down=down)


def _spline(xs, ys, x, slope0, slope1):
    """A cubic through the points with the speed given at both ends and as little bending as it can have between them."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    n, h = len(xs), np.diff(xs)
    A, b = np.zeros((n, n)), np.zeros(n)
    A[0, 0], b[0], A[-1, -1], b[-1] = 1, slope0, 1, slope1
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = 1 / h[i - 1], 2 / h[i - 1] + 2 / h[i], 1 / h[i]
        b[i] = 3 * ((ys[i] - ys[i - 1]) / h[i - 1] ** 2 + (ys[i + 1] - ys[i]) / h[i] ** 2)
    m = np.linalg.solve(A, b)
    i = np.clip(np.searchsorted(xs, x, "right") - 1, 0, n - 2)
    s = (x - xs[i]) / h[i]
    return (1 + 2 * s) * (1 - s) ** 2 * ys[i] + s * (1 - s) ** 2 * h[i] * m[i] + s * s * (3 - 2 * s) * ys[i + 1] + s * s * (s - 1) * h[i] * m[i + 1]
