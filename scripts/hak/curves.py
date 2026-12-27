"""Curves over time. RATE samples a second; everything is authored at this rate and thinned to the clip's frame rate when it is saved."""
import math

import numpy as np

RATE = 120


def clock(start, end):
    return np.arange(round(start * RATE), round(end * RATE) + 1) / RATE


def smooth(s):
    """0..1 with no speed and no acceleration at both ends."""
    s = np.clip(s, 0, 1)
    return s * s * s * (s * (6 * s - 15) + 10)


def ease(t, a, b):
    """0 before a, 1 after b."""
    return smooth((np.asarray(t, float) - a) / (b - a))


def pchip(xs, ys, x):
    """Monotone cubic through (xs, ys): never overshoots between the points."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) == 1:
        return np.full(np.shape(x), ys[0])
    h, d = np.diff(xs), np.diff(ys) / np.diff(xs)
    m = np.zeros(len(xs))
    for i in range(1, len(xs) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    x = np.clip(np.asarray(x, float), xs[0], xs[-1])
    i = np.clip(np.searchsorted(xs, x, "right") - 1, 0, len(h) - 1)
    s = (x - xs[i]) / h[i]
    return (1 + 2 * s) * (1 - s) ** 2 * ys[i] + s * (1 - s) ** 2 * h[i] * m[i] + s * s * (3 - 2 * s) * ys[i + 1] + s * s * (s - 1) * h[i] * m[i + 1]


def hermite5(s, T, p0, v0, a0, p1, v1, a1):
    """Quintic over s 0..1 lasting T seconds with place, speed and acceleration given at both ends."""
    s2, s3, s4, s5 = s * s, s ** 3, s ** 4, s ** 5
    return (p0 * (1 - 10 * s3 + 15 * s4 - 6 * s5) + v0 * T * (s - 6 * s3 + 8 * s4 - 3 * s5) + a0 * T * T * (s2 - 3 * s3 + 3 * s4 - s5) / 2
            + p1 * (10 * s3 - 15 * s4 + 6 * s5) + v1 * T * (-4 * s3 + 7 * s4 - 3 * s5) + a1 * T * T * (s3 - 2 * s4 + s5) / 2)


def gauss(x, seconds):
    """Smoothing without lag. .02-.03 s rounds a corner off, .08-.12 s makes a slow body part calm."""
    if seconds <= 0:
        return np.asarray(x, float)
    x = np.asarray(x, float)
    n = max(1, int(3 * seconds * RATE))
    k = np.exp(-.5 * (np.arange(-n, n + 1) / (seconds * RATE)) ** 2)
    k /= k.sum()
    pad = np.concatenate([np.repeat(x[:1], n, 0), x, np.repeat(x[-1:], n, 0)])
    return np.convolve(pad, k, "valid") if x.ndim == 1 else np.column_stack([np.convolve(pad[:, i], k, "valid") for i in range(x.shape[1])])


def spring(target, hertz, damping, start=None):
    """A mass on a spring that follows the target: lag, and overshoot when damping is under 1. For what hangs or drags behind: a head after a blow, a loose arm."""
    target = np.asarray(target, float)
    w, dt, out = 2 * math.pi * hertz, 1 / RATE, np.empty_like(target, float)
    x, v = np.array(target[0] if start is None else start, float), np.zeros_like(target[0], float)
    for i, goal in enumerate(target):
        for _ in range(4):
            v = v + (w * w * (goal - x) - 2 * damping * w * v) * dt / 4
            x = x + v * dt / 4
        out[i] = x
    return out


def wander(t, seed, period, amount):
    """Slow drift that never repeats, for a body that is never quite still."""
    r = np.random.default_rng(seed)
    f = 1 / period * np.array([.53, 1, 1.71])
    return amount * sum(a * np.sin(2 * math.pi * (fi * t + p)) for a, fi, p in zip((.5, .35, .15), f, r.random(3)))


def key(t, soft, *marks):
    """A smooth curve through (second, value) or (second, v1, v2, v3) marks: no overshoot, no corner. soft: smoothing in seconds.
    Heavy, slow parts take .06-.12; a strike takes .012-.025, or the smoothing eats its speed."""
    at = [m[0] for m in marks]
    v = np.array([m[1:] if len(m) > 2 or np.ndim(m[1]) == 0 else tuple(m[1]) for m in marks], float)
    assert all(a < b for a, b in zip(at, at[1:])), "marks must be in order of time: " + str([b for a, b in zip(at, at[1:]) if a >= b])
    out = gauss(np.column_stack([pchip(at, c, t) for c in v.T]), soft)
    return out[:, 0] if out.shape[1] == 1 else out


def loop_key(t, period, soft, *marks):
    """key() for a loop: the marks lie in 0 <= second < period and are repeated before and after, so the curve closes without a hitch."""
    many = [(m[0] + k * period, *m[1:]) for k in range(math.floor(t[0] / period) - 2, math.ceil(t[-1] / period) + 3) for m in marks]
    return key(t, soft, *many)


def run_out(t, start, stop, length, speed, quick=.075, slow=.42):
    """How far something has gone that passes `start` at `speed` and only ever gets slower, until it rests at `stop`: from a hit through the follow-through into the next wind-up without a second push.
    Take the way as a list of points with their length along it, and read it at this distance: np.interp(run_out(...), along, x). length and speed in the same unit of length."""
    f = np.linspace(0, stop - start, 4001)
    end = 1 - smooth((f / f[-1] - .8) / .2)
    a, b = np.exp(-f / quick) * end, np.exp(-(f / slow) ** 1.3) * end
    area = lambda y: float(((y[1:] + y[:-1]) / 2 * np.diff(f)).sum())
    share = (length / speed - area(b)) / (area(a) - area(b))
    if not 0 <= share <= 1:
        raise ValueError(f"a way of {length:.2f} does not fit {speed:.1f} a second falling to rest in {stop - start:.2f} s: between {speed * area(a):.2f} and {speed * area(b):.2f} does")
    v = share * a + (1 - share) * b
    gone = np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(f))])
    return np.interp(np.asarray(t, float) - start, f, gone * length / gone[-1])


def carry_on(t, at, way, start, stop, via, reach=60., hold=.05):
    """From a hit into the next wind-up in one go. at: where the fist is, way: where the weapon points, rows a sample, both in the room (seen from the chest, the chest's own turn would push the weapon on again).
    Between `start`, at or just after the hit, and `stop`, the hang before the next blow, they are replaced by one way through the poses `via`, a list of (x, y, z, and the weapon's direction, three more). The weapon's
    point `reach` cm before the fist begins with the speed it has, keeps most of it for `hold` seconds and from then on only gets slower: one rest between two hits, never a second push. Returns (at, way)."""
    i, j = (int(round((s - t[0]) * RATE)) for s in (start, stop))
    rows = np.column_stack([at, way])
    size = np.array([1, 1, 1, reach, reach, reach])
    speed = (rows[i] - rows[i - 1]) * RATE
    points = np.array([rows[i], rows[i] + speed * hold / 2, *via, rows[j]])
    points[:, 3:] /= np.linalg.norm(points[:, 3:], axis=1, keepdims=True)
    x = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points * size, axis=0), axis=1))])
    line = np.column_stack([pchip(x, c, np.linspace(0, x[-1], 2001)) for c in points.T])
    n = 240                                                                # round the corners at the poses off, and keep both ends where they are
    k = np.exp(-.5 * (np.arange(-n, n + 1) / (n / 2.5)) ** 2)
    line = np.column_stack([np.convolve(np.pad(c, n, mode="reflect", reflect_type="odd"), k / k.sum(), "valid") for c in line.T])
    line[:, 3:] /= np.linalg.norm(line[:, 3:], axis=1, keepdims=True)
    size_of = lambda d: .85 * np.linalg.norm(d[:, :3] + d[:, 3:] * reach, axis=1) + .15 * np.linalg.norm(d[:, :3], axis=1)
    along, fast = np.concatenate([[0], np.cumsum(size_of(np.diff(line, axis=0)))]), size_of(speed[None])[0]
    f, lasts = t[i:j + 1] - t[i], t[j] - t[i]

    def gone(slow, quick=.04):                                             # slow: the share of the blow's speed left for the way back into the wind-up, which creeps to its rest
        v = ((1 - smooth(f / (hold + 2 * quick))) * (1 - slow) + slow) * (1 - smooth((f / lasts - .4) / .6))
        return np.concatenate([[0], np.cumsum((v[1:] + v[:-1]) / 2) / RATE]) * fast

    low, high = 0., .5
    if not gone(low)[-1] <= along[-1] <= gone(high)[-1]:
        raise ValueError(f"the way is {along[-1]:.0f} cm; from {fast / 100:.0f} m/s to rest in {lasts:.2f} s it must be {gone(low)[-1]:.0f} to {gone(high)[-1]:.0f}: move `via` or `stop`")
    for _ in range(40):
        low, high = ((low + high) / 2, high) if gone((low + high) / 2)[-1] < along[-1] else (low, (low + high) / 2)
    d = gone(low)
    rows[i:j + 1] = np.column_stack([np.interp(d * along[-1] / d[-1], along, c) for c in line.T])
    return rows[:, :3], rows[:, 3:]


def pulse(t, second, much, wide=.012):
    """`much` at one second and almost nothing elsewhere: "exactly here at exactly this time"."""
    return much * np.exp(-.5 * ((np.asarray(t) - second) / wide) ** 2)
