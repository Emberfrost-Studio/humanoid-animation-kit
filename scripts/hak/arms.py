"""What an arm can do. LIMITS and angles() measure each joint the way people do (usual clinical ranges); the solver (flow.py) and the checker (checks.py) use the same numbers."""
import numpy as np

# way: (without strain, at all), degrees
LIMITS = {"wrist, toward the palm": (22, 60), "wrist, toward its back": (32, 65), "wrist, to the thumb's side": (12, 24), "wrist, to the little finger's side": (18, 38),
          "forearm, palm turned up": (75, 95), "forearm, palm turned down": (75, 95), "elbow, bent": (135, 150), "upper arm, behind the body": (30, 55), "upper arm, raised and back": (22, 46),
          "upper arm, across the chest": (28, 48), "upper arm, rolled out": (65, 95), "upper arm, rolled in": (75, 100), "elbow, turned in": (36, 60), "elbow, turned out": (78, 112)}


def norm(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def dot(a, b):
    return (a * b).sum(-1)


def flat(v, axis):
    """v without its part along axis, unit length."""
    return norm(v - axis * dot(v, axis)[..., None])


def around(axis, a, b):
    """Degrees from a to b about axis; both square to it."""
    return np.degrees(np.arctan2(dot(np.cross(a, b), axis), dot(a, b)))


def swing(u, v, down=(0., -1., 0.)):
    """v carried along as a limb swings the shortest way from hanging down to u."""
    down = np.broadcast_to(np.asarray(down, float), u.shape)
    w, c = np.cross(down, u), dot(u, down)[..., None]
    v = np.broadcast_to(v, u.shape)
    return v * c + np.cross(w, v) + w * dot(w, v)[..., None] / np.maximum(1 + c, 1e-6)


def elbow_side(e, w):
    """Degrees the elbow stands off its natural place, turned about the line from shoulder to wrist: over 0 outward and up, under 0 in toward the breastbone or the spine. e, w: elbow and wrist from the shoulder
    in the chest's axes, x = outward for either arm. Every single joint can be within its limits and the arm still look broken: this is the number that sees it. Not judged with a straight arm or a raised hand."""
    a, pole = norm(w), np.array([.45, -1., -.35])
    off = e - a * dot(e, a)[..., None]
    p = pole - a * dot(a, pole)[..., None]
    sure = np.clip((np.linalg.norm(off, axis=-1) - 4) / 5, 0, 1) * np.clip((np.linalg.norm(p, axis=-1) - .15) / .25, 0, 1) * np.clip((14 - w[..., 1]) / 12, 0, 1)
    return np.degrees(np.arctan2(dot(np.cross(p, off), a), dot(p, off))) * sure


def angles(s, C, A, E, W, F, T, P):
    """{way: degrees}. C: the chest's turn since rest; A, E, W: shoulder, elbow, wrist; F, T, P: which way the hand's fingers, its thumb side and its palm point. Rows a frame."""
    g = 1 if s == "l" else -1
    u, f = norm(E - A), norm(W - E)
    flex, dev = -np.degrees(np.arctan2(dot(f, P), dot(f, F))), np.degrees(np.arcsin(np.clip(dot(f, T), -1, 1)))
    bend = np.degrees(np.arccos(np.clip(dot(u, f), -1, 1)))
    roll = around(f, flat(-u, f), flat(T, f)) * g * np.clip((bend - 10) / 12, 0, 1)                 # 0: elbow bent, thumb up. A straight arm rolls as one piece
    c, d = np.einsum("...ji,...j->...i", C, u), np.einsum("...ji,...j->...i", C, f)
    lifted = np.degrees(np.arccos(np.clip(-c[..., 1], -1, 1)))                                      # 0: hanging
    back, across = np.degrees(np.arcsin(np.clip(-c[..., 2], -1, 1))), np.degrees(np.arcsin(np.clip(-c[..., 0] * g, -1, 1)))
    turned = around(c, flat(swing(c, np.array([0, 0, 1.])), c), flat(d, c)) * -g * np.clip((bend - 15) / 12, 0, 1) * np.clip((140 - lifted) / 25, 0, 1)      # the forearm against where it would point if the arm had only swung there
    high = lifted > 50
    inside = lambda v: np.einsum("...ji,...j->...i", C, v) * [g, 1, 1]
    side = elbow_side(inside(E - A), inside(W - A))
    return {"wrist, toward the palm": flex, "wrist, toward its back": -flex, "wrist, to the little finger's side": dev, "wrist, to the thumb's side": -dev, "forearm, palm turned up": -roll,
            "forearm, palm turned down": roll, "elbow, bent": bend, "upper arm, behind the body": back * ~high, "upper arm, raised and back": back * high, "upper arm, across the chest": across,
            "upper arm, rolled out": turned, "upper arm, rolled in": -turned, "elbow, turned in": -side, "elbow, turned out": side}
