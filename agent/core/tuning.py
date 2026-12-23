"""Mix edit choices and stopping probabilities separately."""

import numpy as np


def mix(mass, q, stage, w):
    q = q * (mass > 0)
    q = q / np.maximum(q.sum(-1, keepdims=True), 1e-30)
    # Conditional edits and binary stop receive independent weights.
    e = np.take(w, np.minimum(stage, 1))
    b = np.take(w, 1 + stage)
    stop = mass[..., 6] + b * (q[..., 6] - mass[..., 6])
    x = mass[..., :6] / np.maximum(1 - mass[..., 6:], 1e-20)
    y = q[..., :6] / np.maximum(q[..., :6].sum(-1, keepdims=True), 1e-20)
    y = np.where(y.sum(-1, keepdims=True) > 0, y, x)
    edits = (x + np.asarray(e)[..., None] * (y - x)) * (1 - stop[..., None])
    return np.concatenate((edits, stop[..., None]), axis=-1)
