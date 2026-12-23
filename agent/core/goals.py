"""Conditional distribution of complete human game outcomes. Inference needs NumPy only."""

from pathlib import Path
import numpy as np
from .features import board_features, hist_features

MODEL = Path(__file__).with_name("model.npz")


def membership(h, d):
    z = (h[:, 1:4] - d["center"]) / d["scale"]
    delta = z[:, None, :] - d["means"]
    logp = d["offset"] - 0.5 * np.einsum(
        "nki,kij,nkj->nk", delta, d["precision"], delta
    )
    p = np.exp(logp - logp.max(axis=1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    # Sparse histories get less influence. No history gets the training prior.
    w = h[:, :1] / 3
    return w * p + (1 - w) * d["prior"]


def features(b, h, d):
    return np.column_stack([b, h, membership(h, d)]).astype(np.float32)


class PlayerModel:
    def __init__(self, path=MODEL):
        with np.load(path, allow_pickle=False) as f:
            self.d = dict(f)

    def probabilities(self, history=()):
        return membership(hist_features(history)[None], self.d)[0]

    def leaves(self, b, h):
        x = features(b, h, self.d)
        d = self.d
        nodes = np.broadcast_to(d["roots"], (len(x), len(d["roots"]))).copy()
        rows = np.arange(len(x))[:, None]
        for _ in range(int(d["depth"])):
            f = d["feature"][nodes]
            nodes = np.where(
                f < 0,
                nodes,
                np.where(
                    x[rows, f] <= d["threshold"][nodes],
                    d["left"][nodes],
                    d["right"][nodes],
                ),
            )
        return nodes

    def draws(self, b, h, rng, size):
        if size < 1:
            raise ValueError("Positive draw count required")
        # Choose a tree, then draw one joint triple from the corresponding leaf.
        d = self.d
        nodes = self.leaves(b, h)
        chosen = np.take_along_axis(
            nodes, rng.integers(nodes.shape[1], size=(len(b), size)), 1
        )
        pos = d["begin"][chosen] + rng.integers(d["count"][chosen])
        y = d["outcomes"][d["order"][pos]].astype(float)
        y[:, :, 0] += np.ceil(b[:, 3, None] - 1e-9)
        return y

    def goals(self, state, level, history=(), *, rng, size=1):
        b = np.array([board_features(state, level)])
        y = self.draws(b, hist_features(history)[None], rng, size)[0]
        gap = b[0, 5]
        return [
            dict(
                target_score=int(score),
                moves_to_par=int(k),
                extra_moves=int(extra),
                achievement_pct=float(100 * (score - b[0, 4]) / gap),
                efficiency=float(gap / k),
            )
            for score, k, extra in y
        ]
