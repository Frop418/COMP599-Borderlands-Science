"""Pre-game features. Player history consists of completed, strictly earlier games."""

import numpy as np
from math import ceil


def points(x):
    return ceil(x - 1e-9)


def board_features(s, level):
    lengths = np.array(list(map(len, s.board)))
    score = s.score
    start = points(score)
    if level not in (6, 7, 8) or s.steps or s.ended or s.par <= start or s.budget <= 0:
        raise ValueError("Expected fresh level 6–8 puzzle below par")
    singles = sum("-" in pair for pair in s.guides)
    letters = [v for pair in s.guides for v in pair if v != "-"]
    counts = [
        sum(j < len(col) and col[j] in pair and col[j] != "-" for col in s.board)
        for j, pair in enumerate(s.guides)
    ]
    return [
        level,
        len(lengths),
        s.budget,
        s.par,
        start,
        s.par - start,
        lengths.mean(),
        lengths.std(),
        lengths.min(),
        lengths.max(),
        singles,
        *[letters.count(k) for k in "ACGT"],
        score / lengths.sum(),
        sum(counts) / lengths.sum(),
        counts.count(len(lengths)),
        s.budget / len(lengths),
    ]


def hist_features(history):
    h = np.asarray(list(history)[-3:], float)
    if not h.size:
        return np.zeros(13)
    if (
        h.ndim != 2
        or h.shape[1] != 3
        or not np.isfinite(h).all()
        or (h < 0).any()
        or (h[:, 1] <= 0).any()
    ):
        raise ValueError(
            "Expected past [achievement percent, efficiency, moves after par] triples"
        )
    z = np.log1p(h)
    return np.r_[len(h), z.mean(0), z.std(0), np.median(z, axis=0), z[-1]]
