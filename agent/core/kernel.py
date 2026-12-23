"""Numeric replay and input features for inference. Zero is a gap."""

import numpy as np
from math import log1p


def pack(s):
    b = np.zeros((len(s.board), len(s.guides)), np.int16)
    g = np.zeros((len(s.guides), 5), np.int16)
    for i, x in enumerate(s.board):
        b[i, : len(x)] = ["-ACGT".index(c) for c in x]
    for j, p in enumerate(s.guides):
        for c in p:
            if c != "-":
                g[j, "-ACGT".index(c)] = 1
    return b, g, np.array(list(map(len, s.board)), np.int64)


def run(b, g, lens, budget, par, level, profile, actions, X, Z):
    w, h = b.shape
    free = budget
    counts = np.zeros(h, np.int64)
    for i in range(w):
        for j in range(lens[i]):
            counts[j] += g[j, b[i, j]]
            free -= int(b[i, j] == 0)
    score = counts.sum() * 20 + 3 * w * (counts == w).sum()
    best = score
    post = -1
    prev = 0
    gains = np.zeros(len(actions) + 1, np.int64)
    cs = np.empty((w * h, 2), np.int64)
    last = -1
    for t in range(len(actions) + 1):
        met = (score + 19) // 20 >= par
        if post < 0 and met:
            post = t
        prevc = -1 if t == 0 else actions[t - 1, 0]
        prevr = -1 if t == 0 else actions[t - 1, 1]
        loss = prev < 0
        flat = prev == 0
        recent = gains[max(0, t - 3) : t].sum() / 20.0
        scarcity = 1 - free / budget
        n = 0
        for i in range(w):
            for j in range(lens[i]):
                if b[i, j] == 0 or (free > 0 and lens[i] < h):
                    cs[n, 0] = i
                    cs[n, 1] = j
                    n += 1
        if post >= 0:
            z = Z[t]
            vals = (
                1.0,
                1.0 * (met),
                1.0 * (post == t),
                log1p(t - post),
                1.0 * (free == 0),
                scarcity,
                1.0 * (loss),
                1.0 * (flat),
                min(5.0, (best - score) / 20.0),
                1.0 * (level - 7),
                log1p(t),
                min(5.0, score / 20.0 - par),
                1.0 * (t - post == 1),
                1.0 * (prev > 0),
                recent,
                log1p(n),
                1.0 * (prev < 0 and met),
                1.0 * ((score + 19) // 20 == par),
            )
            for k in range(len(vals)):
                z[k] = vals[k]
            for k in range(len(profile)):
                z[18 + k] = profile[k]
                z[24 + k] = profile[k] * (post == t)
        if t == len(actions):
            for a in range(n):
                i, j = cs[a]
                rm = b[i, j] == 0
                delta = 0
                for k in range(j, lens[i] + int(not rm)):
                    old = g[k, b[i, k]] if k < lens[i] else 0
                    new = (
                        (g[k, b[i, k + 1]] if k + 1 < lens[i] else 0)
                        if rm
                        else (0 if k == j else g[k, b[i, k - 1]])
                    )
                    diff = new - old
                    delta += 20 * diff + 3 * w * (
                        int(counts[k] + diff == w) - int(counts[k] == w)
                    )
                pos = i / (w - 1.0)
                dx = i - prevc if t else 0
                same = i == prevc
                row = j == prevr
                undo = same and row and rm and last == 1
                back = same and row and not rm and last == 0
                near = abs(dx) == 1
                up = delta > 0
                down = delta < 0
                x = X[0, a]
                age = 0.0
                retry = False
                for m in range(t - 1, max(-1, t - 13), -1):
                    if actions[m, 0] == i:
                        if age == 0:
                            age = 1.0 / (t - m)
                        if (
                            actions[m, 1] == j
                            and actions[m, 2] == int(not rm)
                            and gains[m] <= 0
                        ):
                            retry = True
                x[0] = pos
                x[1] = pos < 0.333
                x[2] = pos > 0.666
                x[3] = i == 0
                x[4] = i == w - 1
                x[5] = j == 0
                x[6] = j == lens[i] - 1
                x[7] = j / h
                x[8] = same
                x[9] = near
                x[10] = dx > 0
                x[11] = abs(dx) / w
                x[12] = row
                x[13] = row and dx > 0
                x[14] = rm
                x[15] = rm and last == 0
                x[16] = undo
                x[17] = back
                x[18] = undo and loss
                x[19] = undo and flat
                x[20] = back and loss
                x[21] = back and flat
                x[22] = g[j, b[i, j]]
                x[23] = 0 if rm else g[j + 1, b[i, j]]
                x[24] = up
                x[25] = down
                x[26] = max(0, delta) / 20.0
                x[27] = max(0, -delta) / 20.0
                x[28] = age
                x[29] = retry
                x[30] = t > 1 and i == actions[t - 2, 0]
                x[31] = abs(dx) == 2
                x[32] = abs(dx) == 3
                x[33] = same and abs(j - prevr) == 1
                x[34] = near and row
                x[35] = dx == 1
                x[36] = dx == 2
                x[37] = rm and free == 0
                x[38] = rm * scarcity
                x[39] = rm and post >= 0
                x[40] = up and post >= 0
                x[41] = down and post >= 0
                x[42] = same and loss
                x[43] = same and flat
                x[44] = near and loss
                x[45] = near and flat
                x[46] = up and loss
                x[47] = down and loss
                x[48] = t == 0 and i == 0
                x[49] = t == 0 and j == 0
                x[50] = t == 0 and i == w - 1
                x[51] = pos * (t == 0)
                x[52] = up and t == 0
                x[53] = up * scarcity
                x[54] = down * scarcity
                x[55] = up * (level - 7)
                x[56] = same * (level - 7)
                x[57] = rm * (level - 7)
                x[58] = up * recent
                x[59] = rm * recent
                x[60] = undo * scarcity
                x[61] = undo and post >= 0
                x[62] = rm and loss
                x[63] = up and (score + delta + 19) // 20 >= par and (not met)
                x[64] = down and met and ((score + delta + 19) // 20 < par)
                x[65] = row and last == 0
                x[66] = rm and j == 0
                x[67] = rm and same
                x[68] = rm and up
                x[69] = rm and down
                for k in range(6):
                    for d, val in enumerate((up, down, rm, same, near, undo)):
                        x[70 + k * 6 + d] = profile[k] * val

        if t == len(actions):
            break
        i, j, last = actions[t]
        length = lens[i]
        for k in range(j, length):
            counts[k] -= g[k, b[i, k]]
        if last == 1:
            for k in range(length, j, -1):
                b[i, k] = b[i, k - 1]
            b[i, j] = 0
            lens[i] += 1
            free -= 1
        else:
            for k in range(j, length - 1):
                b[i, k] = b[i, k + 1]
            b[i, length - 1] = 0
            lens[i] -= 1
            free += 1
        for k in range(j, lens[i]):
            counts[k] += g[k, b[i, k]]
        newscore = counts.sum() * 20 + 3 * w * (counts == w).sum()
        prev = newscore - score
        gains[t] = prev
        score = newscore
        best = max(score, best)
    return post, (score + 19) // 20, n
