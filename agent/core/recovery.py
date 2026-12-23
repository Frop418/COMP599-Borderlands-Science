"""Reweight legal edits after setbacks while preserving the probability of stopping."""

from .board import END, FEATURES, design
import numpy as np


def restores(state, actions, board):
    """Match board outcomes, including equivalent edits of consecutive gaps."""
    mask = np.zeros(len(actions), bool)
    diff = [i for i, (x, y) in enumerate(zip(state.board, board)) if x != y]
    if len(diff) == 1:
        c = diff[0]
        for i, a in enumerate(actions):
            if a.col == c:
                x = state.board[c]
                j = a.row
                mask[i] = (
                    x[:j] + ("-" + x[j:] if a.kind == "insert" else x[j + 1 :])
                ) == board[c]
    return mask


def divert(p, source, target, fraction):
    """Transfer a fraction of source mass proportionally among alternatives."""
    total = p[target].sum()
    if total > 0:
        p[target] *= 1 + fraction * p[source].sum() / total
        p[source] *= 1 - fraction


class MistakeMemory:
    """Per-game raw score losses, keyed by the exact directed board transition."""

    def __init__(self):
        self.losses = {}

    def record(self, before, after):
        if after.change < -1e-8:
            targets = self.losses.setdefault(before.board, {})
            targets[after.board] = targets.get(after.board, 0) + 1

    def mask(self, state, actions):
        failed = np.zeros(len(actions), bool)
        for board in self.losses.get(state.board, {}):
            failed |= restores(state, actions, board)
        return failed


def recover(
    state, memory, weights, undo=0.14, retry=0.22, explore=0.48, *, mistakes=None
):
    h = memory.history
    recent = any(g < -1e-8 for _, _, g in list(h)[-3:])
    known = mistakes is not None and state.board in mistakes.losses
    if not recent and not known:
        return weights
    actions = [a for a in weights if a != END]
    if len(actions) < 2:
        return weights
    p = np.array([weights[a] for a in actions], float)
    if len(h) >= 2 and h[-2][2] < -1e-8 and state.board == h[-2][0]:
        redo = restores(state, actions, h[-1][0])
        if not known:
            divert(p, redo, ~redo, 1 - retry)
    elif recent and min(np.cumsum([g for _, _, g in list(h)[-3:][::-1]])) < -1e-8:
        back = (
            restores(state, actions, h[-1][0])
            if state.change < -1e-8
            else np.zeros(len(p), bool)
        )
        divert(p, ~back, back, undo)
        # Allow neutral exploration if continuing instead of undoing.
        flat = design(state, actions)[:, FEATURES.index("flat")] > 0
        divert(p, ~back & ~flat, ~back & flat, explore)
    if known:
        # Apply the retry rule once, including immediate retries, after exploration.
        failed = mistakes.mask(state, actions)
        divert(p, failed, ~failed, 1 - retry)
    return {**weights, **dict(zip(actions, p))}
