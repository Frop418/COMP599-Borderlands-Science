from collections import deque
from pathlib import Path
from math import ceil
import numpy as np
from .board import END, design, FEATURES
from .recovery import MistakeMemory, recover, restores
from .kernel import pack, run
from dataclasses import dataclass


def rounded(x):
    return ceil(x - 1e-9)


class Memory:
    def __init__(self, s):
        self.history = deque(maxlen=12)
        self.best = s.board
        self.high = s.score
        self.first = 0 if rounded(s.score) >= s.par else None
        self.initial = rounded(s.score)

    def record(self, s, a, t):
        if a == END:
            return
        self.history.append((s.board, a, t.change))
        if t.score > self.high + 1e-8:
            self.high = t.score
            self.best = t.board
        if self.first is None and rounded(t.score) >= t.par:
            self.first = t.steps


class Policy:
    def __init__(self, state, *, seed, goal):
        if state.steps or state.ended:
            raise ValueError("Expected a fresh board")
        self.memory = Memory(state)
        self.state = state
        self.goal = dict(goal)
        self.rng = np.random.default_rng(seed)
        self.mistakes = MistakeMemory()
        self._cache = None

    def advance(self, a):
        old = self.state
        t = old.step(a)
        self.memory.record(old, a, t)
        self.mistakes.record(old, t)
        self.state = t
        self._cache = None
        return t

    def probabilities(self):
        if self.state.ended:
            return {}
        if self._cache is None:
            self._cache = self.recover_policy(self.action_prior())
        return self._cache.copy()

    def sample(self):
        p = self.probabilities()
        if not p:
            raise ValueError("Game ended")
        return tuple(p)[self.rng.choice(len(p), p=list(p.values()))]


class MarkovAgent(Policy):
    def __init__(self, state, *, difficulty, profile, **kwargs):
        super().__init__(state, **kwargs)
        self.level = int(difficulty)
        self.profile = np.asarray(profile, float)
        if (
            self.level not in (6, 7, 8)
            or self.profile.shape != (6,)
            or not np.all(self.profile >= 0)
            or not np.isclose(self.profile.sum(), 1)
        ):
            raise ValueError("Expected level 6–8 and six profile probabilities")
        self.initial = state
        self.edits = []
        with np.load(Path(__file__).with_name("weights.npz")) as d:
            self.edit_weights = d["edit"]
            self.stop_weights = d["stop"]

    def advance(self, a):
        t = super().advance(a)
        if a != END:
            self.edits.append((a.col, a.row, int(a.kind == "insert")))
        return t

    def post_offset(self):
        return 0.0

    def pace_offset(self):
        return 0.0

    def action_prior(self):
        s = self.state
        if s.ended:
            return {}
        choices = s.legal()
        if len(choices) == 1:
            return {END: 1.0}
        X = np.empty((1, len(choices) - 1, 106), np.float32)
        Z = np.empty((len(self.edits) + 1, 30), np.float32)
        actions = np.asarray(self.edits, np.int64).reshape(-1, 3)
        post, score, n = run(
            *pack(self.initial),
            s.budget,
            s.par,
            self.level,
            self.profile,
            actions,
            X,
            Z,
        )
        if (
            n != len(choices) - 1
            or score != rounded(s.score)
            or post != (-1 if self.memory.first is None else self.memory.first)
        ):
            raise ValueError("Transition state mismatch")
        logits = X[0] @ self.edit_weights
        stop = Z[-1] @ self.stop_weights if post >= 0 else -np.inf
        if self.goal is not None:
            # Tilt the human distribution towards the V5 goal, retaining stochastic choices.
            delta = X[0, :, 26] - X[0, :, 27]
            lag = self.goal["target_score"] - score
            if post < 0:
                pace = self.memory.initial + (s.par - self.memory.initial) * min(
                    1, (s.steps + 1) / self.goal["moves_to_par"]
                )
                pressure = np.clip(
                    0.32 * (pace - score) + 0.28 - self.pace_offset(), 0, 1.25
                )
            else:
                left = self.goal["extra_moves"] - (s.steps - post)
                pressure = np.clip(0.25 * lag + 0.25 + self.post_offset(), 0.1, 1.5)
                stop += np.clip(1 - 0.65 * left, -3, 4) + np.clip(-0.4 * lag, -2, 1)
            logits += pressure * np.clip(delta, -2, 4)
        p = np.exp(logits - logits.max())
        end = 1 / (1 + np.exp(-np.clip(stop, -40, 40))) if post >= 0 else 0.0
        return dict(zip(choices, [*(p * (1 - end) / p.sum()), end]))


@dataclass(frozen=True)
class Settings:
    undo_odds: float = 0.63
    explore: float = 0.06
    late: float = 2.8
    pace: float = 0.08
    opening_stop: float = 0.36
    post_gain: float = 0.55
    overdue: float = 2.8


class Calibrated(MarkovAgent):
    def __init__(self, *args, settings=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings = settings or Settings()

    def post_offset(self):
        return self.settings.post_gain

    def pace_offset(self):
        return self.settings.pace

    def action_prior(self):
        p = super().action_prior()
        if not self.goal or len(p) < 2:
            return p
        s = self.state
        config = self.settings
        end = p[END]
        if self.memory.first is not None:
            age = s.steps - self.memory.first
            over = age - self.goal["extra_moves"]
            # The effect grows after the planned horizon. Temper it below par.
            adjustment = (
                config.opening_stop
                if age == 0
                else config.late * np.clip(0.45 + 0.22 * over, 0, 2.5)
            )
            if age > 0 and over >= 0:
                adjustment += config.overdue * min(2.0, 1 + over / 5)
            if rounded(s.score) < s.par:
                adjustment = min(0, adjustment) - 2
            odds = np.exp(adjustment)
            norm = 1 - end + end * odds
            return {a: v * (odds if a == END else 1) / norm for a, v in p.items()}
        return p

    def recover_policy(self, weights):
        s = self.state
        cfg = self.settings
        p = recover(
            s, self.memory, weights, undo=0, explore=cfg.explore, mistakes=self.mistakes
        )
        if s.change >= 0 or len(p) < 3:
            return p
        actions = list(p)[:-1]
        back = restores(s, actions, self.memory.history[-1][0])
        if not back.any():
            return p
        v = np.array([p[a] for a in actions])
        v[back] *= cfg.undo_odds
        if v.sum() <= 0:
            return p
        v *= (1 - p[END]) / v.sum()
        return {**dict(zip(actions, v)), END: p[END]}


class Agent(Calibrated):
    """PolicyModel with fixed goals and stochastic local two-edit lookahead."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.plan_rng = np.random.default_rng(
            int(self.rng.bit_generator.state["state"]["state"])
        )
        self.focus = False
        self.scans = 0

    def advance(self, a):
        t = super().advance(a)
        if not t.ended:
            skill = (t.par - self.memory.initial) / self.goal["moves_to_par"]
            self.focus = self.plan_rng.random() < np.clip(
                0.12 + 0.14 * skill, 0.15, 0.48
            )
        return t

    def action_prior(self):
        p = super().action_prior()
        if len(p) < 3 or not self.focus:
            return p
        self.scans += 1
        s = self.state
        # Consider a local second edit, excluding an immediate reversal.
        candidates = sorted(list(p)[:-1], key=p.get, reverse=True)[:4]
        for a in candidates:
            t = s.step(a)
            choices = [b for b in t.legal() if b.col == a.col and b.row != a.row]
            if choices:
                x = design(t, choices)
                gain = float(
                    np.max(
                        x[:, FEATURES.index("gain_size")]
                        - x[:, FEATURES.index("loss_size")]
                    )
                )
                if gain > 0 and t.change + gain > 0:
                    p[a] *= np.exp(min(1.4, 0.55 * gain))
        scale = (1 - p[END]) / sum(v for k, v in p.items() if k != END)
        return {a: v if a == END else v * scale for a, v in p.items()}
