"""Agent combines the PolicyModel move policy with adapted Qwen and a learned stop probability."""

from pathlib import Path
import numpy as np
from core import END, State, Action, load_puzzle, play as _play
from core.recovery import restores
from core.goals import PlayerModel
from core.policy import rounded
from core.qwen import Agent as Assisted, Advisor

BETA = np.load(Path(__file__).with_name("hazard.npy"), allow_pickle=False)
if BETA.shape != (16,) or not np.isfinite(BETA).all():
    raise ValueError("Invalid persistence model")
BETA.flags.writeable = False


def stop_probability(s, level, first, history):
    """Conditional probability of ending the game at this decision."""
    if first is None or rounded(s.score) < s.par:
        return 0.0
    age = s.steps - first
    prior = np.log1p(np.mean([v[2] for v in history])) if history else 1.5
    x = np.array(
        [
            1,
            age == 0,
            age == 1,
            2 <= age <= 4,
            5 <= age <= 10,
            np.log1p(age) / 3,
            level - 7,
            s.remaining == 0,
            s.remaining == 1,
            s.remaining / max(1, s.budget),
            s.change > 1e-7,
            s.change < -1e-7,
            np.log1p(first) / 3,
            prior - 1.5,
            bool(history),
            np.log1p(max(0, s.score - s.par)) / 2,
        ]
    )
    return float(1 / (1 + np.exp(-(x @ BETA))))


class Agent(Assisted):
    def __init__(self, *args, history=(), predictor=None, **kwargs):
        self.rejected = {}
        self.history = list(history)[-3:]
        super().__init__(*args, predictor=Advisor(predictor), **kwargs)

    def advance(self, action):
        before = self.state
        after = super().advance(action)
        if action != END and len(self.memory.history) >= 2:
            origin, _, gain = self.memory.history[-2]
            if after.board == origin and gain <= 1e-8:
                self.rejected.setdefault(origin, set()).add(before.board)
        return after

    def recover_policy(self, weights):
        # Filter last so Qwen cannot restore probability to an abandoned edit.
        p = self._with_persistence(weights)
        rejected = self.rejected.get(self.state.board)
        if not rejected:
            return p
        actions = [a for a in p if a != END]
        blocked = np.zeros(len(actions), dtype=bool)
        for board in rejected:
            blocked |= restores(self.state, actions, board)
        if not blocked.any() or blocked.all():
            return p
        v = np.array([p[a] for a in actions])
        v[blocked] = 0
        if v.sum() == 0:
            v[~blocked] = 1
        v *= (1 - p[END]) / v.sum()
        return {**dict(zip(actions, v)), END: p[END]}

    def _with_persistence(self, weights):
        p = super().recover_policy(weights)
        if self.memory.first is None or len(p) < 2:
            return p
        # Retain PolicyModel's relative preferences for legal edits. Replace only the stop decision.
        end = stop_probability(self.state, self.level, self.memory.first, self.history)
        actions = [a for a in p if a != END]
        v = np.array([p[a] for a in actions])
        if v.sum() <= 0:
            return p
        v /= v.sum()
        return {**dict(zip(actions, v * (1 - end))), END: end}


class Model(PlayerModel):
    def agent(self, state, level, history=(), *, seed, predictor=None):
        history = list(history)[-3:]
        stream, play = np.random.SeedSequence(seed).spawn(2)
        goal = self.goals(state, level, history, rng=np.random.default_rng(stream))[0]
        return Agent(
            state,
            difficulty=level,
            profile=self.probabilities(history),
            history=history,
            seed=play,
            goal=goal,
            predictor=predictor,
        )


def play(state, level, *, seed=599, history=(), model=None, limit=120, predictor=None):
    """Simulate an agent game. By default use the bundled adapted Qwen predictions."""
    if model is not None and not isinstance(model, Model):
        raise TypeError("Expected an agent model")
    return _play(
        state,
        level,
        seed=seed,
        history=history,
        model=model or Model(),
        limit=limit,
        predictor=predictor,
    )
