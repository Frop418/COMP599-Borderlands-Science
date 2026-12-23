"""Qwen move-type advice for the PolicyModel agent."""

import numpy as np
from .policy import Agent as Parent, END


def key(level, prev, change, age, free):
    phase = "a" if age < 0 else "b" if age == 0 else "c" if age <= 3 else "d"
    last = (
        "S"
        if prev is None
        else ("I" if prev[2] else "R")
        + ("+" if change > 1e-7 else "-" if change < -1e-7 else "=")
        + phase
    )
    return str(level) + last + ("0" if free == 0 else "1" if free < 3 else "2")


def label(prev, act, w):
    if act is None:
        return 6
    c, j, ins = act
    if prev is None:
        return min(2, 3 * c // w)
    if act[:2] == prev[:2] and ins != prev[2]:
        return 3 if ins else 4
    if not ins:
        return 5
    return min(2, abs(c - prev[0]))


def triple(a):
    return None if a is None or a == END else (a.col, a.row, int(a.kind == "insert"))


class Agent(Parent):
    def __init__(self, *args, predictor, **kw):
        super().__init__(*args, **kw)
        self.predictor = predictor
        self.log = []

    def recover_policy(self, weights):
        p = super().recover_policy(weights)
        if len(p) < 2:
            return p
        s = self.state
        prev = triple(s.previous)
        age = -1 if self.memory.first is None else s.steps - self.memory.first
        if age >= 0:
            return p
        k = key(self.level, prev, s.change, age, s.remaining)
        q = self.predictor(k)
        groups = np.array([label(prev, triple(a), len(s.board)) for a in p])
        v = np.array(list(p.values()))
        mass = np.bincount(groups, weights=v, minlength=7)
        mask = mass > 0
        from .tuning import mix

        stage = int(age >= 0) + int(age > 0)
        target = mix(mass, q, stage, self.predictor.weights)
        adjusted = v * np.divide(target, mass, out=np.ones(7), where=mask)[groups]
        self.log.append([k, q.tolist()])
        return dict(zip(p, adjusted / adjusted.sum()))


class Advisor:
    """Equal weight on conditional edit types until first par."""

    def __init__(self, live_predictor):
        self.weights = np.array([0.5, 0.0, 0.0, 0.0])
        if not callable(live_predictor):
            raise ValueError(
                "A live Qwen predictor is required. Run python scripts/setup_model.py first."
            )
        self.predict = live_predictor

    def __call__(self, k):
        return self.predict(k)
