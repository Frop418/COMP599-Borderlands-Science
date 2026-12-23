"""Reproducible offline BLS simulations."""

import json
from pathlib import Path
from .board import Action, State, END
from .metrics import evaluate

__all__ = ["Action", "State", "END", "play", "load_puzzle"]


def load_puzzle(path=None):
    """Load a level 6–8 puzzle. Tile strings and guides run bottom to top."""
    d = json.loads(
        (Path(path) if path else Path(__file__).with_name("demo.json")).read_text(
            encoding="utf8"
        )
    )
    cols = d["columns"]
    guides = d["guides"]
    if (
        not isinstance(cols, list)
        or len(cols) < 2
        or any(not isinstance(x, str) for x in cols)
    ):
        raise ValueError("Supply at least two column strings")
    if not isinstance(guides, list) or any(
        not isinstance(g, str) or len(g) != 2 or g == "--" or set(g) - set("ACGT-")
        for g in guides
    ):
        raise ValueError("Each guide must be a two-character string such as AG or -C")
    if d["level"] not in (6, 7, 8):
        raise ValueError("Supported levels are 6, 7 and 8")
    return State.start(cols, guides, d["par"], d["max_gaps"]), d["level"]


def play(state, level, *, seed=599, history=(), model=None, limit=120, predictor=None):
    """Return a JSON-ready transcript. Coordinate pairs are one-based from bottom left."""
    if model is None:
        from player import Model
        model = Model()
    agent = model.agent(
        state,
        level,
        history,
        seed=seed,
        **({"predictor": predictor} if predictor is not None else {}),
    )
    scores = [state.score]
    edits = []
    for _ in range(limit):
        move = agent.sample()
        t = agent.advance(move)
        if move == END:
            break
        scores.append(t.score)
        edits.append(
            dict(
                move=len(edits) + 1,
                action=move.kind,
                column=move.col + 1,
                row=move.row + 1,
                score=t.score,
                gaps_left=t.remaining,
            )
        )
    return dict(
        seed=seed,
        level=level,
        par=state.par,
        start=scores[0],
        score=scores[-1],
        moves=len(edits),
        capped=not agent.state.ended,
        goal=agent.goal,
        lookahead_scans=agent.scans,
        **evaluate(scores, state.par),
        edits=edits,
        final_board=agent.state.board,
    )
