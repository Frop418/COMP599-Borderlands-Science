"""Human action prior. Rows count upwards from zero, columns from the left."""

from dataclasses import dataclass
from math import log1p
import numpy as np


def compute_score(board, guides):
    """Count matching tiles with the 15% full-row bonus."""
    total = 0.0
    for row, pair in enumerate(guides):
        matches = sum(
            row < len(col) and col[row] != "-" and col[row] in pair for col in board
        )
        total += matches * 1.15 if matches == len(board) else matches
    return total


@dataclass(frozen=True)
class Action:
    kind: str
    col: int = -1
    row: int = -1


END = Action("end")


@dataclass(frozen=True)
class State:
    board: tuple
    guides: tuple
    par: float
    budget: int
    previous: Action | None = None
    change: float = 0.0
    steps: int = 0
    after_par: int | None = None
    ended: bool = False

    @classmethod
    def start(cls, columns, guides, par, budget):
        b = tuple(x.rstrip("-") for x in columns)
        g = tuple(tuple(str(k) for k in pair) for pair in guides)
        if (
            not b
            or not g
            or any(not x or len(x) > len(g) or set(x) - set("ACGT-") for x in b)
        ):
            raise ValueError("Check column lengths and alphabet")
        if (
            sum(x.count("-") for x in b) > budget
            or not np.isfinite(par)
            or int(budget) != budget
        ):
            raise ValueError("Invalid budget or target")
        state = cls(b, g, float(par), int(budget))
        return cls(
            b, g, float(par), int(budget), after_par=0 if state.score >= par else None
        )

    @property
    def score(self):
        return float(compute_score(self.board, self.guides))

    @property
    def remaining(self):
        return self.budget - sum(x.count("-") for x in self.board)

    def legal(self):
        if self.ended:
            return ()
        free = self.remaining
        return tuple(
            Action("remove" if ch == "-" else "insert", i, j)
            for i, x in enumerate(self.board)
            for j, ch in enumerate(x)
            if ch == "-" or (free > 0 and len(x) < len(self.guides))
        ) + (END,)

    def step(self, a):
        if a not in self.legal():
            raise ValueError(f"Illegal action {a}")
        if a == END:
            return State(
                self.board,
                self.guides,
                self.par,
                self.budget,
                a,
                0.0,
                self.steps,
                self.after_par,
                True,
            )
        i, j = a.col, a.row
        x = self.board[i]
        y = x[:j] + ("-" + x[j:] if a.kind == "insert" else x[j + 1 :])
        b = self.board[:i] + (y,) + self.board[i + 1 :]
        score = float(compute_score(b, self.guides))
        post = (
            self.after_par + 1
            if self.after_par is not None
            else (0 if score >= self.par else None)
        )
        return State(
            b,
            self.guides,
            self.par,
            self.budget,
            a,
            score - self.score,
            self.steps + 1,
            post,
        )


FEATURES = """opening_x opening_left opening_edge opening_bottom opening_top
left_half bottom top height existing_gaps same_column neighbor right distance same_row
repeat_row_right current_tile_matches next_row_match removal remove_after_remove
undo undo_loss undo_flat undo_win removal_scarcity remove_after_par
end end_above_par end_near_par end_full end_age end_post_age end_last_gain end_opening gain loss flat gain_size loss_size gain_at_par""".split()


def design(s, actions):
    """One feature vector per legal choice. Uses no future player information."""
    if not actions:
        raise ValueError("No choices in terminal state")
    p = s.previous
    first = p is None
    score = s.score
    met = score >= s.par
    free = s.remaining
    matches = [
        sum(k < len(b) and b[k] != "-" and b[k] in pair for b in s.board)
        for k, pair in enumerate(s.guides)
    ]
    bonus = len(s.board) * 0.15
    X = []
    for a in actions:
        if a == END:
            X.append(
                [0] * 26
                + [
                    1,
                    met,
                    abs(score - s.par) <= 1,
                    free == 0,
                    log1p(s.steps),
                    log1p(s.after_par or 0),
                    s.change > 0,
                    first,
                ]
                + [0] * 6
            )
            continue
        i, j = a.col, a.row
        x = s.board[i]
        pos = i / max(len(s.board) - 1, 1)
        dx = 0 if first else i - p.col
        same = not first and dx == 0
        row = not first and j == p.row
        rm = a.kind == "remove"
        undo = rm and same and row and p.kind == "insert"
        top = j == len(x) - 1
        # Incremental change under the public scorer, including complete-row bonus.
        y = x[:j] + (x[j + 1 :] if rm else "-" + x[j:])
        delta = 0.0
        for k in range(j, max(len(x), len(y))):
            old = k < len(x) and x[k] != "-" and x[k] in s.guides[k]
            new = k < len(y) and y[k] != "-" and y[k] in s.guides[k]
            delta += new - old
            delta += bonus * (
                (matches[k] + new - old == len(s.board)) - (matches[k] == len(s.board))
            )
        delta = round(delta, 6)
        X.append(
            [
                pos if first else 0,
                first and pos < 1 / 3,
                first and i == 0,
                first and j == 0,
                first and top,
                pos < 0.5,
                j == 0,
                top,
                j / len(s.guides),
                x.count("-"),
                same,
                abs(dx) == 1,
                dx > 0,
                abs(dx),
                row,
                row and dx > 0,
                not rm and x[j] in s.guides[j],
                not rm and x[j] in s.guides[j + 1],
                rm,
                rm and not first and p.kind == "remove",
                undo,
                undo and s.change < 0,
                undo and s.change == 0,
                undo and s.change > 0,
                rm * (1 - free / max(1, s.budget)),
                rm and met,
            ]
            + [0] * 8
            + [
                delta > 0,
                delta < 0,
                delta == 0,
                max(0, delta),
                max(0, -delta),
                met and delta > 0,
            ]
        )
    return np.asarray(X, dtype=float)
