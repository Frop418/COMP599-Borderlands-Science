"""Play back a completed transcript from the bottom-up board coordinates."""

import sys, time, math
from .board import Action


def watch(state, result, delay=0.55):
    for i in range(len(result["edits"]) + 1):
        caption = "Starting board"
        if i:
            e = result["edits"][i - 1]
            caption = f"{i:02d}   {e['action']} at column {e['column']}, row {e['row']}"
            state = state.step(Action(e["action"], e["column"] - 1, e["row"] - 1))
        if sys.stdout.isatty():
            print("\033[2J\033[H", end="")
        print(
            f"Level {result['level']}   Score {math.ceil(state.score-1e-9)}   Par {state.par:g}   Free gaps {state.remaining}"
        )
        print(caption)
        for j in reversed(range(len(state.guides))):
            print(
                f"{j + 1:2d}  {''.join(state.guides[j])}  "
                + " ".join(f"{c[j] if j < len(c) else '.':>2}" for c in state.board)
            )
        print(
            "        " + " ".join(f"{k + 1:2d}" for k in range(len(state.board))),
            flush=True,
        )
        if i < len(result["edits"]):
            time.sleep(delay)
    return state.board
