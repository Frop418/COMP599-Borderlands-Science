"""Recorded puzzle selection, independent agent runs, and offline replay exports."""

from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path
from time import monotonic
import os, html, json, math, sys, tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
from core.board import State, Action
from core.metrics import evaluate
from player import play
from live import Q8, verify

_worker = ThreadPoolExecutor(max_workers=1)


def read(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf8"))


def puzzle(puzzle_id):
    """Select a recorded puzzle by its one-based number in the notebook."""
    cases = read("cases.json")
    if type(puzzle_id) is not int or not 1 <= puzzle_id <= len(cases):
        raise ValueError(f"Choose an integer puzzle number from 1 to {len(cases)}.")
    i = puzzle_id - 1
    c = cases[i]
    state = State.start(c["board"], c["guides"], c["par"], c["budget"])
    return i, c["level"], state


def _track(start, moves, scores, capped=False):
    frames = []
    s = start
    for n, action in enumerate([None, *moves]):
        if action:
            s = s.step(action)
        if s.score != scores[n]:
            raise ValueError(f"Replay score mismatch at edit {n}")
        frames.append(
            dict(
                board=s.board,
                score=math.ceil(s.score - 1e-9),
                free=s.remaining,
                edit=None if not action else [action.kind, action.col, action.row],
            )
        )
    if len(frames) != len(scores):
        raise ValueError("Wrong number of frames")
    return dict(frames=frames, capped=capped, metrics=evaluate(scores, s.par))


def human(i, start):
    actions = [
        Action("insert" if op else "remove", c, r)
        for c, r, op in read("human_edits.json")[i]
    ]
    return _track(start, actions, read("cases.json")[i]["human"])


def _run(puzzle_id, seed):
    i, level, start = puzzle(puzzle_id)
    q = Q8()
    try:
        result = play(start, level, seed=seed, predictor=q)
    finally:
        q.close()
    actions = [
        Action(e["action"], e["column"] - 1, e["row"] - 1) for e in result["edits"]
    ]
    agent = _track(
        start,
        actions,
        [start.score] + [e["score"] for e in result["edits"]],
        result["capped"],
    )
    if list(agent["frames"][-1]["board"]) != list(result["final_board"]):
        raise ValueError("Final board mismatch")
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix=f"puzzle-{puzzle_id}-seed-{seed}-", dir=out))
    data = dict(
        seed=seed,
        index=i,
        level=level,
        par=start.par,
        budget=start.budget,
        guides=start.guides,
        calls=q.calls,
        agent=agent,
    )
    (folder / "moves.json").write_text(
        json.dumps(dict(game=data, transcript=result)), encoding="utf8"
    )
    return folder, data


def launch(seed=599, *, puzzle_id=189):
    """Run the policy in a worker. Only the board, level and seed enter play()."""
    if type(seed) is not int or seed < 0:
        raise ValueError("Choose a nonnegative integer seed.")
    i, level, _ = puzzle(puzzle_id)
    print(f"Puzzle {i+1} of 194  •  Level {level}  •  Agent seed {seed}  •  Live Qwen 9B")
    return _worker.submit(_run, puzzle_id, seed)


def export(game, mode="agent"):
    folder, info = game
    if mode not in ["agent", "human", "compare"]:
        raise ValueError(mode)
    data = dict(info, mode=mode)
    if mode != "agent":
        i, level, start = puzzle(info["index"] + 1)
        if (tuple(info["agent"]["frames"][0]["board"]) != tuple(start.board)
                or info["par"] != start.par or info["budget"] != start.budget
                or list(map(tuple, info["guides"])) != list(map(tuple, start.guides))):
            raise ValueError("Wrong puzzle")
        data["human"] = human(i, start)
        if mode == "human":
            del data["agent"]
    page = (
        (ROOT / "scripts" / "replay.html")
        .read_text(encoding="utf8")
        .replace("__DATA__", json.dumps(data).replace("<", "\\u003c"))
    )
    path = folder / (mode + ".html")
    path.write_text(page, encoding="utf8")
    return path


def show(game, mode="agent"):
    from IPython.display import display, HTML, FileLink

    path = export(game, mode)
    print("Standalone replay saved in", path.parent.name)
    display(FileLink(os.path.relpath(path)))
    width = 1120 if mode == "compare" else 655
    return display(
        HTML(
            f'<iframe title="{mode} replay" sandbox="allow-scripts" style="width:100%;max-width:{width}px;height:690px;border:0" srcdoc="{html.escape(path.read_text(encoding="utf8"),quote=True)}"></iframe>'
        ),
        display_id=True,
    )


class ReplaySession:
    """Keep notebook panels tied to one completed simulation in this kernel."""

    def __init__(self):
        self.game = None
        self.panels = {}

    def reset(self):
        from IPython.display import Markdown

        self.game = None
        for panel in self.panels.values():
            if panel is not None:
                panel.update(Markdown("Selection changed. Rerun this cell to refresh the replay."))
        self.panels.clear()

    def select(self, puzzle_id, seed):
        self.reset()
        if type(seed) is not int or seed < 0:
            raise ValueError("Choose a nonnegative integer seed.")
        _, level, start = puzzle(puzzle_id)
        print(f"Puzzle {puzzle_id} · Level {level} · {len(start.board)} columns · "
              f"Par {start.par:g} · {start.budget} gaps · Agent seed {seed}")

    def run_agent(self, puzzle_id, seed):
        from IPython.display import Markdown, display

        self.reset()
        print("Checking the trained model…", flush=True)
        verify()
        started = monotonic()
        job = launch(seed=seed, puzzle_id=puzzle_id)
        status = display(Markdown("Starting live Qwen…"), display_id=True)
        while not job.done():
            wait([job], timeout=2)
            if status is not None and not job.done():
                status.update(Markdown(f"Running live Qwen · {monotonic() - started:.0f} s elapsed"))
        self.game = job.result()
        info = self.game[1]
        message = (f"{info['calls']} live Qwen calls · "
                   f"{len(info['agent']['frames']) - 1} edits · {monotonic() - started:.1f} s")
        if status is not None:
            status.update(Markdown(message))
        else:
            print(message)
        self.panels["agent"] = show(self.game, "agent")

    def view(self, mode, puzzle_id, seed):
        if mode not in ("human", "compare"):
            raise ValueError("Choose human or compare.")
        if self.game is None:
            raise RuntimeError("Run the agent in Section 3 first.")
        info = self.game[1]
        if (info["index"] + 1, info["seed"]) != (puzzle_id, seed):
            raise RuntimeError("Selection changed. Run Sections 2 and 3 again.")
        self.panels[mode] = show(self.game, mode)
        if mode == "compare":
            print("Verified identical starting tiles, guides, par and gap budget.")
