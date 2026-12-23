"""Seeded puzzle selection, independent agent runs, and offline replay exports."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from functools import lru_cache
import html, json, math, sys, tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "agent"))
from core.board import State, Action
from core.metrics import evaluate
from player import play
from live import Q8

_worker = ThreadPoolExecutor(max_workers=1)


@lru_cache
def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def puzzle(seed):
    if type(seed) is not int or seed < 0:
        raise ValueError("Choose a nonnegative integer seed.")
    cases = read("cases.json")
    i = int(np.random.default_rng(seed).integers(len(cases)))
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


def _run(seed, live):
    i, level, start = puzzle(seed)
    q = Q8() if live else None
    try:
        result = play(start, level, seed=seed, predictor=q)
    finally:
        if q is not None:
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
    folder = Path(tempfile.mkdtemp(prefix=f"seed-{seed}-", dir=out))
    data = dict(
        seed=seed,
        index=i,
        level=level,
        par=start.par,
        budget=start.budget,
        guides=start.guides,
        live=live,
        calls=q.calls if live else 0,
        agent=agent,
    )
    (folder / "moves.json").write_text(
        json.dumps(dict(game=data, transcript=result)), encoding="utf8"
    )
    return folder, data


def launch(seed=599, live=True):
    """Run the policy in a worker. Only the board, level and seed enter play()."""
    i, level, _ = puzzle(seed)
    print(
        f"Puzzle {i+1} of 194  •  Level {level}  •  Seed {seed}  •  "
        + ("Live Qwen 9B" if live else "Cached Qwen")
    )
    return _worker.submit(_run, seed, live)


def export(game, mode="agent"):
    folder, info = game
    if mode not in ["agent", "human", "compare"]:
        raise ValueError(mode)
    data = dict(info, mode=mode)
    if mode != "agent":
        i, level, start = puzzle(info["seed"])
        if i != info["index"]:
            raise ValueError("Wrong puzzle")
        data["human"] = human(i, start)
        if mode == "human":
            del data["agent"]
    page = (
        (ROOT / "replay.html")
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
    display(FileLink(str(path.relative_to(ROOT))))
    width = 1120 if mode == "compare" else 655
    display(
        HTML(
            f'<iframe title="{mode} replay" sandbox="allow-scripts" style="width:100%;max-width:{width}px;height:690px;border:0" srcdoc="{html.escape(path.read_text(encoding="utf8"),quote=True)}"></iframe>'
        )
    )
