"""Reproduce the paper's statistics from recorded human edits and fresh simulations."""

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
import player
import core.policy as policy
from core.metrics import evaluate
from core.board import Action, State, END


def write(folder, name, header, rows):
    with (folder / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def training_rates(folder):
    """Table 2 sufficient counts from the original 80,317 training games."""
    games = 80317
    # Reversal denominators count moves with a following edit, by score sign.
    counts = [
        ("First move in left third", 63813, games),
        ("First move in bottom row", 31891, games),
        ("Same column", 651798, 651798 + 511050 + 581563),
        ("Reverse loss", 176270, 176270 + 89700 + 84310),
        ("Reverse gain", 122832, 122832 + 84087 + 874407),
        ("Submit at first par", 21762, games),
    ]
    write(
        folder,
        "table2.csv",
        ["Measure", "Count", "Eligible", "Percent"],
        [(label, num, den, 100 * num / den) for label, num, den in counts],
    )


def summarize(start, actions, capped, expected=None):
    """Score a trajectory. Only consecutive edits can form a reversal."""
    boards = [start.board]
    scores = [start.score]
    state = start
    for action in actions:
        state = state.step(action)
        boards.append(state.board)
        scores.append(state.score)
    if expected is not None and scores != expected:
        raise ValueError("Human score path disagrees with the recording")
    m = evaluate(scores, start.par)
    age = m["persistence_moves"]
    pairs = len(actions) - 1
    distance = np.abs(np.diff([a.col for a in actions]))
    # The row bonus makes raw scores multiples of 1/20.
    changes = np.diff(np.rint(np.array(scores) * 20))[:-1]
    undo = np.asarray([a == b for a, b in zip(boards, boards[2:])])
    first = m["first_par"]
    at_par = np.nan
    if first is not None:
        points = np.ceil(np.asarray(scores) - 1e-9)
        at_par = 100 * (points[first] - points[0]) / (start.par - points[0])
    return [
        m["achievement_pct"],
        m["efficiency"],
        age,
        at_par,
        capped,
        3 * actions[0].col < len(start.board),
        actions[0].row == 0,
        pairs,
        (distance == 0).sum(),
        (distance == 1).sum(),
        *[
            value
            for mask in (changes < 0, changes == 0, changes > 0)
            for value in (mask.sum(), (mask & undo).sum())
        ],
    ]


def simulate(model, start, level, i, rep, predictor, run_id=0):
    # Independent goal and move streams follow the original experiment.
    offset = i + rep * 10000 + run_id * 30000
    goal = model.goals(start, level, [], rng=np.random.default_rng(379100 + offset))[0]
    agent = player.Agent(
        start,
        difficulty=level,
        profile=model.probabilities([]),
        seed=839105 + offset,
        goal=goal,
        predictor=predictor,
    )
    actions = []
    for _ in range(120):
        move = agent.sample()
        state = agent.advance(move)
        if move == END:
            break
        actions.append(move)
    return summarize(start, actions, not state.ended)


def collect(predictor, run_id=0, n_puzzles=194):
    cases = json.loads((ROOT / "data" / "cases.json").read_text())
    edits = json.loads((ROOT / "data" / "human_edits.json").read_text())
    if len(cases) != 194 or len(edits) != len(cases):
        raise ValueError("Expected 194 paired cases and recordings. Restore both data files.")
    if n_puzzles not in (5, 194):
        raise ValueError("Choose 5 for verification or 194 for the full study.")
    # Preserve the original puzzle indices and seeds, even for the short run.
    cases, edits = cases[:n_puzzles], edits[:n_puzzles]
    model = player.Model()
    human, agent = [], []
    for i, (case, recording) in enumerate(zip(cases, edits, strict=True)):
        start = State.start(case["board"], case["guides"], case["par"], case["budget"])
        actions = [
            Action("insert" if op else "remove", col, row) for col, row, op in recording
        ]
        human.append([summarize(start, actions, False, case["human"])])
        agent.append(
            [
                simulate(model, start, case["level"], i, j, predictor, run_id)
                for j in range(3)
            ]
        )
        if (i + 1) % 5 == 0 or i == 0 or i + 1 == len(cases):
            print(f"{i+1}/{len(cases)} puzzles", flush=True)
    return np.asarray(human, float), np.asarray(agent, float)


LABELS = [
    "Achievement (%)",
    "Efficiency",
    "Persistence",
    "Left opening (%)",
    "Bottom opening (%)",
    "Same column (%)",
    "Adjacent column (%)",
    "Reverse loss (%)",
    "Reverse neutral (%)",
    "Reverse gain (%)",
    "Loss minus gain reversal contrast (pp)",
    "Stop at par (%)",
    "1–4 extra edits (%)",
    "5–9 extra edits (%)",
    "10–14 extra edits (%)",
    "15+ extra edits (%)",
    "30+ extra edits (%)",
]


def outcomes(x):
    # Last three dimensions are puzzle, replicate, measure. Pool transitions by count.
    totals = x.sum(axis=(-3, -2))
    means = np.nanmean(x[..., :3], axis=(-3, -2))
    openings = 100 * x[..., 5:7].mean(axis=(-3, -2))
    same, adjacent = [100 * totals[..., k] / totals[..., 7] for k in (8, 9)]
    loss, neutral, gain = [
        100 * totals[..., k + 1] / totals[..., k] for k in (10, 12, 14)
    ]
    age = x[..., 2]
    eligible = np.isfinite(age).sum(axis=(-2, -1))
    bins = [
        100 * ((age >= a) & (age < b)).sum(axis=(-2, -1)) / eligible
        for a, b in [(0, 1), (1, 5), (5, 10), (10, 15), (15, np.inf), (30, np.inf)]
    ]
    rates = np.stack([same, adjacent, loss, neutral, gain, loss - gain, *bins], axis=-1)
    return np.concatenate([means, openings, rates], axis=-1)


def complete_stats(x):
    first = x[..., 3]
    final = x[..., 0]
    return np.stack([first, final - first, final, x[..., 2]], axis=-1).mean(
        axis=(-3, -2)
    )


def compare(folder, name, labels, h, a, stat):
    # Resample puzzles, retaining all three agent runs with their human game.
    rng = np.random.default_rng(599)
    draws = []
    for _ in range(100):
        idx = rng.integers(len(h), size=(50, len(h)))
        draws.append(stat(a[idx]) - stat(h[idx]))
    lo, hi = np.percentile(np.concatenate(draws), [2.5, 97.5], axis=0)
    human, agent = stat(h), stat(a)
    rows = list(zip(labels, human, agent, agent - human, lo, hi, strict=True))
    write(
        folder,
        name,
        ["Measure", "Human", "Agent", "Agent minus human", "Lower 95%", "Upper 95%"],
        rows,
    )
    print("Measure | Human | Agent | Difference [95% CI]")
    for label, u, v, d, l, r in rows:
        print(f"{label} | {u:.3f} | {v:.3f} | {d:.3f} [{l:.3f}, {r:.3f}]")
    return agent - human


def report(folder, h, a):
    training_rates(folder)
    compare(folder, "results.csv", LABELS, h, a, outcomes)
    rows = []
    for j in range(3):
        for label, x in [("Human", h), ("Agent", a)]:
            values = x[..., j]
            values = values[np.isfinite(values)]
            rows.append(
                [
                    LABELS[j],
                    label,
                    len(values),
                    *np.percentile(values, [10, 25, 50, 75, 90]),
                ]
            )
    write(
        folder,
        "distributions.csv",
        ["Measure", "Group", "N", "P10", "P25", "Median", "P75", "P90"],
        rows,
    )
    capped = a[..., 4].astype(bool)
    hit = np.isfinite(a[..., 2])
    complete = (~capped & hit).all(axis=1)
    delta = compare(
        folder,
        "postpar.csv",
        [
            "Achievement at first crossing",
            "Net change after par",
            "Final achievement",
            "Persistence",
        ],
        h[complete],
        a[complete],
        complete_stats,
    )
    counts = {
        "Puzzles": len(h),
        "Simulations": capped.size,
        "Submitted": int((~capped).sum()),
        "Capped after reaching par": int((capped & hit).sum()),
        "Capped without reaching par": int((capped & ~hit).sum()),
        "Complete puzzles": int(complete.sum()),
        "Share of achievement gap after par (%)": (
            100 * delta[1] / delta[2] if delta[2] else None
        ),
    }
    write(folder, "summary.csv", ["Measure", "Value"], counts.items())
    print(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id",
        type=int,
        default=0,
        help="Seed block for simulation (0 reproduces the paper)",
    )
    parser.add_argument(
        "--n-puzzles", type=int, choices=(5, 194), default=194,
        help="Use the first 5 puzzles for verification or all 194 for the study.",
    )
    args = parser.parse_args()
    if args.n_puzzles == 5:
        print("Quick check only · 5 puzzles · 15 simulations", flush=True)
    if args.run_id < 0:
        parser.error("--run-id must be nonnegative")
    try:
        from numba import njit
    except ImportError:
        print("Running without Numba. This may take longer.", flush=True)
    else:
        policy.run = njit(policy.run)
    from live import Q8, resolve_server
    from setup_model import install

    resolve_server()
    install()
    server = Q8()
    try:
        h, a = collect(server, args.run_id, args.n_puzzles)
    finally:
        print("Live Qwen calls", server.calls)
        server.close()
    (ROOT / "outputs").mkdir(exist_ok=True)
    label = "quick-5" if args.n_puzzles == 5 else "paper"
    folder = Path(
        tempfile.mkdtemp(prefix=f"{label}-{args.run_id}-", dir=ROOT / "outputs")
    )
    report(folder, h, a)
    print("Results saved in", folder)


if __name__ == "__main__":
    main()
