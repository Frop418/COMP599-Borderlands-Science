"""Play one puzzle offline. Pass --watch to display the board after each edit."""

import argparse, json, sys, math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "agent"))
from player import play, load_puzzle
from core.watch import watch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("puzzle", nargs="?")
parser.add_argument("--seed", type=int, default=599)
parser.add_argument("--watch", action="store_true")
parser.add_argument(
    "--cached",
    action="store_true",
    help="Use saved probabilities instead of live inference",
)
args = parser.parse_args()
if args.seed < 0:
    parser.error("Use a nonnegative seed")
try:
    s, level = load_puzzle(args.puzzle)
    if args.cached:
        result = play(s, level, seed=args.seed)
    else:
        from live import Q8

        q = Q8()
        try:
            result = play(s, level, seed=args.seed, predictor=q)
            print("Live Qwen calls:", q.calls, file=sys.stderr)
        finally:
            q.close()
except (OSError, ValueError, TypeError, KeyError) as exc:
    parser.error(f"Check the puzzle file and compare with agent/core/demo.json. {exc}")
if args.watch:
    watch(s, result)
    print(
        "120-edit cutoff" if result["capped"] else "Submitted",
        "| final score",
        math.ceil(result["score"] - 1e-9),
        "| edits",
        result["moves"],
    )
else:
    print(json.dumps(result, indent=2))
