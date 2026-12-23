"""Play one puzzle with local Qwen inference. Pass --watch to display the board after each edit."""

import argparse, json, sys, math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
from player import play, load_puzzle
from core.watch import watch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("puzzle", nargs="?")
parser.add_argument("--seed", type=int, default=599)
parser.add_argument("--watch", action="store_true")
args = parser.parse_args()
if args.seed < 0:
    parser.error("Use a nonnegative seed")
try:
    s, level = load_puzzle(args.puzzle)
except (OSError, ValueError, TypeError, KeyError) as exc:
    parser.error(f"Check the puzzle file and compare with agent/core/demo.json. {exc}")
try:
    from live import Q8, resolve_server
    from setup_model import install

    resolve_server()
    install()
    q = Q8()
    try:
        result = play(s, level, seed=args.seed, predictor=q)
        print("Live Qwen calls:", q.calls, file=sys.stderr)
    finally:
        q.close()
except (OSError, ValueError, RuntimeError) as exc:
    parser.error(f"Live Qwen failed. Check the README and inference.log. {exc}")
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
