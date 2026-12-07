"""Build a submission with the baseline solver and (optionally) score it.

Usage:
    python src/run_baseline.py --dataset evaluation        # score locally
    python src/run_baseline.py --dataset test --out submission.json   # for Kaggle

On Kaggle, set ARC_DATA_DIR=/kaggle/input/arc-prize-2026-arc-agi-2 and run with
--dataset test; the produced submission.json is the file you submit.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Make ``src`` importable whether run as a script or from the repo root.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from arc.data import load_dataset
from arc.evaluation import score_submission, validate_submission
from arc.solvers import solve


def build_submission(dataset: str) -> dict:
    tasks = load_dataset(dataset)
    submission = {task_id: solve(task) for task_id, task in tasks.items()}
    return submission, tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the ARC-AGI-2 baseline solver.")
    parser.add_argument("--dataset", default="evaluation",
                        choices=["training", "evaluation", "test"])
    parser.add_argument("--out", default="submission.json",
                        help="Where to write the submission JSON.")
    args = parser.parse_args()

    start = time.time()
    submission, tasks = build_submission(args.dataset)
    elapsed = time.time() - start

    problems = validate_submission(submission, tasks)
    if problems:
        print(f"WARNING: {len(problems)} structural issue(s); first few:")
        for p in problems[:5]:
            print("  -", p)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(submission, f)
    print(f"Wrote {args.out} ({len(submission)} tasks) in {elapsed:.1f}s")

    result = score_submission(submission, tasks)
    if result["total_outputs"]:
        print(
            f"Local score on '{args.dataset}': {result['score']:.3f} "
            f"({result['solved_outputs']}/{result['total_outputs']} test outputs, "
            f"{result['solved_tasks']}/{result['total_tasks']} tasks fully solved)"
        )
    else:
        print(f"No ground truth for '{args.dataset}' (hidden test set) — not scored.")


if __name__ == "__main__":
    main()
