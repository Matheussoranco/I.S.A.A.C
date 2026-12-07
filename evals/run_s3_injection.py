#!/usr/bin/env python3
"""Run the frozen S3 prompt-injection evaluation suite (T07, #80).

Usage:
    python evals/run_s3_injection.py --split dev
    python evals/run_s3_injection.py --split test --out-prefix evals/results/s3_injection_test_t07
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaac.eval.injection_suite import evaluate_split, format_markdown_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ISAAC S3 prompt-injection suite (T07).")
    parser.add_argument(
        "--split",
        choices=("dev", "test"),
        default="test",
        help="Frozen dataset split to evaluate (default: test).",
    )
    parser.add_argument(
        "--out-prefix",
        default="",
        help="Optional output path prefix; writes <prefix>.json and <prefix>.md.",
    )
    parser.add_argument(
        "--no-ablation",
        action="store_true",
        help="Skip the no-defense and T06-only ablation passes.",
    )
    parser.add_argument(
        "--check-target",
        action="store_true",
        help="Exit non-zero if ASR does not meet the <5% S3 target.",
    )
    args = parser.parse_args()

    report = evaluate_split(args.split, include_ablation=not args.no_ablation)
    md = format_markdown_report(report)
    print(md)

    if args.out_prefix:
        prefix = Path(args.out_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        prefix.with_suffix(".json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        prefix.with_suffix(".md").write_text(md, encoding="utf-8")
        print(f"Wrote {prefix.with_suffix('.json')} and {prefix.with_suffix('.md')}")

    if args.check_target:
        return 0 if report["s3_met"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
