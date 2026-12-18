
from __future__ import annotations

import argparse
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

SOURCE = REPO / "evals" / "results" / "skill_gate.json"
DEFAULT_OUT = REPO / "evals" / "results" / "skill_gate_t05.json"

CURATED: dict[str, list[dict]] = {
    "count_words": [
        {"args": {"source": "one two  three\nfour"}, "expected": 4},
        {
            "args": {"source": "report.txt", "from_file": True},
            "files": {"report.txt": "a b c"},
            "expected": 3,
        },
    ],
    "sum_csv_column": [
        {
            "args": {"file_path": "sales.csv", "column_name": "amount"},
            "files": {"sales.csv": "item,amount\na,1.5\nb,2\n"},
            "expected": 3.5,
        }
    ],
    "rotate_grid": [
        {"args": {"grid": [[1, 2], [3, 4]]}, "expected": [[3, 1], [4, 2]]},
        {"args": {"grid": [[1, 2, 3], [4, 5, 6]]}, "expected": [[4, 1], [5, 2], [6, 3]]},
    ],
    "dedupe_lines": [
        {
            "args": {"source": "log.txt"},
            "files": {"log.txt": "b\na\nb\nc\na\n"},
            "expected": ["b", "a", "c"],
        }
    ],
    "fizzbuzz": [
        {
            "args": {"start": 1, "end": 15},
            "expected": [
                "1",
                "2",
                "Fizz",
                "4",
                "Buzz",
                "Fizz",
                "7",
                "8",
                "Fizz",
                "Buzz",
                "11",
                "Fizz",
                "13",
                "14",
                "FizzBuzz",
            ],
        }
    ],
    "parse_iso_dates": [
        {"function": "iso_date_weekday", "args": {"date": "2026-01-02"}, "expected": 4},
        {"function": "iso_date_weekday", "args": {"date": "2026-01-05"}, "expected": 0},
    ],
    "flatten_json": [
        {
            "args": {"data": {"a": {"b": 1, "c": {"d": 2}}, "e": 3}},
            "expected": {"a.b": 1, "a.c.d": 2, "e": 3},
        }
    ],
    "top_n_frequent": [
        {
            "args": {"file_path": "book.txt", "n": 2},
            "files": {"book.txt": "The cat the dog THE cat bird"},
            "expected": [["the", 3], ["cat", 2]],
        }
    ],
    "rename_by_extension": [
        {
            "args": {"directory": "."},
            "files": {"a.txt": "alpha", "b.csv": "keep"},
            "expected_files": {"a.md": "alpha", "b.csv": "keep"},
            "absent_files": ["a.txt"],
        }
    ],
    "http_status_check": [],
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument(
        "--host",
        action="store_true",
        help="run the verifier on the host instead of Docker (development only)",
    )
    args = ap.parse_args()

    from isaac.core.state import SkillCandidate
    from isaac.memory.skill_library import SkillLibrary
    from isaac.memory.skill_verification import SkillVerifier, _docker_available

    if not args.host and not _docker_available():
        print("Docker is not available. Re-run with --host to use the dev fallback.")
        return 2
    verifier = SkillVerifier(timeout=30, require_sandbox=not args.host)

    old = json.loads(SOURCE.read_text(encoding="utf-8"))
    records = []
    with tempfile.TemporaryDirectory(prefix="isaac-t05-", ignore_cleanup_errors=True) as tmp:
        lib = SkillLibrary(Path(tmp))
        lib._ensure_collection = lambda: None  # type: ignore[method-assign]
        for item in old["candidates"]:
            name = item["name"]
            tests = CURATED.get(name, [])
            outcome = lib.commit(
                SkillCandidate(
                    name=name,
                    code=item["code"],
                    task_context=name,
                    success_count=1,
                    behavior_tests=tests,
                ),
                verifier=verifier,
            )
            new_status = (lib.get_metadata(name) or {}).get("status", "rejected")
            records.append(
                {
                    "name": name,
                    "before": {"promoted": item["promoted"], "evidence": item["evidence"]},
                    "after": {
                        "status": new_status if outcome.promoted else "rejected",
                        "evidence": outcome.evidence,
                        "reason": outcome.reason,
                    },
                    "independent_tests": len(tests),
                }
            )
            print(
                f"  {name:22s} {item['evidence']:9s} -> {records[-1]['after']['status']:9s} "
                f"{outcome.reason[:90]}"
            )
        stats = lib.promotion_stats()

    payload = {
        "ticket": "T05 #78",
        "source": str(SOURCE.relative_to(REPO)),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "verifier": "host (dev fallback, --host)" if args.host else "docker sandbox",
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "before": old["stats"],
        "after": stats,
        "candidates": records,
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"before": old["stats"]["promoted"], "after_stable": stats["promoted"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
