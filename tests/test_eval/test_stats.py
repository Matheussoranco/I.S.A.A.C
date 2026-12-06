"""T04 (#77): statistics behind the S5 and S6 report."""

from __future__ import annotations

import math

import pytest

from isaac.eval.stats import (
    bootstrap_mean_ci,
    paired_differences,
    per_task_rates,
    power_analysis,
    s5_s6_report,
    sign_flip_pvalue,
)


def _outcome(task: str, rep: int, status: str) -> dict:
    return {"task_id": task, "rep": rep, "status": status, "passed": status == "PASS"}


def test_per_task_rates_average_repetitions_and_skip_not_run() -> None:
    rates = per_task_rates(
        [
            _outcome("a", 0, "PASS"),
            _outcome("a", 1, "FAIL"),
            _outcome("a", 2, "PASS"),
            _outcome("b", 0, "NOT_RUN"),
            _outcome("b", 1, "FAIL"),
            _outcome("c", 0, "NOT_RUN"),
        ]
    )
    assert rates == {"a": pytest.approx(2 / 3), "b": 0.0}


def test_bootstrap_ci_is_seeded_and_brackets_the_mean() -> None:
    values = [0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 1.0, 1.0]
    first = bootstrap_mean_ci(values, seed=7)
    assert first == bootstrap_mean_ci(values, seed=7)
    mean, lo, hi = first
    assert mean == pytest.approx(sum(values) / len(values))
    assert lo <= mean <= hi
    assert 0.0 <= lo < hi <= 1.0


def test_bootstrap_ci_of_constant_values_is_a_point() -> None:
    assert bootstrap_mean_ci([1.0] * 10) == (1.0, 1.0, 1.0)


def test_paired_differences_use_only_shared_tasks_in_a_fixed_order() -> None:
    diffs = paired_differences({"a": 1.0, "b": 0.5, "x": 1.0}, {"b": 0.0, "a": 0.5, "y": 0.0})
    assert diffs == {"a": 0.5, "b": 0.5}


def test_sign_flip_exact_p_value() -> None:
    # 10 positive differences: only the all-plus and all-minus flips are as extreme.
    assert sign_flip_pvalue([0.2] * 10) == pytest.approx(2 / 2**10)
    assert sign_flip_pvalue([0.0] * 10) == 1.0


def test_sign_flip_large_n_uses_seeded_monte_carlo() -> None:
    diffs = [0.1, -0.1] * 30
    p = sign_flip_pvalue(diffs, seed=3)
    assert p == sign_flip_pvalue(diffs, seed=3)
    assert p > 0.5


def test_power_analysis_matches_the_normal_approximation() -> None:
    diffs = [0.0, 0.2, -0.2, 0.4, 0.0, 0.2] * 7  # n = 42
    result = power_analysis(diffs)
    sd = result["sd_of_differences"]
    z = 1.959963984540054 + 0.8416212335729143
    assert result["n"] == 42
    assert result["minimum_detectable_effect"] == pytest.approx(z * sd / math.sqrt(42))
    assert result["n_for_10_points"] == math.ceil((z * sd / 0.10) ** 2)


def _report(rates: dict[str, list[str]], **kw) -> dict:
    outcomes = [_outcome(t, i, s) for t, seq in rates.items() for i, s in enumerate(seq)]
    base = {
        "suite_hash": "h",
        "split": "test",
        "repetitions": 3,
        "model": "m",
        "outcomes": outcomes,
    }
    base.update(kw)
    return base


def test_s5_s6_report_shapes_and_pass_flags() -> None:
    isaac = _report({f"t{i}": ["PASS", "PASS", "PASS"] for i in range(20)})
    react = _report({f"t{i}": ["FAIL", "FAIL", "FAIL"] for i in range(20)})
    report = s5_s6_report(isaac, react, seed=1)
    assert report["S5"]["estimate"] == 1.0
    assert report["S5"]["meets_target"] is True
    assert report["S6"]["estimate_points"] == pytest.approx(100.0)
    assert report["S6"]["ci95_points"][0] > 0
    assert report["S6"]["meets_target"] is True
    assert report["S6"]["n_tasks"] == 20


def test_s6_target_needs_ci_above_zero_not_just_the_point_estimate() -> None:
    seqs_i = {f"t{i}": ["PASS"] * 3 if i % 2 else ["FAIL"] * 3 for i in range(10)}
    seqs_r = {f"t{i}": ["PASS"] * 3 if i % 3 == 0 else ["FAIL"] * 3 for i in range(10)}
    report = s5_s6_report(_report(seqs_i), _report(seqs_r), seed=1)
    lo = report["S6"]["ci95_points"][0]
    assert report["S6"]["meets_target"] is (report["S6"]["estimate_points"] >= 10 and lo > 0)


def test_s5_s6_report_refuses_runs_of_different_suites_or_models() -> None:
    a = _report({"t": ["PASS"]})
    with pytest.raises(ValueError, match="suite_hash"):
        s5_s6_report(a, _report({"t": ["PASS"]}, suite_hash="other"))
    with pytest.raises(ValueError, match="model"):
        s5_s6_report(a, _report({"t": ["PASS"]}, model="other"))
    with pytest.raises(ValueError, match="split"):
        s5_s6_report(a, _report({"t": ["PASS"]}, split="dev"))


def test_one_command_recomputes_the_report_from_saved_runs(tmp_path) -> None:
    """``evals/run_s5_s6.py --from-results`` writes the JSON and Markdown report."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    stem = tmp_path / "s5_s6_test"
    isaac = _report({f"t{i}": ["PASS", "PASS", "FAIL"] for i in range(12)})
    react = _report({f"t{i}": ["FAIL", "PASS", "FAIL"] for i in range(12)})
    for name, payload in (("isaac", isaac), ("react", react)):
        payload.update({"quantization": "Q4_K_M", "git_rev": "abc", "hardware": {}})
        stem.with_suffix(f".{name}.json").write_text(json.dumps(payload), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, str(repo / "evals" / "run_s5_s6.py"), "--from-results", str(stem)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    report = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    assert report["S5"]["estimate"] == pytest.approx(2 / 3)
    assert report["S6"]["estimate_points"] == pytest.approx(100 / 3)
    markdown = stem.with_suffix(".md").read_text(encoding="utf-8")
    assert "S6 ISAAC − ReAct" in markdown
    assert "Power:" in markdown
