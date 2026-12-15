"""ARC candidate code remains inside the Docker execution boundary."""

from unittest.mock import MagicMock, patch

import numpy as np

from isaac.arc.evaluator import ArcPair, ArcTask
from isaac.arc.refinement import _training_accuracy
from isaac.arc.sandbox_runner import run_candidate
from isaac.core.state import ExecutionResult


def test_candidate_predictions_come_from_sandbox_result() -> None:
    executor = MagicMock()
    executor.execute.return_value = ExecutionResult(
        stdout="ISAAC_ARC_RESULT_fixed:[[ [1] ]]\n",
        stderr="",
        exit_code=0,
        duration_ms=1,
    )
    with (
        patch("isaac.arc.sandbox_runner.secrets.token_hex", return_value="fixed"),
        patch("isaac.arc.sandbox_runner.CodeExecutor", return_value=executor),
    ):
        predictions = run_candidate("def solve(grid): return grid", [np.array([[1]])])
    assert predictions is not None
    assert np.array_equal(predictions[0], np.array([[1]]))
    assert "exec(" in executor.execute.call_args.args[0]
    executor.close.assert_called_once()


def test_candidate_fails_closed_without_sandbox() -> None:
    with patch("isaac.arc.sandbox_runner.CodeExecutor", side_effect=RuntimeError("no Docker")):
        assert run_candidate("def solve(grid): return grid", [np.array([[1]])]) is None


def test_fractional_sandbox_payload_is_rejected_without_casting() -> None:
    executor = MagicMock()
    executor.execute.return_value = ExecutionResult(
        stdout="ISAAC_ARC_RESULT_fixed:[[[1.9]]]",
        stderr="",
        exit_code=0,
        duration_ms=1,
    )
    with (
        patch("isaac.arc.sandbox_runner.secrets.token_hex", return_value="fixed"),
        patch("isaac.arc.sandbox_runner.CodeExecutor", return_value=executor),
    ):
        assert run_candidate("def solve(grid): return grid", [np.array([[1]])]) is None


def test_refinement_validation_uses_sandbox_predictions() -> None:
    pair = ArcPair(input=np.array([[0]]), output=np.array([[1]]))
    task = ArcTask(id="safe", train=[pair], test=[])
    with patch("isaac.arc.sandbox_runner.run_candidate", return_value=[pair.output]) as runner:
        accuracy, failures = _training_accuracy("raise RuntimeError('host exec')", task)
    assert accuracy == 1.0
    assert failures == []
    runner.assert_called_once()


def test_no_host_exec_in_arc_object_synthesis_or_solver() -> None:
    import ast
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent.parent
    for rel in ("src/isaac/arc/object_synthesis.py", "src/isaac/arc/solver.py"):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
        exec_calls = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "exec"
        ]
        assert exec_calls == [], f"{rel} still calls host exec() on lines {exec_calls}"


def test_object_synthesis_and_solver_route_through_docker_sandbox() -> None:
    from isaac.arc.object_synthesis import _validate_rule_code
    from isaac.arc.solver import CandidateProgram, _make_task_result

    pair = ArcPair(input=np.array([[0]]), output=np.array([[1]]))
    task = ArcTask(id="obj-safe", train=[pair], test=[pair])
    host_bomb = "raise AssertionError('must never execute on host')"

    with patch("isaac.arc.sandbox_runner.run_candidate", return_value=[pair.output]) as runner:
        acc = _validate_rule_code(host_bomb, [(pair.input, pair.output)])
        assert acc == 1.0
        runner.assert_called_once()

    candidate = CandidateProgram(
        ops=[{"op": "_custom_python", "code": host_bomb}],
        method="object_synthesis",
    )
    with patch("isaac.arc.sandbox_runner.run_candidate", return_value=[pair.output]) as runner:
        res = _make_task_result(task, candidate, 0.0)
        assert res.correct is True
        runner.assert_called_once()
