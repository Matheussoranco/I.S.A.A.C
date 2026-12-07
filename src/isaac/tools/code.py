"""Code Tool — Wrapper around the existing Synthesis + Sandbox pipeline.

This tool accepts a task description, generates code via the Synthesis
node, and executes it via the Sandbox node.  It is a convenience
wrapper for the LLM-driven code generation → execution loop.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from typing import Any

from isaac.security.approval import Effect
from isaac.tools.base import IsaacTool, ToolResult

logger = logging.getLogger(__name__)


class CodeTool(IsaacTool):
    """Generate and execute code via the Synthesis → Sandbox pipeline."""

    name = "code"
    effect = Effect.READ
    description = (
        "Run Python code and return its stdout/stderr. Provide 'code' to execute "
        "directly, or 'task' to have the model write the code first. Use this for "
        "calculations, data processing, file generation, and verifying logic."
    )
    risk_level = 3
    requires_approval = False
    sandbox_required = True
    parameters = {
        "type": "object",
        "properties": {
            "code": {"type": "string", "description": "Python source to execute directly."},
            "task": {
                "type": "string",
                "description": "Natural-language description; the model writes the code.",
            },
            "timeout": {
                "type": "integer",
                "description": "Execution timeout in seconds (default 30).",
            },
        },
    }

    async def execute(self, **kwargs: Any) -> ToolResult:
        """Generate code and run it in the sandbox.

        Parameters
        ----------
        task:
            A natural-language description of what code to write.
        code:
            Direct Python code to execute (skips generation).
        timeout:
            Execution timeout in seconds (default 30).
        """
        code: str = kwargs.get("code", "")
        task: str = kwargs.get("task", "")
        try:
            timeout = int(kwargs.get("timeout", 30))
        except (TypeError, ValueError, OverflowError):
            return ToolResult(success=False, error="Invalid timeout: expected seconds as int.")

        # If code is provided directly, skip generation
        if not code and not task:
            return ToolResult(
                success=False,
                error="Provide either 'code' (direct Python) or 'task' (description for LLM).",
            )

        if not code:
            gen_result = await self._generate(task)
            if not gen_result.success:
                return gen_result
            code = gen_result.output or ""

        return await self._execute_code(code, timeout)

    async def _generate(self, task: str) -> ToolResult:
        """Use the LLM to generate Python code for the task."""
        try:
            from isaac.llm.router import TaskComplexity, get_router

            router = get_router()
            llm = router.route(TaskComplexity.MODERATE)

            from langchain_core.messages import HumanMessage, SystemMessage

            messages = [
                SystemMessage(
                    content=(
                        "You are a Python code generator. Given a task, output ONLY "
                        "valid Python code. No markdown fences, no explanations — "
                        "just the code that should be executed."
                    )
                ),
                HumanMessage(content=f"Task: {task}"),
            ]
            response = await asyncio.to_thread(llm.invoke, messages)
            from isaac.agents.agent_loop import _content_text

            code_text = _content_text(response)

            # Strip markdown fences if LLM included them
            if code_text.startswith("```"):
                lines = code_text.split("\n")
                lines = [ln for ln in lines if not ln.strip().startswith("```")]
                code_text = "\n".join(lines)

            return ToolResult(success=True, output=code_text)
        except Exception as exc:
            logger.error("Code generation failed: %s", exc)
            return ToolResult(success=False, error=f"Code generation failed: {exc}")

    async def _execute_code(self, code: str, timeout: int) -> ToolResult:
        """Run generated code in the sandbox."""
        try:
            from isaac.sandbox.executor import CodeExecutor
            from isaac.sandbox.security import default_policy

            policy = replace(default_policy(), timeout_seconds=max(1, min(timeout, 600)))

            def _run() -> Any:
                executor = CodeExecutor(policy=policy)
                try:
                    return executor.execute(code)
                finally:
                    executor.close()

            result = await asyncio.to_thread(_run)
            return ToolResult(
                success=result.exit_code == 0,
                output=result.stdout,
                error=result.stderr if result.exit_code != 0 else "",
            )
        except Exception as exc:
            logger.error("Code execution failed: %s", exc)
            return ToolResult(success=False, error=str(exc))
