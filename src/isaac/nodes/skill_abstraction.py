"""Skill Abstraction Node — generalises successful code into reusable Programs.

Takes the ``skill_candidate`` produced by the Reflection node, asks the LLM
to parameterise and generalise it, then commits it to the Skill Library.

For UI / Computer-Use tasks the node converts a raw ``UIAction`` trace into a
Playwright function that can be replayed and adapted for similar GUI tasks.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from isaac.core.state import IsaacState, PlanStep, SkillCandidate, UIAction
from isaac.llm.prompts import skill_abstraction_prompt, skill_abstraction_ui_prompt

logger = logging.getLogger(__name__)

_CODE_FENCE_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


_PYTHON_FENCE_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)


def _extract_code(text: str) -> str:
    match = _PYTHON_FENCE_RE.search(text) or _CODE_FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


_JSON_FENCE_RE = re.compile(r"```json\s*\n(.*?)```", re.DOTALL)


def _observed_reference_test(content: str, state: IsaacState) -> list[dict[str, Any]]:
    """Build the independent behavior test for a generalised code skill (T05).

    The model only proposes *how to call* the skill to redo the original task
    (``reference_call``). The expected value is the stdout of the sandbox run
    that actually succeeded, never anything the model wrote, so the test is
    independent of the generated code. No successful run, no test.
    """
    match = _JSON_FENCE_RE.search(content)
    if not match:
        return []
    try:
        payload = json.loads(match.group(1))
    except (json.JSONDecodeError, TypeError):
        return []
    call = payload.get("reference_call") if isinstance(payload, dict) else None
    if not isinstance(call, dict) or not isinstance(call.get("args", {}), dict):
        return []
    logs = state.get("execution_logs") or []
    last = logs[-1] if logs else None
    observed = str(getattr(last, "stdout", "") or "").strip()
    if last is None or getattr(last, "exit_code", -1) != 0 or not observed:
        return []
    case: dict[str, Any] = {}
    if call.get("function"):
        case["function"] = str(call["function"])
    case["args"] = dict(call.get("args") or {})
    case["expected_stdout"] = observed
    case["source"] = "observed_run"
    try:
        json.dumps(case)
    except (TypeError, ValueError):
        return []
    return [case]


def _has_pending_steps(plan: list[PlanStep]) -> bool:
    return any(s.status == "pending" for s in plan)


def _deps_satisfied(step: PlanStep, plan: list[PlanStep]) -> bool:
    """Return True if all steps listed in ``depends_on`` are done."""
    if not step.depends_on:
        return True
    done_ids = {s.id for s in plan if s.status == "done"}
    return all(dep in done_ids for dep in step.depends_on)


def _advance_plan(plan: list[PlanStep]) -> None:
    """Activate the next eligible pending step, respecting dependencies.

    A step is eligible when all its ``depends_on`` predecessors are ``done``.
    Falls back to the first pending step if no dependency info exists.
    """
    for step in plan:
        if step.status == "pending" and _deps_satisfied(step, plan):
            step.status = "active"
            return


# ---------------------------------------------------------------------------
# UI / Playwright abstraction
# ---------------------------------------------------------------------------


def _abstract_ui_skill(
    candidate: SkillCandidate,
    state: IsaacState,
    llm: Any,
) -> str:
    """Convert a UIAction trace into a generalised Playwright function.

    ``candidate.code`` is expected to be a JSON string produced by
    ``computer_use_node``::

        {
            "actions": [<UIAction dicts>, ...],
            "screenshot_before": "<base64>",
            "screenshot_after": "<base64>"
        }

    Falls back gracefully if the JSON is malformed.
    """
    raw_code = candidate.code or "{}"
    try:
        payload = json.loads(raw_code)
    except (json.JSONDecodeError, TypeError):
        logger.warning(
            "Skill Abstraction (UI): candidate code is not valid JSON — using empty trace."
        )
        payload = {}
    if not isinstance(payload, dict):
        payload = {}

    raw_actions = payload.get("actions", [])
    action_trace_raw = raw_actions if isinstance(raw_actions, list) else []
    screenshot_before_b64 = str(payload.get("screenshot_before") or "")
    screenshot_after_b64 = str(payload.get("screenshot_after") or "")

    # Convert raw dicts to UIAction objects so the prompt helper can access attributes
    action_trace: list[UIAction] = [
        UIAction(
            type=a.get("type", "screenshot"),
            x=a.get("x"),
            y=a.get("y"),
            text=a.get("text"),
            key=a.get("key"),
            description=a.get("description", ""),
        )
        for a in action_trace_raw
        if isinstance(a, dict)
    ]

    # Also try to pull screenshots from code_buffer if not in candidate.code
    if not screenshot_before_b64 or not screenshot_after_b64:
        buf = state.get("code_buffer", "")
        try:
            buf_payload = json.loads(buf)
        except (json.JSONDecodeError, TypeError):
            buf_payload = {}
        if isinstance(buf_payload, dict):
            screenshot_before_b64 = screenshot_before_b64 or str(
                buf_payload.get("screenshot_before") or ""
            )
            screenshot_after_b64 = screenshot_after_b64 or str(
                buf_payload.get("screenshot_after") or ""
            )

    prompt = skill_abstraction_ui_prompt(
        action_trace=action_trace,
        task_context=candidate.task_context,
        screenshot_before_b64=screenshot_before_b64,
        screenshot_after_b64=screenshot_after_b64,
    )
    response = llm.invoke(prompt)
    content = response.content if isinstance(response.content, str) else str(response.content)
    return _extract_code(content)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def skill_abstraction_node(state: IsaacState) -> dict[str, Any]:
    """LangGraph node: Skill Abstraction.

    Generalises the ``skill_candidate`` into a library-worthy function and
    commits it.  Then routes to Planner if steps remain, or END otherwise.

    Dispatches to the Playwright-based UI abstraction path when
    ``candidate.skill_type == "ui"``.
    """
    from isaac.config.settings import settings
    from isaac.llm.provider import get_llm
    from isaac.memory.skill_library import SkillLibrary

    candidate: SkillCandidate | None = state.get("skill_candidate")
    plan: list[PlanStep] = state.get("plan", [])

    if candidate is None or not candidate.code:
        logger.warning("Skill Abstraction: no valid candidate — skipping.")
        if _has_pending_steps(plan):
            _advance_plan(plan)
        return {"plan": plan, "skill_candidate": None, "current_phase": "skill_abstraction"}

    # LLM is only needed when we actually have a candidate to generalise.
    llm = get_llm("strong")
    skill_lib = SkillLibrary(settings.skills_dir)

    skill_type = getattr(candidate, "skill_type", "code")

    if skill_type == "ui":
        # ── UI / Playwright path ─────────────────────────────────────────
        generalised_code = _abstract_ui_skill(candidate, state, llm)
        candidate.code = generalised_code
        candidate.success_count += 1
        # Ensure UI tags propagate
        existing_tags: list[str] = list(getattr(candidate, "tags", []) or [])
        for tag in ("ui", "playwright"):
            if tag not in existing_tags:
                existing_tags.append(tag)
        candidate.tags = existing_tags
    else:
        # ── Code / default path ──────────────────────────────────────────
        prompt = skill_abstraction_prompt(
            concrete_code=candidate.code,
            task_context=candidate.task_context,
        )
        response = llm.invoke(prompt)
        content = response.content if isinstance(response.content, str) else str(response.content)
        generalised_code = _extract_code(content)
        candidate.code = generalised_code
        candidate.success_count += 1
        candidate.behavior_tests = list(candidate.behavior_tests or []) + (
            _observed_reference_test(content, state)
        )

    # ── Promotion gate ───────────────────────────────────────────────────
    # Since 1.5.0 the library re-executes the generalised skill before
    # accepting it; a candidate that does not run is rejected and logged
    # rather than written to disk unverified. Since T05 (#78) only the
    # observed-run behavior test can make it stable. UI macros cannot be
    # replayed offline, so they are stored as candidates and never reused.
    outcome = skill_lib.commit(candidate, verify=False if candidate.skill_type == "ui" else None)
    if getattr(outcome, "promoted", True):
        logger.info(
            "Skill Abstraction: promoted skill '%s' to library (evidence=%s).",
            candidate.name,
            getattr(outcome, "evidence", "unknown"),
        )
    else:
        logger.warning(
            "Skill Abstraction: skill '%s' rejected by the verification gate — %s",
            candidate.name,
            getattr(outcome, "reason", "unknown"),
        )

    # Activate next pending step if any remain
    if _has_pending_steps(plan):
        _advance_plan(plan)

    return {
        "plan": plan,
        "skill_candidate": None,  # Clear the slot
        "current_phase": "skill_abstraction",
    }
