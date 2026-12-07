"""ComputerUse Node — screenshot → vision LLM → UIAction execution loop.

This node drives the virtual-desktop automation cycle:

1. Acquire a screenshot from the UI sandbox container.
2. Ask the vision LLM whether the active ``PlanStep`` is complete.
3. If not complete, execute the suggested ``UIAction`` via ``UIExecutor``.
4. Record the ``UIActionResult`` (before/after screenshots).
5. Repeat until the LLM declares success OR ``max_ui_cycles`` is reached.

The container lifecycle is managed externally via the ``_UI_EXECUTOR``
module-level singleton (started lazily, kept alive across cycles, torn down
by the ``build_and_run`` REPL on exit).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import UTC
from typing import Any

from isaac.core.state import (
    GUIState,
    IsaacState,
    PlanStep,
    UIAction,
    UIActionResult,
    WorldModel,
)
from isaac.llm.prompts import computer_use_prompt

logger = logging.getLogger(__name__)

# Module-level UI executor singleton (lazy init)
_ui_executor: Any = None


def get_ui_executor() -> Any:
    """Return the module-level ``UIExecutor``, starting it if needed."""
    global _ui_executor
    if _ui_executor is None:
        from isaac.sandbox.ui_executor import UIExecutor

        _ui_executor = UIExecutor()
        _ui_executor.start()
        logger.info("ComputerUse: UIExecutor started.")
    return _ui_executor


def shutdown_ui_executor() -> None:
    """Public hook — call from REPL teardown to stop the UI container."""
    global _ui_executor
    if _ui_executor is not None:
        _ui_executor.stop()
        _ui_executor = None
        logger.info("ComputerUse: UIExecutor stopped.")


def _get_active_step(plan: list[PlanStep]) -> PlanStep | None:
    for step in plan:
        if step.status == "active":
            return step
    return None


def _parse_llm_decision(content: str) -> dict[str, Any]:
    """Parse the vision LLM's done/action JSON response."""
    try:
        cleaned = content.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            cleaned = cleaned.rsplit("```", 1)[0]
        decision = json.loads(cleaned)
        if not isinstance(decision, dict) or not isinstance(decision.get("done"), bool):
            raise ValueError("decision must be an object with a boolean done field")
        if not decision["done"] and not isinstance(decision.get("action"), dict):
            raise ValueError("unfinished decision must contain an action object")
        if "summary" in decision and not isinstance(decision["summary"], str):
            raise ValueError("summary must be text")
        return decision
    except (json.JSONDecodeError, IndexError, ValueError):
        logger.warning("ComputerUse: could not parse LLM JSON: %s", content[:300])
        return {"done": False, "action": {"type": "screenshot"}}


def _dict_to_ui_action(d: dict[str, Any]) -> UIAction:
    """Convert a JSON dict from the LLM into a ``UIAction`` dataclass."""
    action_type = d.get("type", "screenshot")
    if action_type not in {
        "screenshot",
        "click",
        "double_click",
        "right_click",
        "type",
        "key",
        "scroll",
        "move",
        "drag",
        "wait",
    }:
        raise ValueError("unknown UI action type")

    def bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
        value = d.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be an integer from {minimum} to {maximum}")
        return value

    duration = bounded_int("duration_ms", 0, 0, 5_000)
    scroll = bounded_int("scroll_amount", 3, 1, 20)
    coordinates = {}
    for name in ("x", "y", "target_x", "target_y"):
        coordinates[name] = bounded_int(name, 0, 0, 10_000) if d.get(name) is not None else None
    if action_type in {"click", "double_click", "right_click", "move", "drag"} and (
        coordinates["x"] is None or coordinates["y"] is None
    ):
        raise ValueError("pointer action requires x and y")
    if action_type == "drag" and (
        coordinates["target_x"] is None or coordinates["target_y"] is None
    ):
        raise ValueError("drag requires target_x and target_y")
    for name, max_length in (("text", 2_000), ("key", 100), ("description", 300)):
        value = d.get(name)
        if value is not None and (not isinstance(value, str) or len(value) > max_length):
            raise ValueError(f"{name} must be text of at most {max_length} characters")
    direction = d.get("scroll_direction")
    if direction is not None and direction not in {"up", "down", "left", "right"}:
        raise ValueError("invalid scroll direction")
    return UIAction(
        type=action_type,
        x=coordinates["x"],
        y=coordinates["y"],
        target_x=coordinates["target_x"],
        target_y=coordinates["target_y"],
        text=d.get("text"),
        key=d.get("key"),
        scroll_direction=direction,
        scroll_amount=scroll,
        duration_ms=duration,
        description=d.get("description", ""),
    )


def _approve_ui_action(state: IsaacState, action: UIAction) -> bool:
    """Ask the graph host to approve a side-effecting UI action.

    The graph has no implicit human-in-the-loop edge for this node.  Requiring
    an explicit callback therefore fails closed for every caller that has not
    deliberately installed an approval channel.
    """
    if action.type in {"screenshot", "wait"}:
        return True
    callback = state.get("ui_approval_callback")
    if not callable(callback):
        logger.warning(
            "ComputerUse: denied '%s' because no approval callback is configured.", action.type
        )
        return False
    try:
        return bool(callback("computer_use", {"action": asdict(action)}, 4))
    except Exception:
        logger.exception("ComputerUse approval callback failed; denying action.")
        return False


def computer_use_node(state: IsaacState) -> dict[str, Any]:
    """LangGraph node: ComputerUse.

    Drives the screenshot → vision LLM → UIAction → execute loop for the
    active ``PlanStep`` with ``mode == 'ui'``.

    On success:
        - Marks the active step as ``'done'``
        - Sets ``skill_candidate`` with the complete UIAction trace

    On max-cycle exhaustion:
        - Marks the step as ``'failed'``
        - Appends an ``ErrorEntry``
    """
    from datetime import datetime

    from isaac.config.settings import settings
    from isaac.core.state import ErrorEntry, SkillCandidate
    from isaac.llm.provider import get_llm

    llm = get_llm("strong")
    max_cycles: int = settings.graph.max_ui_cycles
    plan: list[PlanStep] = state.get("plan", [])
    world_model: WorldModel = state.get("world_model", WorldModel())
    current_ui_cycle = 0

    active_step = _get_active_step(plan)
    if active_step is None:
        logger.warning("ComputerUse: no active step found — skipping.")
        return {"current_phase": "computer_use"}

    executor = get_ui_executor()

    # -- Screenshot → LLM → Action loop ------------------------------------
    new_results: list[UIActionResult] = []
    step_done = False
    done_summary = ""
    failure_reason = ""

    while current_ui_cycle < max_cycles:
        current_ui_cycle += 1

        # Capture current state
        gui_state: GUIState = executor.get_gui_state()
        screenshot_b64 = gui_state.screenshot_b64

        if not screenshot_b64:
            logger.error("ComputerUse: empty screenshot — aborting cycle.")
            break

        # Ask vision LLM: done or next action?
        pending = state.get("ui_actions", [])
        prompt = computer_use_prompt(
            step_description=active_step.description,
            pending_actions=pending,
            screenshot_b64=screenshot_b64,
            gui_state=gui_state,
            ui_cycle=current_ui_cycle,
        )
        response = llm.invoke(prompt)
        content = response.content if isinstance(response.content, str) else str(response.content)
        decision = _parse_llm_decision(content)

        if decision.get("done", False):
            step_done = True
            done_summary = decision.get("summary", "Step completed.")
            logger.info(
                "ComputerUse: step '%s' done after %d cycles. %s",
                active_step.id,
                current_ui_cycle,
                done_summary,
            )
            break

        # Execute the suggested action
        action_dict = decision.get("action", {"type": "screenshot"})
        if not isinstance(action_dict, dict):
            failure_reason = "Vision model returned a malformed UI action."
            break
        try:
            action = _dict_to_ui_action(action_dict)
        except ValueError as exc:
            failure_reason = f"Vision model returned an invalid UI action: {exc}"
            break
        action_args = {"action": asdict(action)}
        is_side_effecting = action.type not in {"screenshot", "wait"}
        session_task_id = str(state.get("session_id") or "")
        if not _approve_ui_action(state, action):
            from isaac.security.audit import record_action

            failure_reason = (
                f"UI action '{action.type}' was denied because approval was not granted."
            )
            record_action(
                tool="computer_use",
                effect="irreversible",
                arguments=action_args,
                outcome="denied",
                path="computer_use_node",
                approval_required=True,
                approval_granted=False,
                approval_actor=(
                    "denied:human"
                    if callable(state.get("ui_approval_callback"))
                    else "blocked:no_approval_callback"
                ),
                approval_reason="irreversible",
                risk=4,
                result_summary=failure_reason,
                task_id=session_task_id,
            )
            new_results.append(UIActionResult(action=action, success=False, error=failure_reason))
            break
        if is_side_effecting:
            from isaac.security.audit import record_action_intent

            try:
                record_action_intent(
                    tool="computer_use",
                    effect="irreversible",
                    arguments=action_args,
                    path="computer_use_node",
                    approval_required=True,
                    approval_granted=True,
                    approval_actor="human_approval",
                    approval_reason="irreversible",
                    risk=4,
                    task_id=session_task_id,
                )
            except Exception as exc:
                failure_reason = (
                    f"BLOCKED: audit log unavailable for UI action '{action.type}' ({exc})."
                )
                new_results.append(
                    UIActionResult(action=action, success=False, error=failure_reason)
                )
                break
        result = executor.act(action)
        new_results.append(result)
        if is_side_effecting:
            from isaac.security.audit import record_action

            record_action(
                tool="computer_use",
                effect="irreversible",
                arguments=action_args,
                outcome="success" if result.success else "error",
                path="computer_use_node",
                approval_required=True,
                approval_granted=True,
                approval_actor="human_approval",
                approval_reason="irreversible",
                risk=4,
                result_summary=result.error or f"Executed UI action '{action.type}'.",
                task_id=session_task_id,
            )

        # Refresh GUI state in world model
        updated_gui = executor.get_gui_state()
        world_model.gui_state = updated_gui
        if updated_gui.current_url:
            world_model.last_url = updated_gui.current_url

        logger.debug(
            "ComputerUse: cycle %d — action=%s success=%s",
            current_ui_cycle,
            action.type,
            result.success,
        )

    # -- Build output -------------------------------------------------------
    updates: dict[str, Any] = {
        "world_model": world_model,
        "ui_cycle": current_ui_cycle,
        "ui_results": new_results,
        "current_phase": "computer_use",
    }

    if step_done:
        active_step.status = "done"
        updates["plan"] = plan

        # Build a UIAction trace for SkillAbstraction
        trace = [r.action for r in new_results]
        first_b64 = new_results[0].screenshot_before_b64 if new_results else ""
        last_b64 = new_results[-1].screenshot_after_b64 if new_results else ""

        updates["skill_candidate"] = SkillCandidate(
            name=f"ui_{active_step.id}_{active_step.description[:30].replace(' ', '_').lower()}",
            code=json.dumps(
                {
                    "actions": [
                        {
                            "type": a.type,
                            "x": a.x,
                            "y": a.y,
                            "text": a.text,
                            "key": a.key,
                            "description": a.description,
                        }
                        for a in trace
                    ],
                    "screenshot_before": first_b64,
                    "screenshot_after": last_b64,
                },
                indent=2,
            ),
            task_context=active_step.description,
            skill_type="ui",
            tags=["ui", "xdotool", active_step.description[:20]],
            success_count=1,
        )
    else:
        # Exhausted cycles without success
        active_step.status = "failed"
        updates["plan"] = plan
        updates["errors"] = [
            ErrorEntry(
                node="computer_use",
                message=(
                    failure_reason
                    or (
                        f"Max UI cycles ({max_cycles}) reached without completing "
                        f"step '{active_step.id}': {active_step.description}"
                    )
                ),
                timestamp=datetime.now(tz=UTC).isoformat(),
                attempt=1,
            )
        ]

    return updates
