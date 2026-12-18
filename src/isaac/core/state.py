
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


@dataclass
class ScreenElement:

    label: str
    role: str
    """Semantic role: 'button', 'input', 'link', 'text', 'image', 'checkbox'."""
    bbox: tuple[int, int, int, int] = field(default_factory=lambda: (0, 0, 0, 0))
    """Bounding box (x1, y1, x2, y2) in absolute screen pixels."""
    text: str = ""
    is_focused: bool = False
    confidence: float = 1.0


@dataclass
class GUIState:

    screenshot_b64: str = ""
    """Current screen as PNG encoded to base64."""
    active_window_title: str = ""
    active_window_class: str = ""
    cursor_x: int = 0
    cursor_y: int = 0
    screen_width: int = 1280
    screen_height: int = 720
    elements: list[ScreenElement] = field(default_factory=list)
    """Detected UI elements (from vision LLM or AT-SPI tree walk)."""
    accessibility_tree: dict[str, Any] = field(default_factory=dict)
    """Raw AT-SPI / UIA accessibility tree dump (JSON-serialisable)."""
    current_url: str = ""
    """URL of the foreground browser tab, if any."""
    display: str = ":99"


@dataclass
class UIAction:

    type: Literal[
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
    ] = "screenshot"
    x: int | None = None
    y: int | None = None
    target_x: int | None = None
    target_y: int | None = None
    text: str | None = None
    key: str | None = None
    scroll_direction: Literal["up", "down", "left", "right"] | None = None
    scroll_amount: int = 3
    duration_ms: int = 0
    description: str = ""


@dataclass
class UIActionResult:

    action: UIAction = field(default_factory=UIAction)
    success: bool = False
    screenshot_before_b64: str = ""
    screenshot_after_b64: str = ""
    error: str = ""
    duration_ms: float = 0.0


@dataclass
class WorldModel:

    files: dict[str, str] = field(default_factory=dict)
    """path → content hash or short summary."""
    resources: dict[str, Any] = field(default_factory=dict)
    """Snapshot of available resources (cpu, mem, disk, etc.)."""
    constraints: list[str] = field(default_factory=list)
    """Active constraints (e.g., 'no network', 'read-only fs')."""
    observations: list[str] = field(default_factory=list)
    """Recent environment observations produced by the Perception node."""

    gui_state: GUIState | None = None
    """Current desktop GUI state; ``None`` when not in computer-use mode."""
    clipboard: str = ""
    """Last known clipboard content."""
    last_url: str = ""
    """Last navigated URL (populated by computer_use node)."""


@dataclass
class PlanStep:

    id: str
    description: str
    mode: Literal["code", "ui", "hybrid"] = "code"
    """Execution mode: 'code' → Sandbox, 'ui' → ComputerUse, 'hybrid' → both."""
    status: Literal["pending", "active", "done", "failed"] = "pending"
    depends_on: list[str] = field(default_factory=list)
    connector_calls: list[dict[str, Any]] = field(default_factory=list)
    """Explicit structured connector invocations ``{"connector": str, "kwargs": dict}``."""


@dataclass
class ExecutionResult:

    stdout: str = ""
    stderr: str = ""
    exit_code: int = -1
    duration_ms: float = 0.0


@dataclass
class SkillCandidate:

    name: str = ""
    code: str = ""
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    task_context: str = ""
    success_count: int = 0
    skill_type: Literal["code", "ui"] = "code"
    """Origin paradigm — 'ui' skills are Playwright macros."""
    tags: list[str] = field(default_factory=list)
    """Semantic tags for retrieval (e.g. ['ui', 'playwright', 'login'])."""
    behavior_tests: list[dict[str, Any]] = field(default_factory=list)
    """Behavior tests whose expected values come from outside the generated code.

    Each case is ``{"function"?, "args", "expected" | "expected_stdout", "source"}``,
    where ``source`` is ``observed_run``, ``user`` or ``curated``. Only these
    tests can make a skill stable; a doctest or ``_selftest`` in the skill's own
    source is self-reported evidence (T05, #78).
    """


@dataclass
class ErrorEntry:

    node: str
    message: str
    traceback: str | None = None
    timestamp: str = ""
    attempt: int = 0


def _append_list(left: list[Any], right: list[Any]) -> list[Any]:
    return left + right


def _replace(left: Any, right: Any) -> Any:
    return right


TaskMode = Literal["direct", "code", "computer_use", "hybrid"]


class IsaacState(TypedDict, total=False):

    verified_success: bool | None
    messages: Annotated[list[BaseMessage], add_messages]
    world_model: Annotated[WorldModel, _replace]
    hypothesis: Annotated[str, _replace]
    plan: Annotated[list[PlanStep], _replace]
    code_buffer: Annotated[str, _replace]
    execution_logs: Annotated[list[ExecutionResult], _append_list]
    skill_candidate: Annotated[SkillCandidate | None, _replace]
    errors: Annotated[list[ErrorEntry], _append_list]
    iteration: Annotated[int, _replace]
    current_phase: Annotated[str, _replace]

    perception_confidence: Annotated[float, _replace]
    needs_clarification: Annotated[bool, _replace]

    task_mode: Annotated[TaskMode, _replace]
    ui_actions: Annotated[list[UIAction], _replace]
    ui_results: Annotated[list[UIActionResult], _replace]
    ui_cycle: Annotated[int, _replace]
    ui_approval_callback: Annotated[Any, _replace]
    guard_blocked: Annotated[bool, _replace]
    """Set to True by the Guard node when a prompt-injection attempt is detected."""

    session_id: Annotated[str, _replace]
    """Unique identifier for this cognitive session, set once at startup.
    Used to isolate episodic memory recalls across concurrent server sessions."""
    connector_results: Annotated[list[dict[str, Any]], _append_list]

    multimodal_done: Annotated[bool, _replace]
    """True after the MultimodalInput node has processed attachments."""

    parallel_done: Annotated[bool, _replace]
    """True when ParallelSynthesis has handled the current plan batch."""

    agent_results: Annotated[list[dict[str, Any]], _append_list]
    """Structured results from ClaudeSubAgent runs."""


def make_initial_state() -> IsaacState:
    return IsaacState(
        messages=[],
        world_model=WorldModel(),
        hypothesis="",
        plan=[],
        code_buffer="",
        execution_logs=[],
        skill_candidate=None,
        errors=[],
        iteration=0,
        current_phase="init",
        verified_success=None,
        perception_confidence=1.0,
        needs_clarification=False,
        task_mode="code",
        ui_actions=[],
        ui_results=[],
        ui_cycle=0,
        guard_blocked=False,
        session_id="",
        connector_results=[],
        multimodal_done=False,
        parallel_done=False,
        agent_results=[],
    )
