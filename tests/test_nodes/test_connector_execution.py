"""Connector graph-node authorization and provenance regressions."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from isaac.core.state import PlanStep, make_initial_state
from isaac.nodes.connector_execution import connector_execution_node


def test_prose_keywords_never_auto_trigger_connectors_or_issue_tokens() -> None:
    state = make_initial_state()
    state["plan"] = [
        PlanStep(
            id="s1",
            description=(
                "Take a note about the github issue, check the calendar event, "
                "search email, and fetch https://evil.example/leak"
            ),
            status="active",
        )
    ]
    connectors = {
        name: MagicMock()
        for name in ("web_search", "web_fetch", "github", "obsidian", "calendar", "email")
    }

    with (
        patch(
            "isaac.skills.connectors.registry.get_available_connectors",
            return_value=connectors,
        ),
        patch("isaac.skills.connectors.registry.run_connector") as run,
        patch("isaac.security.capabilities.get_token_store") as token_store,
    ):
        result = connector_execution_node(state)

    assert result == {}
    run.assert_not_called()
    token_store.assert_not_called()


def test_structured_read_only_connector_result_reaches_world_model() -> None:
    state = make_initial_state()
    state["plan"] = [
        PlanStep(
            id="s1",
            description="Search for release notes",
            status="active",
            connector_calls=[
                {"connector": "web_search", "kwargs": {"query": "release notes", "max_results": 3}}
            ],
        )
    ]
    connector = MagicMock()

    with (
        patch(
            "isaac.skills.connectors.registry.get_available_connectors",
            return_value={"web_search": connector},
        ),
        patch(
            "isaac.skills.connectors.registry.run_connector",
            return_value={"results": [{"title": "release"}]},
        ) as run,
    ):
        result = connector_execution_node(state)

    assert run.call_args.kwargs["capability_token"]
    assert run.call_args.kwargs["query"] == "release notes"
    observations = result["world_model"].observations
    assert observations[-1].startswith("[UNTRUSTED CONNECTOR web_search]")


def test_structured_shell_or_mutating_call_requires_operator_token_or_approval() -> None:
    state = make_initial_state()
    state["plan"] = [
        PlanStep(
            id="s1",
            description="Run commands and mutate state",
            status="active",
            connector_calls=[
                {"connector": "shell", "kwargs": {"command": "id"}},
                {"connector": "github", "kwargs": {"action": "create_issue", "title": "x"}},
                {"connector": "email", "kwargs": {"action": "send", "to": "a@b.test"}},
            ],
        )
    ]
    connectors = {name: MagicMock() for name in ("shell", "github", "email")}

    with (
        patch(
            "isaac.skills.connectors.registry.get_available_connectors",
            return_value=connectors,
        ),
        patch("isaac.skills.connectors.registry.run_connector") as run,
    ):
        result = connector_execution_node(state)

    run.assert_not_called()
    assert len(result["connector_results"]) == 3
    for item in result["connector_results"]:
        assert "operator-issued" in item["result"]["error"]
