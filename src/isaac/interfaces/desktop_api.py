from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, Depends, HTTPException

from isaac.config.profiles import DEFAULT_PROFILE, get_active_profile, list_profiles, switch_profile
from isaac.interfaces.dashboard import (
    api_keys,
    config_editor,
    gateway_status,
    memory_browser,
    session_search,
)
from isaac.interfaces.web_auth import require_session_token

logger = logging.getLogger(__name__)
router = APIRouter(
    prefix="/api/desktop",
    tags=["desktop"],
    dependencies=[Depends(require_session_token)],
)


@router.get("/cron/list")
async def cron_list():
    from isaac.background.cron_engine import list_tasks

    jobs = [
        {
            "job_id": t["id"],
            "name": t["name"] or t["command"][:40],
            "schedule": t["schedule"],
            "enabled": t["enabled"],
            "approved": t["approved"],
            "last_run": t["last_run"],
            "last_status": t["last_status"],
        }
        for t in list_tasks()
    ]
    return {"ok": True, "jobs": jobs}


@router.post("/cron/toggle")
async def cron_toggle(payload: dict[str, Any]):
    job_id = payload.get("job_id")
    if not job_id:
        raise HTTPException(400, "Missing job_id")
    from isaac.background.cron_engine import pause_task, resume_task

    enabled = bool(payload.get("enabled"))
    changed = resume_task(job_id) if enabled else pause_task(job_id)
    if not changed:
        raise HTTPException(404, f"No cron job: {job_id}")
    return {"ok": True, "enabled": enabled}


@router.get("/cron/logs/{job_id}")
async def cron_logs(job_id: str):
    from isaac.background.cron_engine import task_logs

    return {"ok": True, "logs": task_logs(job_id)}


@router.get("/profile/list")
async def profile_list():
    active = get_active_profile()
    profiles = sorted({DEFAULT_PROFILE, active, *list_profiles()})
    return {"profiles": [{"id": p, "name": p, "active": p == active} for p in profiles]}


@router.post("/profile/switch")
async def profile_switch(payload: dict[str, Any]):
    profile_id = payload.get("profile_id")
    if not profile_id:
        raise HTTPException(400, "Missing profile_id")
    try:
        name = switch_profile(str(profile_id))
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except OSError as e:
        raise HTTPException(500, "Could not save the active profile.") from e
    return {"ok": True, "active_profile": name, "restart_required": True}


@router.get("/skills/list")
async def skills_list():
    from isaac.memory.procedural import ProceduralMemory

    pm = ProceduralMemory()
    skills = []
    for name in pm.list_all():
        record = pm.get_record(name)
        skills.append(
            {
                "skill_id": name,
                "name": name,
                "enabled": not (record.deprecated if record else False),
                "success_rate": pm.get_success_rate(name),
                "uses": record.total_invocations if record else 0,
            }
        )
    return {"ok": True, "skills": skills}


@router.post("/skills/toggle")
async def skills_toggle(payload: dict[str, Any]):
    skill_id = payload.get("skill_id")
    if not skill_id:
        raise HTTPException(400, "Missing skill_id")
    from isaac.memory.procedural import ProceduralMemory

    pm = ProceduralMemory()
    if pm.get_record(skill_id) is None:
        raise HTTPException(404, f"No such skill: {skill_id}")
    enabled = bool(payload.get("enabled"))
    if enabled:
        pm.restore(skill_id)
    else:
        pm.deprecate(skill_id)
    return {"ok": True, "enabled": enabled}


@router.post("/command/run")
async def command_run(payload: dict[str, Any]):
    cmd = payload.get("command")
    if not isinstance(cmd, str) or not cmd.strip():
        raise HTTPException(400, "Missing command")
    try:
        from isaac.cli import run_command

        result = await asyncio.to_thread(run_command, cmd)
        return {"ok": True, "result": result}
    except Exception as e:
        raise HTTPException(500, str(e)) from e


def _registered_cli_commands() -> list[tuple[str, str]]:
    """Return ``(name, summary)`` pairs for registered Typer CLI commands."""
    commands: list[tuple[str, str]] = []
    try:
        from isaac.cli import legacy as cli_legacy

        cli_app = getattr(cli_legacy, "app", None)
        if cli_app is None:
            return commands
        for info in getattr(cli_app, "registered_commands", []):
            name = getattr(info, "name", None) or getattr(
                getattr(info, "callback", None), "__name__", ""
            )
            if not name:
                continue
            callback = getattr(info, "callback", None)
            help_text = getattr(info, "help", None)
            if help_text is None and callback is not None:
                doc = getattr(callback, "__doc__", None)
                if doc:
                    lines = doc.strip().splitlines()
                    if lines:
                        help_text = lines[0].strip()
            if help_text is None:
                help_text = ""
            commands.append((str(name), help_text.strip()))
        for group in getattr(cli_app, "registered_groups", []):
            name = getattr(group, "name", None) or ""
            if name:
                help_text = (getattr(group, "help", None) or "").strip()
                commands.append((str(name), help_text))
    except Exception as exc:
        logger.debug("Failed to introspect CLI commands for palette search: %s", exc)
    return commands


@router.get("/palette/search")
async def palette_search(q: str, limit: int = 10):
    query = q.strip()
    if not query:
        return {"results": []}

    lower = query.lower()
    results: list[dict[str, Any]] = []

    for name, help_text in _registered_cli_commands():
        if lower in name.lower() or lower in help_text.lower():
            label = f"isaac {name} — {help_text}" if help_text else f"isaac {name}"
            results.append({"label": label, "cmd": name, "type": "cmd"})
            if len(results) >= limit:
                break

    remaining = max(0, limit - len(results))
    if remaining:
        try:
            hits = session_search.search_sessions(query, limit=remaining)
        except HTTPException:
            hits = []
        for hit in hits:
            snippet = str(hit.get("snippet") or hit.get("content") or "").strip()
            title = str(hit.get("title") or "").strip()
            label = f"{title}: {snippet}" if title and snippet else (snippet or title)
            if label:
                results.append(
                    {
                        "label": label[:160],
                        "cmd": "",
                        "type": "history",
                        "conversation_id": hit.get("id") or hit.get("conversation_id", ""),
                    }
                )

    return {"results": results}


@router.get("/dashboard/config")
async def dash_config_get(profile: str | None = None):
    return config_editor.get_config_content(profile)


@router.post("/dashboard/config")
async def dash_config_set(payload: dict, profile: str | None = None):
    return config_editor.update_config(payload, profile)


@router.get("/dashboard/keys")
async def dash_keys_list():
    return api_keys.list_keys()


@router.post("/dashboard/keys")
async def dash_keys_set(payload: dict):
    provider = payload.get("provider")
    value = payload.get("value", "")
    if not provider:
        raise HTTPException(400, "Missing provider")
    return api_keys.set_key(provider, value)


@router.get("/dashboard/memory/search")
async def dash_mem_search(query: str):
    return memory_browser.search_memory(query)


@router.get("/dashboard/memory/graph")
async def dash_mem_graph():
    return memory_browser.inspect_semantic_graph()


@router.get("/dashboard/gateways")
async def dash_gateways_status():
    return gateway_status.get_gateway_status()


@router.get("/dashboard/sessions/search")
async def dash_session_search(query: str, limit: int = 20):
    return session_search.search_sessions(query, limit=limit)
