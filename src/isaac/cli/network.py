"""CLI commands for egress policy status and user-visible network traffic ledger (T08, #81)."""

from __future__ import annotations

import json

import typer

network_app = typer.Typer(
    help="Inspect egress policy (offline mode, allowlist) and outbound network traffic ledger.",
    no_args_is_help=True,
)


@network_app.command("status")
def network_status(
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Show active egress policy and aggregate traffic ledger totals."""
    from isaac.security.egress import (
        EgressPolicy,
        get_network_ledger,
        subprocess_isolation_status,
    )

    policy = EgressPolicy.from_settings()
    ledger = get_network_ledger()
    summary = ledger.summary()
    subprocess_iso = subprocess_isolation_status(policy)
    payload = {
        "policy": policy.to_dict(),
        "subprocess_isolation": subprocess_iso,
        "ledger": summary,
    }

    if as_json:
        typer.echo(json.dumps(payload, indent=2))
        return

    mode = (
        "offline (all external egress blocked)"
        if policy.offline_mode
        else (
            "allowlist-only"
            if policy.allowlist or policy.default_deny
            else "ledger-recording (default allow)"
        )
    )
    typer.echo(f"Egress mode:          {mode}")
    typer.echo(f"Offline mode:         {policy.offline_mode}")
    typer.echo(f"Default deny:         {policy.default_deny}")
    typer.echo(
        f"Allowlist:            {', '.join(policy.allowlist) if policy.allowlist else '(empty)'}"
    )
    typer.echo(f"Subprocess isolation: {subprocess_iso['mode']} ({subprocess_iso['detail']})")
    typer.echo(f"Ledger path:          {summary['ledger_path']}")
    typer.echo(
        f"Events:               {summary['total_events']} total "
        f"({summary['allowed_events']} allowed, {summary['blocked_events']} blocked)"
    )
    typer.echo(
        f"Outbound bytes:       {summary['measured_bytes_sent']} measured (socket/proxy), "
        f"{summary['estimated_bytes_sent']} estimated (preflight)"
    )


@network_app.command("ledger")
def network_ledger(
    surface: str = typer.Option(
        "", "--surface", "-s", help="Filter by surface (browser/mcp/tts/subprocess/...)."
    ),
    decision: str = typer.Option("", "--decision", "-d", help="Filter by decision (allow/block)."),
    limit: int = typer.Option(50, "--limit", "-n", help="Maximum recent entries to show."),
    as_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Display recent outbound network traffic entries from the user ledger."""
    from isaac.security.egress import get_network_ledger

    entries = get_network_ledger().read_entries(
        surface=surface.strip() or None,
        decision=decision.strip() or None,
        limit=limit if limit > 0 else None,
    )
    if as_json:
        typer.echo(json.dumps(entries, indent=2))
        return

    if not entries:
        typer.echo("No network ledger entries recorded.")
        return

    for item in entries:
        ts = str(item.get("timestamp", ""))[:19]
        dec = str(item.get("decision", "")).upper()
        surf = str(item.get("surface", ""))
        host = str(item.get("host", ""))
        port = item.get("port")
        target = f"{host}:{port}" if port is not None else host
        sent = int(item.get("bytes_sent", 0) or 0)
        acct = str(item.get("byte_accounting", "none"))
        acct_label = "decision" if acct == "none" else acct
        reason = str(item.get("reason", ""))
        typer.echo(f"{ts}  [{dec:5}]  {surf:10}  {target}  ({sent} B {acct_label})  {reason}")
