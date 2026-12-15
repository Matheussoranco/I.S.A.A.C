"""Profile and configuration management CLI commands."""

from __future__ import annotations

import typer

from isaac.cli.common import setup_logging as _setup_logging


def register(app: typer.Typer) -> None:
    """Register commands on the root Typer *app*."""
    profile_app = typer.Typer(help="Create, list, and switch local profiles.", no_args_is_help=True)
    app.add_typer(profile_app, name="profile")

    @profile_app.command("create")
    def profile_create(name: str) -> None:
        """Create a profile without copying another profile's data."""
        from isaac.config.profiles import profile_dir

        try:
            if not name.strip():
                raise ValueError("A profile name is required.")
            path = profile_dir(name, create=False)
            path.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            typer.echo("Profile already exists.", err=True)
            raise typer.Exit(1) from exc
        except ValueError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from exc
        except OSError as exc:
            typer.echo("Could not create profile.", err=True)
            raise typer.Exit(1) from exc
        typer.echo(f"Created profile '{path.name}'.")

    @profile_app.command("current")
    def profile_current() -> None:
        """Print the profile in use by this command."""
        from isaac.config.profiles import get_active_profile

        try:
            typer.echo(get_active_profile())
        except (ValueError, OSError) as exc:
            typer.echo("Could not resolve the active profile.", err=True)
            raise typer.Exit(1) from exc

    @profile_app.command("list")
    def profile_list() -> None:
        """List profiles and mark the active profile with an asterisk."""
        from isaac.config.profiles import DEFAULT_PROFILE, get_active_profile, list_profiles

        try:
            active = get_active_profile()
            names = sorted({DEFAULT_PROFILE, active, *list_profiles()})
        except (ValueError, OSError) as exc:
            typer.echo("Could not list profiles.", err=True)
            raise typer.Exit(1) from exc
        for name in names:
            typer.echo(f"{'* ' if name == active else '  '}{name}")

    @profile_app.command("switch")
    def profile_switch(name: str) -> None:
        """Select an existing profile for subsequent I.S.A.A.C. starts."""
        import os

        from isaac.config.profiles import switch_profile

        try:
            selected = switch_profile(name)
        except ValueError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(1) from exc
        except OSError as exc:
            typer.echo("Could not save the active profile.", err=True)
            raise typer.Exit(1) from exc
        typer.echo(f"Selected profile '{selected}'.")
        if os.environ.get("ISAAC_PROFILE", "").strip():
            typer.echo("Unset ISAAC_PROFILE to use the saved selection.")

    @app.command(name="config")
    def config_cmd(
        action: str = typer.Argument(
            "show", help="show, get, set, unset, edit, check, paths, profiles, or profile-create."
        ),
        key: str = typer.Argument("", help="Dotted setting key or profile name."),
        value: str = typer.Argument("", help="Value for 'set'."),
        json_only: bool = typer.Option(False, "--json", help="Machine-readable output."),
        profile: str = typer.Option(
            "", "--profile", help="Use this profile instead of the active one."
        ),
    ) -> None:
        """Inspect or edit configuration profiles."""
        _setup_logging()
        import json as _json

        from isaac.config.profiles import (
            get_active_profile,
            list_profiles,
            load_profile_overrides,
            parse_profile_yaml,
            profile_config_path,
            profile_dir,
            read_profile_yaml,
            save_profile_overrides,
            sniff_scalar,
        )
        from isaac.config.settings import (
            ProfileConfigError,
            clear_settings_cache,
            get_settings,
            is_secret_setting,
            load_profile_settings,
        )

        act = (action or "show").strip().lower()
        active = profile or get_active_profile()
        if act == "edit":
            from isaac.cli.config_editor import edit_profile_config

            try:
                changed = edit_profile_config(active)
            except ProfileConfigError as exc:
                typer.echo(str(exc), err=True)
                raise typer.Exit(1) from exc
            except (OSError, ValueError) as exc:
                typer.echo("Could not edit config.yaml for this profile.", err=True)
                raise typer.Exit(1) from exc
            if changed:
                clear_settings_cache()
            typer.echo("Saved config.yaml." if changed else "No changes to config.yaml.")
            return

        if act == "check":
            try:
                data = load_profile_overrides(active, strict=True)
            except ProfileConfigError as exc:
                typer.echo(str(exc), err=True)
                raise typer.Exit(1) from exc
            status = "valid" if data else "valid (no overrides)"
            typer.echo(f"config.yaml for {active}: {status}.")
            return

        if act == "paths":
            settings = load_profile_settings(active) if profile else get_settings()
            typer.echo(f"  isaac_home  {settings.isaac_home}")
            typer.echo(f"  skills_dir  {settings.skills_dir}")
            typer.echo(f"  active_profile  {active}")
            config_path = profile_config_path(active, create=False)
            typer.echo(f"  profile_config  {config_path}")
            typer.echo(f"  profile_env  {config_path.with_name('.env')}")
            return

        if act == "profiles":
            names = list_profiles()
            if active not in names:
                names.append(active)
            for name in names:
                typer.echo(f"{'* ' if name == active else '  '}{name}")
            if not profile:
                typer.echo("\nTip: switch with --profile <name> or set ISAAC_PROFILE=<name>.")
            return

        if act == "profile-create":
            name = key.strip()
            if not name:
                typer.echo("'profile-create' needs a name.")
                raise typer.Exit(2)
            created = profile_dir(name)
            typer.echo(f"Created profile '{name}' at {created}")
            return

        snapshot = None
        try:
            if act in {"set", "unset"}:
                snapshot = read_profile_yaml(active)
                data = parse_profile_yaml(snapshot or b"")
            else:
                data = load_profile_overrides(active, strict=True)
        except (ValueError, OSError) as exc:
            detail = (
                str(exc) if isinstance(exc, ProfileConfigError) else "Could not read config.yaml."
            )
            typer.echo(detail, err=True)
            raise typer.Exit(1) from exc

        if act in {"set", "unset"}:
            if not key:
                typer.echo(f"'{act}' needs a dotted setting key.")
                raise typer.Exit(2)
            parts = key.split(".")
            node = data
            for part in parts[:-1]:
                child = node.setdefault(part, {})
                if not isinstance(child, dict):
                    typer.echo(f"Cannot update nested setting: {key}")
                    raise typer.Exit(2)
                node = child
            if act == "set":
                if not value:
                    typer.echo("'set' needs a value.")
                    raise typer.Exit(2)
                node[parts[-1]] = sniff_scalar(value)
            else:
                node.pop(parts[-1], None)
            try:
                save_profile_overrides(active, data, expected=snapshot)
            except ProfileConfigError as exc:
                typer.echo(str(exc), err=True)
                raise typer.Exit(2) from exc
            except OSError as exc:
                typer.echo("Could not write config.yaml.", err=True)
                raise typer.Exit(1) from exc
            if act == "set":
                typer.echo(f"Set {active}.{key} = {node[parts[-1]]!r}")
            else:
                typer.echo(f"Unset {active}.{key}")
            clear_settings_cache()
            return

        if act == "get":
            if not key:
                typer.echo("'get' needs a dotted setting key.")
                raise typer.Exit(2)
            lookup: object = data
            for part in key.split("."):
                if not isinstance(lookup, dict) or part not in lookup:
                    settings = load_profile_settings(active) if profile else get_settings()
                    try:
                        settings_data = settings.model_dump(mode="json")
                    except AttributeError:
                        settings_data = _json.loads(settings.json())
                    settings_node: object = settings_data
                    for segment in key.split("."):
                        if not isinstance(settings_node, dict) or segment not in settings_node:
                            typer.echo(f"No such setting: {key}")
                            raise typer.Exit(2)
                        settings_node = settings_node[segment]
                    lookup = settings_node
                    break
                lookup = lookup[part]
            value_out: object = lookup
            if is_secret_setting(key) and value_out:
                value_out = "<set: hidden>"
            typer.echo(
                _json.dumps(value_out, indent=2)
                if isinstance(value_out, (dict, list))
                else str(value_out)
            )
            return

        if act == "show":
            typer.echo(_json.dumps(data, indent=2, default=str) if json_only else repr(data))
            return

        typer.echo(
            f"Unknown action: {action}. Try 'show', 'get', 'set', 'unset', 'edit', 'check', "
            "'paths', 'profiles', or 'profile-create'."
        )
        raise typer.Exit(2)
