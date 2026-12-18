
from __future__ import annotations

import contextlib
import sys


def _ensure_utf8_streams() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        with contextlib.suppress(Exception):
            reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    _ensure_utf8_streams()
    from isaac.cli import main as cli_main
    from isaac.security.egress import activate_runtime_egress_guard

    activate_runtime_egress_guard()
    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
