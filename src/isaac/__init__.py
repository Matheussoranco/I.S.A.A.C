"""I.S.A.A.C. — Intelligent System for Autonomous Action and Cognition.

A neuro-symbolic autonomous agent built on LangGraph with Docker-sandboxed
execution and a cumulative Skill Library for ARC-AGI program synthesis.
"""

from __future__ import annotations

__version__ = "1.6.4"

# T09 (#82): every log record is scrubbed of configured secrets, for every logger.
from isaac.security.secret_broker import install_log_scrubber as _install_log_scrubber

_install_log_scrubber()

__all__ = ["__version__"]
