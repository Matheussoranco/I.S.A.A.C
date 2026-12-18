
from __future__ import annotations

__version__ = "1.6.4"

from isaac.security.secret_broker import install_log_scrubber as _install_log_scrubber

_install_log_scrubber()

__all__ = ["__version__"]
