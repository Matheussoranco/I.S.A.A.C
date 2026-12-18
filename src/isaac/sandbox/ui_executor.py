
from __future__ import annotations

import base64
import logging

from docker.models.containers import Container

from isaac.core.state import GUIState, UIAction, UIActionResult
from isaac.sandbox.manager import SandboxManager
from isaac.sandbox.security import ui_policy

logger = logging.getLogger(__name__)


class UIExecutor:

    def __init__(
        self,
        image: str | None = None,
        display: str = ":99",
    ) -> None:
        from isaac.config.settings import get_settings

        self._image = image or get_settings().ui_sandbox.image
        self._display = display
        self._policy = ui_policy()
        self._manager = SandboxManager(self._image, self._policy)
        self._container: Container | None = None

    def start(self) -> None:
        from isaac.config.settings import get_settings

        cfg = get_settings().ui_sandbox
        env = {
            "DISPLAY": self._display,
            "SCREEN_WIDTH": str(cfg.screen_width),
            "SCREEN_HEIGHT": str(cfg.screen_height),
            "SCREEN_DEPTH": str(cfg.screen_depth),
            "ISAAC_VNC_ENABLED": "1" if cfg.vnc_enabled else "0",
        }
        self._container = self._manager.create_container(
            command=[],
            environment=env,
        )
        self._manager.start(self._container)

        import time

        timeout = 10.0
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            ec, _, _ = self._manager.exec_command(
                self._container,
                ["xdpyinfo", "-display", self._display],
                environment={"DISPLAY": self._display},
            )
            if ec == 0:
                logger.info("UIExecutor: virtual display %s is ready.", self._display)
                return
            time.sleep(0.5)

        logger.warning("UIExecutor: display did not become ready within %.0fs.", timeout)

    def stop(self) -> None:
        if self._container is not None:
            self._manager.destroy(self._container)
            self._container = None
            logger.info("UIExecutor: container destroyed.")

    def __enter__(self) -> UIExecutor:
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()

    def screenshot(self) -> bytes:
        self._require_running()
        return self._manager.take_screenshot(self._container, self._display)  # type: ignore[arg-type]

    def screenshot_b64(self) -> str:
        raw = self.screenshot()
        return base64.b64encode(raw).decode() if raw else ""

    def act(self, action: UIAction) -> UIActionResult:
        self._require_running()
        return self._manager.execute_ui_action(
            self._container,  # type: ignore[arg-type]
            action,
            self._display,
        )

    def exec_python(self, code: str) -> tuple[int, str, str]:
        self._require_running()

        import uuid as _uuid

        task_id = _uuid.uuid4().hex[:12]
        filename = f"isaac_task_{task_id}.py"
        script_path = f"/tmp/{filename}"

        import io
        import tarfile

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tf:
            encoded = code.encode()
            info = tarfile.TarInfo(name=filename)
            info.size = len(encoded)
            tf.addfile(info, io.BytesIO(encoded))
        buf.seek(0)
        self._container.put_archive("/tmp", buf)  # type: ignore[union-attr]

        return self._manager.exec_command(
            self._container,  # type: ignore[arg-type]
            ["python3", script_path],
            environment={"DISPLAY": self._display},
        )

    def get_gui_state(self) -> GUIState:
        from isaac.config.settings import get_settings

        cfg = get_settings().ui_sandbox
        return GUIState(
            screenshot_b64=self.screenshot_b64(),
            screen_width=cfg.screen_width,
            screen_height=cfg.screen_height,
            display=self._display,
        )

    def _require_running(self) -> None:
        if self._container is None:
            raise RuntimeError("UIExecutor has no running container.  Call start() first.")
