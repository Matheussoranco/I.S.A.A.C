
from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

logger = logging.getLogger(__name__)

AgentRunner = Callable[[str], str]

_AUDIO_SUFFIXES = frozenset({".wav", ".mp3", ".ogg", ".m4a", ".flac", ".aac"})


def _default_agent_runner(text: str) -> str:
    from isaac.agents.agent_loop import build_default_agent

    return build_default_agent().run(text).output


class Gateway(ABC):

    GATEWAY_REGISTRY: ClassVar[dict[str, type[Gateway]]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[type[Gateway]], type[Gateway]]:

        def decorator(subclass: type[Gateway]) -> type[Gateway]:
            cls.GATEWAY_REGISTRY[name] = subclass
            return subclass

        return decorator

    def __init__(self, agent_runner: AgentRunner | None = None) -> None:
        self._agent_runner: AgentRunner = agent_runner or _default_agent_runner
        self._running: bool = False

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    def running(self) -> bool:
        return self._running

    @abstractmethod
    async def start(self) -> None:
        pass

    @abstractmethod
    async def stop(self) -> None:
        pass

    @abstractmethod
    async def send_message(self, channel_id: str, text: str) -> None:
        pass

    def _route_to_agent(
        self,
        channel_id: str,
        user_id: str,
        text: str,
        attachments: list[Any] | None = None,
    ) -> str:
        try:
            return self._agent_runner(text)
        except Exception as exc:
            logger.exception("%s gateway: agent error", self.name)
            return f"⚠️ Agent error: {exc}"

    async def _handle_incoming(
        self,
        channel_id: str,
        user_id: str,
        text: str,
        attachments: list[Any] | None = None,
    ) -> str:
        if attachments:
            text = await asyncio.to_thread(self._transcribe_audio, text, attachments)

        reply = await asyncio.to_thread(
            self._route_to_agent, channel_id, user_id, text, attachments
        )
        await self.send_message(channel_id, reply)
        return reply

    @staticmethod
    def _attachment_path(attachment: Any) -> Path | None:
        candidate = None
        if isinstance(attachment, dict):
            candidate = attachment.get("file_path") or attachment.get("path")
        elif isinstance(attachment, str):
            candidate = attachment
        else:
            candidate = getattr(attachment, "file_path", None) or getattr(attachment, "path", None)
        if not candidate:
            return None
        path = Path(str(candidate)).expanduser()
        return path if path.is_file() else None

    def _transcribe_audio(self, text: str, attachments: list[Any]) -> str:
        paths = [
            path
            for path in (self._attachment_path(item) for item in attachments)
            if path is not None and path.suffix.lower() in _AUDIO_SUFFIXES
        ]
        if not paths:
            return text

        from isaac.multimodal.voice.stt import STTManager

        for path in paths:
            try:
                transcribed = STTManager().transcribe(path)
            except Exception as exc:
                logger.error("STT transcription failed for %s: %s", path, exc)
                continue
            text = f"{text}\n[Audio]: {transcribed}" if text else transcribed
        return text
