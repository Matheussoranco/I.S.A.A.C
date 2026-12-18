
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)


def build_multimodal_message(
    text: str = "",
    image_paths: list[str | Path] | None = None,
    audio_path: str | Path | None = None,
    screenshot: bool = False,
) -> HumanMessage:
    image_paths = list(image_paths or [])

    if audio_path is not None:
        try:
            from isaac.multimodal.voice.stt import get_stt

            transcribed = get_stt().transcribe(audio_path)
            if transcribed:
                text = (text + "\n" + transcribed).strip() if text else transcribed
        except Exception as exc:
            logger.warning("Multimodal: STT failed: %s", exc)

    if screenshot:
        try:
            from isaac.multimodal.vision.screen_capture import capture_screen_b64

            data_url = f"data:image/png;base64,{capture_screen_b64()}"
            image_paths.append(data_url)
        except Exception as exc:
            logger.warning("Multimodal: screen capture failed: %s", exc)

    if not image_paths:
        return HumanMessage(content=text)

    from isaac.multimodal.vision.vision_lm import _image_to_data_url

    blocks: list[str | dict[Any, Any]] = []
    if text:
        blocks.append({"type": "text", "text": text})
    for img in image_paths:
        try:
            data_url = _image_to_data_url(img) if not str(img).startswith("data:") else str(img)
            blocks.append({"type": "image_url", "image_url": {"url": data_url}})
        except Exception as exc:
            logger.warning("Multimodal: failed to attach image %s: %s", img, exc)
    return HumanMessage(content=blocks)
