"""Regression tests for Windows-installable voice extras and VAD fallback (#97)."""

from __future__ import annotations

import builtins
import sys
import tomllib
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from packaging.requirements import Requirement

from isaac.multimodal.voice import audio_io

REPO_ROOT = Path(__file__).resolve().parent.parent
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"


def _load_optional_deps() -> dict[str, list[str]]:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    return data["project"]["optional-dependencies"]


@pytest.mark.parametrize("extra", ["voice", "all"])
def test_voice_and_all_extras_use_webrtcvad_wheels_not_sdist_only_webrtcvad(extra: str) -> None:
    """Extras must declare webrtcvad-wheels (prebuilt Windows wheels) instead of bare webrtcvad."""
    optional_deps = _load_optional_deps()
    reqs = [Requirement(spec) for spec in optional_deps[extra]]
    names = {req.name.lower() for req in reqs}

    assert "webrtcvad" not in names, (
        f"Extra {extra!r} must not depend on sdist-only 'webrtcvad' (#97)"
    )
    wheels_reqs = [req for req in reqs if req.name.lower() == "webrtcvad-wheels"]
    assert len(wheels_reqs) == 1, f"Extra {extra!r} must declare 'webrtcvad-wheels'"

    marker = wheels_reqs[0].marker
    assert marker is not None, "webrtcvad-wheels should exclude Windows ARM64 via marker"

    # Prebuilt wheels exist for Windows x64, Linux x64/aarch64, and macOS arm64.
    assert marker.evaluate({"sys_platform": "win32", "platform_machine": "AMD64"}) is True
    assert marker.evaluate({"sys_platform": "linux", "platform_machine": "x86_64"}) is True
    assert marker.evaluate({"sys_platform": "linux", "platform_machine": "aarch64"}) is True
    assert marker.evaluate({"sys_platform": "darwin", "platform_machine": "arm64"}) is True
    # Windows ARM64 has no prebuilt wheel; audio_io falls back to the RMS energy gate.
    assert marker.evaluate({"sys_platform": "win32", "platform_machine": "ARM64"}) is False


def test_requirements_txt_matches_webrtcvad_wheels_reference() -> None:
    """Reference comment in requirements.txt must stay aligned with pyproject.toml."""
    text = REQUIREMENTS_PATH.read_text(encoding="utf-8")
    assert "webrtcvad-wheels>=" in text
    assert "webrtcvad>=" not in text


def _make_fake_sounddevice(frames: list[np.ndarray]) -> ModuleType:
    """Return a minimal sounddevice stub streaming predetermined frames."""

    class _FakeInputStream:
        def __init__(self, **_kwargs: Any) -> None:
            self._idx = 0

        def __enter__(self) -> _FakeInputStream:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def read(self, _frame_size: int) -> tuple[np.ndarray, bool]:
            frame = frames[min(self._idx, len(frames) - 1)]
            self._idx += 1
            return frame.reshape(-1, 1), False

    fake_sd = ModuleType("sounddevice")
    fake_sd.InputStream = _FakeInputStream  # type: ignore[attr-defined]
    return fake_sd


def test_record_until_silence_uses_webrtcvad_module_when_installed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """webrtcvad-wheels exposes the ``webrtcvad`` import used by record_until_silence."""
    frame_size = int(audio_io.DEFAULT_SAMPLE_RATE * audio_io.DEFAULT_FRAME_MS / 1000)
    frames = [np.zeros(frame_size, dtype="float32") for _ in range(10)]
    monkeypatch.setitem(sys.modules, "sounddevice", _make_fake_sounddevice(frames))

    decisions = iter([True, True, False, False, False])
    calls: list[tuple[int, int]] = []

    class _FakeVad:
        def __init__(self, aggressiveness: int) -> None:
            self.aggressiveness = aggressiveness

        def is_speech(self, pcm16: bytes, sample_rate: int) -> bool:
            calls.append((len(pcm16), sample_rate))
            return next(decisions, False)

    fake_vad_mod = ModuleType("webrtcvad")
    fake_vad_mod.Vad = _FakeVad  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "webrtcvad", fake_vad_mod)

    recorded = audio_io.record_until_silence(
        silence_timeout_s=0.06,  # 2 silent frames at 30 ms
        max_record_s=0.3,
    )

    assert len(calls) == 4  # 2 speech + 2 silent frames trigger stop
    assert all(sr == audio_io.DEFAULT_SAMPLE_RATE for _, sr in calls)
    assert recorded.shape == (4 * frame_size,)


def test_record_until_silence_falls_back_to_energy_gate_without_webrtcvad(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When webrtcvad is unavailable (e.g., Windows ARM64), energy VAD stops cleanly."""
    frame_size = int(audio_io.DEFAULT_SAMPLE_RATE * audio_io.DEFAULT_FRAME_MS / 1000)
    loud = np.full(frame_size, 0.25, dtype="float32")
    quiet = np.zeros(frame_size, dtype="float32")
    frames = [loud, loud, quiet, quiet, quiet]
    monkeypatch.setitem(sys.modules, "sounddevice", _make_fake_sounddevice(frames))
    monkeypatch.delitem(sys.modules, "webrtcvad", raising=False)

    real_import = builtins.__import__

    def _block_webrtcvad(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "webrtcvad":
            raise ImportError("webrtcvad not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_webrtcvad)

    recorded = audio_io.record_until_silence(
        silence_timeout_s=0.06,  # 2 silent frames at 30 ms
        max_record_s=0.3,
        energy_threshold=0.01,
    )

    assert recorded.shape == (4 * frame_size,)
