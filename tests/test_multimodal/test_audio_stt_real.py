"""Regression tests for PyAV/faster-whisper compatibility and real WAV transcription (#104)."""

from __future__ import annotations

import math
import struct
import tomllib
import wave
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

from isaac.multimodal import audio as audio_module

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
REQUIREMENTS_PATH = REPO_ROOT / "requirements.txt"


def _write_real_pcm_wav(path: Path, *, sample_rate: int = 16000, duration_s: float = 0.25) -> Path:
    """Write a valid 16-bit mono PCM WAV file (440 Hz tone) to *path*."""
    n_frames = int(sample_rate * duration_s)
    samples = [
        int(0.2 * 32767 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
        for i in range(n_frames)
    ]
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(struct.pack(f"<{n_frames}h", *samples))
    return path


def test_every_faster_whisper_extra_constrains_compatible_av() -> None:
    """Every extra declaring faster-whisper must reject PyAV >= 19 (#104)."""
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    optional_deps: dict[str, list[str]] = data["project"]["optional-dependencies"]

    extras_with_fw = [
        name
        for name, specs in optional_deps.items()
        if any(Requirement(s).name.lower() == "faster-whisper" for s in specs)
    ]
    assert set(extras_with_fw) >= {"audio", "voice", "multimodal", "all"}

    for extra in extras_with_fw:
        av_reqs = [
            Requirement(s) for s in optional_deps[extra] if Requirement(s).name.lower() == "av"
        ]
        assert len(av_reqs) == 1, f"Extra {extra!r} includes faster-whisper but does not pin av"
        spec = av_reqs[0].specifier
        assert Version("16.1.0") in spec
        assert Version("18.1.1") in spec
        assert Version("19.0.0") not in spec
        assert Version("19.0.2") not in spec

    assert "av>=11,<19" in REQUIREMENTS_PATH.read_text(encoding="utf-8")


def test_faster_whisper_decode_audio_reads_real_wav_file(tmp_path: Path) -> None:
    """Real faster_whisper.audio.decode_audio must open a real WAV via PyAV without error (#104)."""
    fw_audio = pytest.importorskip("faster_whisper.audio")
    wav_path = _write_real_pcm_wav(tmp_path / "tone.wav", sample_rate=16000, duration_s=0.25)

    decoded = fw_audio.decode_audio(str(wav_path), sampling_rate=16000)

    assert len(decoded) == 4000
    assert float(max(abs(decoded))) > 0.05


def test_transcribe_real_wav_exercises_real_faster_whisper_av_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """isaac.multimodal.audio.transcribe() decodes a real WAV file through PyAV/faster-whisper."""
    fw = pytest.importorskip("faster_whisper")
    fw_audio = pytest.importorskip("faster_whisper.audio")
    wav_path = _write_real_pcm_wav(tmp_path / "speech.wav", sample_rate=16000, duration_s=0.3)

    decoded_samples: list[int] = []

    class _DecodingWhisperModel:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def transcribe(
            self,
            audio: str,
            language: str | None = None,
            beam_size: int = 5,
        ) -> tuple[list[Any], Any]:
            # Exercises the exact real faster-whisper -> av.open(..., metadata_errors="ignore")
            # path that failed under PyAV 19 in #104, without requiring a model download.
            samples = fw_audio.decode_audio(audio, sampling_rate=16000)
            decoded_samples.append(len(samples))
            seg = SimpleNamespace(text="decoded real wav")
            info = SimpleNamespace(language=language or "en", language_probability=1.0)
            return [seg], info

    monkeypatch.setattr(fw, "WhisperModel", _DecodingWhisperModel)
    monkeypatch.setattr(audio_module, "_WHISPER_MODELS", {})

    transcript = audio_module.transcribe(wav_path, model="tiny", language="en")

    assert transcript == "decoded real wav"
    assert decoded_samples == [4800]


def test_transcribe_real_wav_with_cached_local_whisper_model(tmp_path: Path) -> None:
    """If a local tiny Whisper model is already cached offline, transcribe a real WAV end-to-end."""
    fw = pytest.importorskip("faster_whisper")
    try:
        model = fw.WhisperModel("tiny", device="cpu", compute_type="int8", local_files_only=True)
    except Exception:
        pytest.skip("No locally cached faster-whisper 'tiny' model available offline")

    wav_path = _write_real_pcm_wav(tmp_path / "live.wav", sample_rate=16000, duration_s=0.5)
    segments, info = model.transcribe(str(wav_path), beam_size=1)
    text = " ".join(seg.text.strip() for seg in segments)
    assert isinstance(text, str)
    assert info.duration > 0
