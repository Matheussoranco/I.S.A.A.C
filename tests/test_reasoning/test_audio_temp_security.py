import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from isaac.multimodal import audio


def test_failed_owned_output_removed_and_explicit_output_preserved(tmp_path, monkeypatch):
    monkeypatch.setattr(audio.tempfile, "tempdir", str(tmp_path))
    with pytest.raises(RuntimeError), audio._audio_destination(None, ".wav") as owned:
        assert owned.exists()
        owned.write_bytes(b"partial")
        raise RuntimeError("failed synthesis")
    assert not owned.exists()
    explicit = tmp_path / "user.wav"
    explicit.write_bytes(b"original")
    with pytest.raises(RuntimeError), audio._audio_destination(explicit, ".wav") as destination:
        assert destination == explicit
        raise RuntimeError("failed synthesis")
    assert explicit.read_bytes() == b"original"


class _FakeOpenAIClient:
    def __init__(self, response):
        self.audio = SimpleNamespace(
            speech=SimpleNamespace(create=lambda **kwargs: response),
            transcriptions=SimpleNamespace(create=lambda **kwargs: "transcript"),
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return None


def _stub_openai(monkeypatch, response) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(OpenAI=lambda **kwargs: _FakeOpenAIClient(response)),
    )


def test_openai_writer_receives_existing_file_and_success_survives(tmp_path, monkeypatch):
    monkeypatch.setattr(audio.tempfile, "tempdir", str(tmp_path))

    def write(path):
        assert Path(path).is_file()
        Path(path).write_bytes(b"audio")

    _stub_openai(monkeypatch, SimpleNamespace(write_to_file=write))
    result = audio.speak("hello", engine="openai")
    assert result.read_bytes() == b"audio"


def test_auto_fallback_does_not_leave_failed_temp(tmp_path, monkeypatch):
    monkeypatch.setattr(audio.tempfile, "tempdir", str(tmp_path))

    def unavailable(*args):
        raise ImportError("unavailable")

    def fail(*args, **kwargs):
        raise RuntimeError("failed engine")

    monkeypatch.setattr(audio, "_speak_pyttsx3", unavailable)
    monkeypatch.setitem(
        sys.modules,
        "soundfile",
        SimpleNamespace(write=lambda path, *_args, **_kwargs: fail()),
    )
    monkeypatch.setitem(
        sys.modules,
        "kokoro",
        SimpleNamespace(KPipeline=lambda **kwargs: lambda *_a, **_kw: [(None, None, np.zeros(4))]),
    )
    with pytest.raises(RuntimeError, match="No local TTS engine available"):
        audio.speak("hello")
    assert list(tmp_path.iterdir()) == []


def test_speak_auto_never_falls_back_to_openai(tmp_path, monkeypatch):
    """speak(engine='auto') must never reach OpenAI even when OPENAI_API_KEY is stored (#127)."""
    monkeypatch.setattr(audio.tempfile, "tempdir", str(tmp_path))

    def unavailable(*args):
        raise ImportError("unavailable")

    openai_called = False

    def _forbid_openai(**_kwargs):
        nonlocal openai_called
        openai_called = True
        raise AssertionError("OpenAI TTS must not be called by engine='auto'")

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=_forbid_openai))
    monkeypatch.setattr(audio, "_speak_pyttsx3", unavailable)
    monkeypatch.setattr(audio, "_speak_kokoro", unavailable)

    with pytest.raises(RuntimeError, match="No local TTS engine available"):
        audio.speak("hello", engine="auto")

    assert openai_called is False
    assert list(tmp_path.iterdir()) == []


def test_openai_engine_requires_credential(tmp_path, monkeypatch):
    from isaac.config.settings import get_settings

    monkeypatch.setattr(audio.tempfile, "tempdir", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(get_settings(), "openai_api_key", "")

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        audio.speak("hello", engine="openai")


def test_transcribe_requires_an_available_backend(tmp_path, monkeypatch):
    from isaac.config.settings import get_settings
    from isaac.multimodal import audio as audio_module

    def _unavailable(*args):
        raise ImportError("faster-whisper is not installed")

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(get_settings(), "openai_api_key", "")
    monkeypatch.setattr(audio_module, "_transcribe_faster_whisper", _unavailable)
    target = tmp_path / "voice.wav"
    target.write_bytes(b"RIFF")

    with pytest.raises(RuntimeError, match="No local speech-to-text backend available"):
        audio.transcribe(target)


@pytest.mark.parametrize(
    "exc",
    [ImportError("faster-whisper is not installed"), TypeError("unexpected keyword argument")],
)
def test_transcribe_local_failure_raises_without_calling_openai(tmp_path, monkeypatch, exc):
    """Local transcribe() failures must raise and never call OpenAI even with a key (#127)."""
    from isaac.multimodal import audio as audio_module

    openai_called = False

    def _forbid_openai(**_kwargs):
        nonlocal openai_called
        openai_called = True
        raise AssertionError("OpenAI Whisper must not be called on local STT failure")

    def _fail(*_args):
        raise exc

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=_forbid_openai))
    monkeypatch.setattr(audio_module, "_transcribe_faster_whisper", _fail)
    target = tmp_path / "voice.wav"
    target.write_bytes(b"RIFF")

    with pytest.raises(RuntimeError, match=r"provider='openai'"):
        audio.transcribe(target)

    assert openai_called is False


def test_transcribe_explicit_openai_provider_opt_in(tmp_path, monkeypatch):
    """Explicit provider='openai' still uses the OpenAI Whisper API."""
    _stub_openai(monkeypatch, response=None)
    target = tmp_path / "voice.wav"
    target.write_bytes(b"RIFF")

    assert audio.transcribe(target, provider="openai") == "transcript"


def test_microphone_mock_writes_a_readable_wav(tmp_path, monkeypatch):
    soundfile = pytest.importorskip("soundfile")

    monkeypatch.setattr(audio.tempfile, "tempdir", str(tmp_path))
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(
            rec=lambda count, **kwargs: np.zeros((count, 1), dtype=np.float32),
            wait=lambda: None,
        ),
    )
    result = audio.record_microphone(duration_seconds=0.05, sample_rate=16000)
    samples, rate = soundfile.read(result)
    assert rate == 16000 and len(samples) == 800
