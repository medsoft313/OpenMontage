"""Local faster-whisper transcription, with a fake model: no download, no network."""

import json
import socket
import sys
import wave
from types import SimpleNamespace

import pytest

import lib.budget_gate
from tools.analysis.transcriber import Transcriber
from tools.tool_registry import registry


class FakeModel:
    """Stands in for faster_whisper.WhisperModel."""

    loads: list = []
    calls: list = []
    segments: list = []

    def __init__(self, model_size, *, device, compute_type):
        type(self).loads.append((model_size, device, compute_type))

    def transcribe(self, path, **kwargs):
        type(self).calls.append((path, kwargs))
        return iter(type(self).segments), SimpleNamespace(language="en", duration=2.0)


@pytest.fixture
def fake(monkeypatch):
    FakeModel.loads, FakeModel.calls, FakeModel.segments = [], [], []
    monkeypatch.setattr(Transcriber, "_models", {})  # no model left over from another test
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=FakeModel))
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 0))
    return FakeModel


@pytest.fixture
def audio(tmp_path):
    path = tmp_path / "audio.wav"
    path.write_bytes(b"fake")
    return path


def test_local_provider_is_faster_whisper():
    assert Transcriber().provider == "faster-whisper"


def test_model_is_loaded_once_and_reused(fake, audio):
    tool = Transcriber()
    assert fake.loads == []  # creating the tool loads nothing

    tool.execute({"input_path": str(audio)})
    tool.execute({"input_path": str(audio)})

    assert fake.loads == [("base", "cpu", "int8")]
    assert [path for path, _ in fake.calls] == [str(audio), str(audio)]


def test_model_is_reused_by_a_second_tool_instance(fake, audio):
    # video_analyzer builds a new Transcriber for every analysis.
    Transcriber().execute({"input_path": str(audio)})
    Transcriber().execute({"input_path": str(audio)})

    assert fake.loads == [("base", "cpu", "int8")]


def test_empty_audio_file_is_rejected_before_loading_a_model(fake, audio):
    audio.write_bytes(b"")

    result = Transcriber().execute({"input_path": str(audio)})

    assert not result.success
    assert "empty" in result.error
    assert fake.loads == []


def test_unusable_output_dir_returns_an_error(fake, audio, tmp_path):
    occupied = tmp_path / "not_a_folder"
    occupied.write_text("x", encoding="utf-8")

    result = Transcriber().execute({"input_path": str(audio), "output_dir": str(occupied)})

    assert not result.success
    assert "output folder" in result.error


def test_unreadable_audio_returns_an_error(fake, audio, monkeypatch):
    def transcribe(self, path, **kwargs):
        raise ValueError("Invalid data found when processing input")

    monkeypatch.setattr(fake, "transcribe", transcribe)

    result = Transcriber().execute({"input_path": str(audio)})

    assert not result.success
    assert "Could not transcribe" in result.error
    assert "Invalid data found" in result.error


def test_model_that_cannot_be_loaded_is_named_in_the_error(fake, audio, monkeypatch):
    def refuse(self, model_size, **kwargs):
        raise OSError("outgoing traffic has been disabled")

    monkeypatch.setattr(fake, "__init__", refuse)

    result = Transcriber().execute({"input_path": str(audio), "model_size": "small"})

    assert not result.success
    assert "Could not load Whisper model 'small'" in result.error
    assert "outgoing traffic has been disabled" in result.error


def test_device_and_compute_type_can_be_chosen(fake, audio):
    result = Transcriber().execute(
        {"input_path": str(audio), "device": "cpu", "compute_type": "float32"}
    )

    assert result.success, result.error
    assert fake.loads == [("base", "cpu", "float32")]


def test_forcing_cpu_on_a_gpu_machine_uses_a_cpu_compute_type(fake, audio, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "ctranslate2",
        SimpleNamespace(
            get_cuda_device_count=lambda: 1,
            get_supported_compute_types=lambda device: {"float16"},
        ),
    )

    Transcriber().execute({"input_path": str(audio), "device": "cpu"})

    assert fake.loads == [("base", "cpu", "int8")]


def test_missing_dependency_points_to_the_requirements_file(monkeypatch, audio):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)

    result = Transcriber().execute({"input_path": str(audio)})

    assert not result.success
    assert "faster-whisper is not installed" in result.error
    assert "requirements-transcribe.txt" in result.error


# Characterization: behaviour that existed before, now pinned down.
def test_segments_words_and_saved_file_match_the_contract(fake, audio, tmp_path):
    fake.segments = [
        SimpleNamespace(
            id=1, start=0.0, end=1.23456, text=" Hello ",
            words=[SimpleNamespace(word=" Hello", start=0.0, end=1.23456, probability=0.98765)],
        )
    ]

    result = Transcriber().execute({"input_path": str(audio), "output_dir": str(tmp_path)})

    word = {"word": " Hello", "start": 0.0, "end": 1.235, "probability": 0.988}
    assert result.data["segments"] == [
        {"id": 1, "start": 0.0, "end": 1.235, "text": "Hello", "words": [word]}
    ]
    assert result.data["word_timestamps"] == [word]
    assert json.loads((tmp_path / "audio_transcript.json").read_text(encoding="utf-8")) == result.data


# Characterization: silence is a valid, empty transcript.
def test_silence_gives_an_empty_transcript(fake, audio):
    result = Transcriber().execute({"input_path": str(audio)})

    assert result.success, result.error
    assert result.data["segments"] == []
    assert result.data["word_timestamps"] == []


# Characterization: local runs are free, never reserve budget and open no connection.
def test_registry_selects_the_local_tool_without_budget_or_network(fake, audio, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("local transcription must not reserve budget or connect")

    monkeypatch.setattr(lib.budget_gate, "_reserve", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    registry.discover()
    [tool] = registry.get_by_provider("faster-whisper")

    result = tool.execute({"input_path": str(audio)})

    assert tool.name == "transcriber"
    assert tool.estimate_cost({}) == 0
    assert result.success, result.error
    assert registry.get("azure_stt").fallback == "transcriber"
    assert registry.get("dashscope_asr").fallback == "transcriber"


# Characterization: the real library and model, only where both are already here.
def test_real_model_transcribes_silence(tmp_path, monkeypatch):
    utils = pytest.importorskip("faster_whisper.utils")
    try:
        utils.download_model("base", local_files_only=True)
    except Exception:
        pytest.skip("Whisper 'base' model is not cached; this test never downloads")
    monkeypatch.setattr("huggingface_hub.constants.HF_HUB_OFFLINE", True)
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00" * 16000)

    result = Transcriber().execute({"input_path": str(path), "device": "cpu"})

    assert result.success, result.error
    assert result.data["segments"] == []
    assert result.data["duration_seconds"] == 1.0
