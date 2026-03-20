import math
import struct
import wave
from pathlib import Path

import numpy as np

from moonshine_transcriber import adapter
from moonshine_transcriber.preprocess import PreprocessedAudio


class _FakeLine:
    def __init__(self, text: str):
        self.text = text


class _FakeTranscript:
    def __init__(self, lines):
        self.lines = lines


class _FakeTranscriber:
    created = 0
    closed = 0
    last_init = None
    calls = []

    def __init__(self, model_path, model_arch, options=None):
        type(self).created += 1
        type(self).last_init = {
            "model_path": model_path,
            "model_arch": model_arch,
            "options": options,
        }

    def transcribe_without_streaming(self, audio_data, sample_rate=16000):
        type(self).calls.append({"sample_rate": sample_rate, "size": len(audio_data)})
        call_index = len(type(self).calls)
        return _FakeTranscript([_FakeLine(f"chunk-{call_index}")])

    def close(self):
        type(self).closed += 1


class _ModelArch:
    TINY = 1
    BASE = 2
    TINY_STREAMING = 3
    BASE_STREAMING = 4
    SMALL_STREAMING = 5
    MEDIUM_STREAMING = 6


class _FakeMoonshineVoice:
    ModelArch = _ModelArch
    Transcriber = _FakeTranscriber

    @staticmethod
    def get_model_path(name):
        return Path(f"C:/models/{name}")

    @staticmethod
    def get_model_for_language(wanted_language, wanted_model_arch=None):
        return (f"C:/downloaded/{wanted_language}", wanted_model_arch or _ModelArch.BASE)

    @staticmethod
    def load_wav_file(file_path):
        with wave.open(str(file_path), "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            frames = wav_file.readframes(wav_file.getnframes())
        samples = [
            struct.unpack("<h", frames[i : i + 2])[0] / 32768.0
            for i in range(0, len(frames), 2)
        ]
        return samples, sample_rate


def _write_wav(path: Path, duration_sec: float = 0.1) -> None:
    frames = bytearray()
    sample_rate = 16000
    total_samples = int(sample_rate * duration_sec)
    for i in range(total_samples):
        sample = int(32767 * math.sin(2 * math.pi * 440 * i / sample_rate))
        frames.extend(struct.pack("<h", sample))

    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(bytes(frames))


def test_transcribe_file_from_wav(monkeypatch, tmp_path):
    adapter.offload_model()
    _FakeTranscriber.calls.clear()
    monkeypatch.setattr(adapter, "_load_moonshine_voice", lambda: _FakeMoonshineVoice)
    monkeypatch.setattr(
        adapter,
        "prepare_audio_for_transcription",
        lambda audio_data, sample_rate, logger, vad_profile=None: PreprocessedAudio(
            audio=np.asarray(audio_data, dtype=np.float32),
            sample_rate=sample_rate,
            chunks=[(0, 1000)],
        ),
    )

    input_wav = tmp_path / "input.wav"
    output_txt = tmp_path / "input.txt"
    _write_wav(input_wav, duration_sec=1.0)

    result = adapter.transcribe_file(
        audio_file=str(input_wav),
        output_path=str(output_txt),
        header="配信: テスト",
        language="ja",
        model_arch="base",
        moonshine_options={"beam_size": 1},
    )

    assert result == str(output_txt.resolve())
    assert output_txt.read_text(encoding="utf-8") == "配信: テスト\n\nchunk-1\n"
    assert _FakeTranscriber.last_init["options"] == {"beam_size": "1"}
    assert len(_FakeTranscriber.calls) == 1


def test_transcribe_file_uses_ffmpeg_for_non_wav(monkeypatch, tmp_path):
    adapter.offload_model()
    _FakeTranscriber.calls.clear()
    monkeypatch.setattr(adapter, "_load_moonshine_voice", lambda: _FakeMoonshineVoice)
    monkeypatch.setattr(
        adapter,
        "prepare_audio_for_transcription",
        lambda audio_data, sample_rate, logger, vad_profile=None: PreprocessedAudio(
            audio=np.asarray(audio_data, dtype=np.float32),
            sample_rate=sample_rate,
            chunks=[(0, 1000)],
        ),
    )

    source = tmp_path / "input.mp4"
    source.write_bytes(b"video")
    output_txt = tmp_path / "input.txt"
    converted_wav = tmp_path / "converted.wav"
    _write_wav(converted_wav)

    def fake_run(command, **kwargs):
        destination = Path(command[-1])
        destination.write_bytes(converted_wav.read_bytes())
        return type("Result", (), {"returncode": 0, "stderr": "", "stdout": ""})()

    monkeypatch.setattr(adapter.subprocess, "run", fake_run)

    result = adapter.transcribe_file(
        audio_file=str(source),
        output_path=str(output_txt),
        language="en",
        model_arch="tiny",
        ffmpeg_path="ffmpeg",
    )

    assert result == str(output_txt.resolve())
    assert output_txt.read_text(encoding="utf-8") == "chunk-1\n"


def test_offload_and_restore_model(monkeypatch, tmp_path):
    adapter.offload_model()
    _FakeTranscriber.calls.clear()
    monkeypatch.setattr(adapter, "_load_moonshine_voice", lambda: _FakeMoonshineVoice)
    monkeypatch.setattr(
        adapter,
        "prepare_audio_for_transcription",
        lambda audio_data, sample_rate, logger, vad_profile=None: PreprocessedAudio(
            audio=np.asarray(audio_data, dtype=np.float32),
            sample_rate=sample_rate,
            chunks=[(0, 1000)],
        ),
    )

    input_wav = tmp_path / "input.wav"
    output_txt = tmp_path / "input.txt"
    _write_wav(input_wav, duration_sec=1.0)

    adapter.transcribe_file(audio_file=str(input_wav), output_path=str(output_txt))
    created_before = _FakeTranscriber.created
    adapter.offload_model()
    adapter.restore_model()

    assert _FakeTranscriber.created == created_before + 1


def test_transcribe_file_processes_multiple_chunks(monkeypatch, tmp_path):
    adapter.offload_model()
    _FakeTranscriber.calls.clear()
    monkeypatch.setattr(adapter, "_load_moonshine_voice", lambda: _FakeMoonshineVoice)
    monkeypatch.setattr(
        adapter,
        "prepare_audio_for_transcription",
        lambda audio_data, sample_rate, logger, vad_profile=None: PreprocessedAudio(
            audio=np.asarray(audio_data, dtype=np.float32),
            sample_rate=sample_rate,
            chunks=[(0, 500), (500, 1000)],
        ),
    )

    input_wav = tmp_path / "input.wav"
    output_txt = tmp_path / "input.txt"
    _write_wav(input_wav, duration_sec=1.0)

    result = adapter.transcribe_file(
        audio_file=str(input_wav),
        output_path=str(output_txt),
        vad_profile="accurate",
    )

    assert result == str(output_txt.resolve())
    assert output_txt.read_text(encoding="utf-8") == "chunk-1\nchunk-2\n"
    assert len(_FakeTranscriber.calls) == 2
