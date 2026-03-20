#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Moonshine Voice を使った file transcription 実装。"""
from __future__ import annotations

import importlib
import logging
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any, Optional

from moonshine_transcriber.preprocess import extract_chunk_audio, prepare_audio_for_transcription

_logger = logging.getLogger("moonshine-transcriber")
_state_lock = Lock()
_cached_transcriber: Any = None
_cached_key: Optional[tuple[Any, ...]] = None
_last_config: Optional["AdapterConfig"] = None


def _load_project_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return

    env_path = Path(__file__).resolve().parents[1] / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)


_load_project_dotenv()


@dataclass(frozen=True)
class AdapterConfig:
    language: str = "ja"
    model_arch: Optional[str] = "base"
    model_path: Optional[str] = None
    ffmpeg_path: str = "ffmpeg"
    cache_transcriber: bool = True
    moonshine_options: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_kwargs(cls, kwargs: dict[str, Any]) -> "AdapterConfig":
        moonshine_options = kwargs.get("moonshine_options", {})
        if moonshine_options is None:
            moonshine_options = {}
        if not isinstance(moonshine_options, dict):
            raise RuntimeError("moonshine_options は dict で指定してください")

        return cls(
            language=str(kwargs.get("language") or "ja"),
            model_arch=str(kwargs["model_arch"]) if kwargs.get("model_arch") is not None else "base",
            model_path=str(kwargs["model_path"]) if kwargs.get("model_path") else None,
            ffmpeg_path=str(kwargs.get("ffmpeg_path") or "ffmpeg"),
            cache_transcriber=bool(kwargs.get("cache_transcriber", True)),
            moonshine_options=tuple(
                sorted((str(key), str(value)) for key, value in moonshine_options.items())
            ),
        )

    @property
    def options_dict(self) -> dict[str, str]:
        return dict(self.moonshine_options)


def set_logger(logger: logging.Logger) -> None:
    global _logger
    _logger = logger


def _load_moonshine_voice():
    try:
        return importlib.import_module("moonshine_voice")
    except ImportError as exc:
        raise RuntimeError(
            "moonshine_voice を import できません。"
            " `pip install -r requirements.txt` を実行してください"
        ) from exc


def _normalize_model_arch_name(model_arch: Optional[str]) -> Optional[str]:
    if model_arch is None:
        return None
    value = str(model_arch).strip().lower()
    return value or None


def _model_arch_enum(moonshine_voice, model_arch: Optional[str]):
    name = _normalize_model_arch_name(model_arch)
    if name is None:
        return None
    mapping = {
        "tiny": moonshine_voice.ModelArch.TINY,
        "base": moonshine_voice.ModelArch.BASE,
        "tiny-streaming": moonshine_voice.ModelArch.TINY_STREAMING,
        "base-streaming": moonshine_voice.ModelArch.BASE_STREAMING,
        "small-streaming": moonshine_voice.ModelArch.SMALL_STREAMING,
        "medium-streaming": moonshine_voice.ModelArch.MEDIUM_STREAMING,
    }
    if name not in mapping:
        raise RuntimeError(f"未対応の model_arch です: {model_arch}")
    return mapping[name]


def _infer_model_arch_from_path(model_path: Path, moonshine_voice):
    name = model_path.name.lower()
    if "medium-streaming" in name:
        return moonshine_voice.ModelArch.MEDIUM_STREAMING
    if "small-streaming" in name:
        return moonshine_voice.ModelArch.SMALL_STREAMING
    if "base-streaming" in name:
        return moonshine_voice.ModelArch.BASE_STREAMING
    if "tiny-streaming" in name:
        return moonshine_voice.ModelArch.TINY_STREAMING
    if "base" in name:
        return moonshine_voice.ModelArch.BASE
    if "tiny" in name:
        return moonshine_voice.ModelArch.TINY
    return None


def _resolve_model(config: AdapterConfig):
    moonshine_voice = _load_moonshine_voice()
    model_arch = _model_arch_enum(moonshine_voice, config.model_arch)

    if config.model_path:
        model_path = Path(config.model_path).expanduser().resolve()
        inferred = model_arch or _infer_model_arch_from_path(model_path, moonshine_voice)
        if inferred is None:
            raise RuntimeError(
                "model_path を指定する場合は model_arch も指定してください"
            )
        return str(model_path), inferred

    if config.language == "en" and _normalize_model_arch_name(config.model_arch) in {None, "tiny"}:
        return str(moonshine_voice.get_model_path("tiny-en")), moonshine_voice.ModelArch.TINY

    return moonshine_voice.get_model_for_language(
        wanted_language=config.language,
        wanted_model_arch=model_arch,
    )


def _create_startupinfo():
    startupinfo = None
    creationflags = 0
    if hasattr(subprocess, "STARTUPINFO"):
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return startupinfo, creationflags


def _ensure_wav_input(audio_file: str, ffmpeg_path: str) -> tuple[Path, bool]:
    source = Path(audio_file).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"入力ファイルが見つかりません: {source}")

    if source.suffix.lower() == ".wav":
        return source, False

    fd, temp_path_str = tempfile.mkstemp(prefix="moonshine_transcriber_", suffix=".wav")
    os.close(fd)
    Path(temp_path_str).unlink(missing_ok=True)
    temp_path = Path(temp_path_str)
    startupinfo, creationflags = _create_startupinfo()
    command = [
        ffmpeg_path,
        "-y",
        "-i",
        str(source),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(temp_path),
    ]
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        startupinfo=startupinfo,
        creationflags=creationflags,
    )
    if result.returncode != 0:
        temp_path.unlink(missing_ok=True)
        stderr = (result.stderr or result.stdout or "").strip()
        raise RuntimeError(f"ffmpeg 変換に失敗しました: {stderr}")

    return temp_path, True


def _get_transcriber(config: AdapterConfig):
    global _cached_transcriber, _cached_key, _last_config

    key = (
        config.language,
        config.model_arch,
        config.model_path,
        config.ffmpeg_path,
        config.moonshine_options,
    )
    _last_config = config

    with _state_lock:
        if config.cache_transcriber and _cached_transcriber is not None and _cached_key == key:
            return _cached_transcriber

        if _cached_transcriber is not None:
            try:
                _cached_transcriber.close()
            except Exception:
                pass
            _cached_transcriber = None
            _cached_key = None

        moonshine_voice = _load_moonshine_voice()
        model_path, model_arch = _resolve_model(config)
        _logger.info(f"Moonshine model をロードします: language={config.language}, model_path={model_path}")
        transcriber = moonshine_voice.Transcriber(
            model_path=model_path,
            model_arch=model_arch,
            options=config.options_dict or None,
        )

        if config.cache_transcriber:
            _cached_transcriber = transcriber
            _cached_key = key

        return transcriber


def _extract_transcript_text(transcript) -> str:
    lines = []
    for line in getattr(transcript, "lines", []):
        text = str(getattr(line, "text", "") or "").strip()
        if text:
            lines.append(text)

    body = "\n".join(lines).strip()
    if body:
        return body

    fallback = str(getattr(transcript, "text", "") or "").strip()
    return fallback


def _render_text(parts: list[str], header: Optional[str]) -> str:
    body = "\n".join(part for part in parts if part).strip()
    if header and body:
        return f"{header.rstrip()}\n\n{body}\n"
    if header:
        return f"{header.rstrip()}\n"
    if body:
        return f"{body}\n"
    return ""


def transcribe_file(
    audio_file: str,
    output_path: str,
    prompt: Optional[str] = None,
    header: Optional[str] = None,
    vad_profile: Optional[str] = None,
    **kwargs,
) -> str:
    config = AdapterConfig.from_kwargs(kwargs)
    output_file = Path(output_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if prompt:
        _logger.debug("Moonshine backend では prompt は未使用です")

    temp_wav: Optional[Path] = None
    cleanup_wav = False
    try:
        wav_file, cleanup_wav = _ensure_wav_input(audio_file, config.ffmpeg_path)
        temp_wav = wav_file if cleanup_wav else None

        moonshine_voice = _load_moonshine_voice()
        audio_data, sample_rate = moonshine_voice.load_wav_file(str(wav_file))
        prepared = prepare_audio_for_transcription(
            audio_data=audio_data,
            sample_rate=sample_rate,
            logger=_logger,
            vad_profile=vad_profile or "auto",
        )
        transcriber = _get_transcriber(config)

        parts: list[str] = []
        total_chunks = len(prepared.chunks)
        next_threshold = 20 if total_chunks else 100
        for index in range(total_chunks):
            pct = (index + 1) * 100.0 / total_chunks
            is_last = index == total_chunks - 1
            if is_last or pct >= next_threshold:
                pct_display = 100 if is_last else int(pct)
                _logger.info(f"[PROGRESS] Moonshine進捗: {pct_display}% (チャンク {index + 1}/{total_chunks})")
                if not is_last:
                    next_threshold = min((int(pct // 20) + 1) * 20, 100)

            chunk_audio = extract_chunk_audio(prepared, index)
            if chunk_audio.size < 100:
                continue

            transcript = transcriber.transcribe_without_streaming(
                chunk_audio.tolist(),
                sample_rate=sample_rate,
            )
            part = _extract_transcript_text(transcript)
            if part:
                parts.append(part)

        output_file.write_text(_render_text(parts, header), encoding="utf-8")
        return str(output_file)
    finally:
        if cleanup_wav and temp_wav is not None:
            temp_wav.unlink(missing_ok=True)


def offload_model() -> None:
    global _cached_transcriber, _cached_key
    with _state_lock:
        if _cached_transcriber is not None:
            try:
                _cached_transcriber.close()
            except Exception:
                pass
        _cached_transcriber = None
        _cached_key = None


def restore_model() -> None:
    if _last_config is None:
        return
    _get_transcriber(_last_config)
