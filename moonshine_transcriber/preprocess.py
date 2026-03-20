#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Moonshine 向けの前処理パイプライン。"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

try:
    import webrtcvad  # type: ignore
except Exception:
    webrtcvad = None  # type: ignore

try:
    from pydub import AudioSegment  # type: ignore
    from pydub.silence import detect_nonsilent  # type: ignore
except Exception:
    AudioSegment = None  # type: ignore
    detect_nonsilent = None  # type: ignore


EDGE_PAD_MS = 500
LONG_SEG_THRESHOLD_MS = 20000
SPLIT_CHUNK_MS = 15000
SPLIT_STEP_MS = 12000
MIN_CHUNK_MS = 500
JOIN_GAP_MS = 300
MAX_CHUNK_MS = 25000
TARGET_RMS = 0.1
MAX_CHUNK_GAIN = 10.0


@dataclass(frozen=True)
class PreprocessedAudio:
    audio: np.ndarray
    sample_rate: int
    chunks: list[tuple[int, int]]


def _normalize_audio_array(audio_data: Sequence[float]) -> np.ndarray:
    audio = np.asarray(audio_data, dtype=np.float32).reshape(-1)
    if audio.size <= 0:
        return audio
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    rms = float(np.sqrt(np.mean(audio**2)))
    if rms > 0:
        audio = np.clip(audio * (TARGET_RMS / rms), -1.0, 1.0)
    return audio.astype(np.float32, copy=False)


def _normalize_chunk_audio(chunk_audio: np.ndarray) -> np.ndarray:
    chunk_audio = np.nan_to_num(chunk_audio, nan=0.0, posinf=1.0, neginf=-1.0)
    rms = float(np.sqrt(np.mean(chunk_audio**2)))
    if rms > 0:
        gain = min(TARGET_RMS / rms, MAX_CHUNK_GAIN)
        chunk_audio = np.clip(chunk_audio * gain, -1.0, 1.0)
    return chunk_audio.astype(np.float32, copy=False)


def _merge_ranges_ms(ranges: list[tuple[int, int]], gap_ms: int = 100) -> list[tuple[int, int]]:
    if not ranges:
        return []

    ranges_sorted = sorted(ranges, key=lambda item: (item[0], item[1]))
    merged: list[tuple[int, int]] = []
    cur_start, cur_end = ranges_sorted[0]
    for start_ms, end_ms in ranges_sorted[1:]:
        if start_ms <= cur_end + gap_ms:
            cur_end = max(cur_end, end_ms)
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = start_ms, end_ms
    merged.append((cur_start, cur_end))
    return merged


def _ranges_intersection_ms(
    left: list[tuple[int, int]],
    right: list[tuple[int, int]],
) -> int:
    if not left or not right:
        return 0

    left_sorted = sorted(left)
    right_sorted = sorted(right)
    left_index = 0
    right_index = 0
    total = 0

    while left_index < len(left_sorted) and right_index < len(right_sorted):
        left_start, left_end = left_sorted[left_index]
        right_start, right_end = right_sorted[right_index]
        overlap_start = max(left_start, right_start)
        overlap_end = min(left_end, right_end)
        if overlap_end > overlap_start:
            total += overlap_end - overlap_start
        if left_end <= right_end:
            left_index += 1
        else:
            right_index += 1
    return total


def _ranges_total_ms(ranges: list[tuple[int, int]]) -> int:
    return sum(max(0, end_ms - start_ms) for start_ms, end_ms in _merge_ranges_ms(ranges, gap_ms=0))


def _webrtcvad_ranges_ms(
    audio: np.ndarray,
    sample_rate: int,
    aggressiveness: int = 2,
    frame_ms: int = 30,
    padding_ms: int = 300,
    start_ratio: float = 0.9,
    end_ratio: float = 0.9,
) -> list[tuple[int, int]]:
    if webrtcvad is None:
        raise RuntimeError("webrtcvad が利用できません")
    if sample_rate not in {8000, 16000, 32000, 48000}:
        raise ValueError(f"webrtcvad unsupported sample rate: {sample_rate}")
    if frame_ms not in {10, 20, 30}:
        raise ValueError(f"webrtcvad unsupported frame_ms: {frame_ms}")

    total_samples = int(audio.shape[0])
    if total_samples <= 0:
        return []

    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    bytes_per_frame = int(sample_rate * frame_ms / 1000) * 2
    if bytes_per_frame <= 0:
        return []

    pcm_bytes = pcm.tobytes()
    frame_count = len(pcm_bytes) // bytes_per_frame
    if frame_count <= 0:
        return []

    vad = webrtcvad.Vad(int(aggressiveness))  # type: ignore[union-attr]
    padding_frames = max(1, int(round(padding_ms / frame_ms)))
    start_trigger = int(np.ceil(padding_frames * start_ratio))
    end_trigger = int(np.ceil(padding_frames * end_ratio))

    ring: list[bool] = []
    segments: list[tuple[int, int]] = []
    in_segment = False
    segment_start_frame = 0

    for index in range(frame_count):
        frame = pcm_bytes[index * bytes_per_frame : (index + 1) * bytes_per_frame]
        is_speech = vad.is_speech(frame, sample_rate)  # type: ignore[union-attr]

        ring.append(bool(is_speech))
        if len(ring) > padding_frames:
            ring.pop(0)

        if not in_segment:
            if len(ring) == padding_frames and sum(ring) >= start_trigger:
                in_segment = True
                segment_start_frame = max(0, index - padding_frames + 1)
                ring.clear()
        else:
            if len(ring) == padding_frames and (padding_frames - sum(ring)) >= end_trigger:
                segment_end_frame = max(segment_start_frame, index - padding_frames + 1)
                start_ms = int(segment_start_frame * frame_ms)
                end_ms = int(segment_end_frame * frame_ms)
                if end_ms > start_ms:
                    segments.append((start_ms, end_ms))
                in_segment = False
                ring.clear()

    if in_segment:
        start_ms = int(segment_start_frame * frame_ms)
        end_ms = int(frame_count * frame_ms)
        if end_ms > start_ms:
            segments.append((start_ms, end_ms))

    return segments


def _webrtcvad_calibrate_aggressiveness(audio: np.ndarray, sample_rate: int, cap_sec: int = 3600) -> int:
    if webrtcvad is None or audio.size <= 0:
        return 2

    max_samples = int(sample_rate * max(1, cap_sec))
    sample = audio[: min(int(audio.shape[0]), max_samples)]
    if sample.size <= 0:
        return 2

    results: dict[int, list[tuple[int, int]]] = {}
    for aggressiveness in (1, 2, 3):
        results[aggressiveness] = _webrtcvad_ranges_ms(
            sample,
            sample_rate=sample_rate,
            aggressiveness=aggressiveness,
            frame_ms=30,
            padding_ms=300,
        )

    scores: dict[int, float] = {}
    for aggressiveness in (1, 2, 3):
        ratios: list[float] = []
        for other in (1, 2, 3):
            if other == aggressiveness:
                continue
            intersection = _ranges_intersection_ms(results[aggressiveness], results[other])
            union = (
                _ranges_total_ms(results[aggressiveness])
                + _ranges_total_ms(results[other])
                - intersection
            )
            ratios.append(1.0 if union <= 0 else intersection / union)
        scores[aggressiveness] = sum(ratios) / max(1, len(ratios))

    best = max(scores.items(), key=lambda item: item[1])[0]
    if scores.get(2, 0.0) == scores.get(best, 0.0):
        return 2
    return int(best)


def _webrtcvad_in_chunks(
    audio: np.ndarray,
    sample_rate: int,
    logger: logging.Logger,
    chunk_count: int = 5,
    overlap_ms: int = 300,
    aggressiveness: Optional[int] = None,
) -> list[tuple[int, int]]:
    if webrtcvad is None:
        raise RuntimeError("webrtcvad が利用できません")

    chosen_aggressiveness = (
        aggressiveness
        if aggressiveness is not None
        else _webrtcvad_calibrate_aggressiveness(audio, sample_rate=sample_rate)
    )
    logger.debug(f"WebRTC VAD aggressiveness(auto)={chosen_aggressiveness}")

    total_samples = int(audio.shape[0])
    if total_samples <= 0:
        return []

    if chunk_count <= 1 or total_samples < sample_rate * 60:
        chunk_count = 1

    overlap_samples = int(overlap_ms * sample_rate / 1000)
    chunk_length = int(np.ceil(total_samples / chunk_count))
    ranges: list[tuple[int, int]] = []

    for index in range(chunk_count):
        base_start = index * chunk_length
        base_end = min(total_samples, (index + 1) * chunk_length)
        if base_start >= base_end:
            break

        chunk_start = max(0, base_start - overlap_samples)
        chunk_end = min(total_samples, base_end + overlap_samples)
        chunk_audio = audio[chunk_start:chunk_end]

        local_ranges = _webrtcvad_ranges_ms(
            chunk_audio,
            sample_rate=sample_rate,
            aggressiveness=chosen_aggressiveness,
            frame_ms=30,
            padding_ms=300,
        )
        offset_ms = int(chunk_start * 1000 / sample_rate)
        for start_ms, end_ms in local_ranges:
            ranges.append((start_ms + offset_ms, end_ms + offset_ms))

        pct = 100 if chunk_count == 1 else int(round((index + 1) * 100 / chunk_count))
        logger.info(f"[PROGRESS] VAD進捗: {pct}% ({index + 1}/{chunk_count})")

    return _merge_ranges_ms(ranges, gap_ms=150)


def _pydub_vad_in_chunks(
    audio: np.ndarray,
    sample_rate: int,
    logger: logging.Logger,
    chunk_count: int = 5,
    overlap_ms: int = 300,
    min_silence_len: int = 400,
    silence_thresh: int = -50,
    seek_step: int = 25,
) -> list[tuple[int, int]]:
    if AudioSegment is None or detect_nonsilent is None:
        raise RuntimeError("pydub が利用できません")

    total_samples = int(audio.shape[0])
    if total_samples <= 0:
        return []

    if chunk_count <= 1 or total_samples < sample_rate * 60:
        chunk_count = 1

    overlap_samples = int(overlap_ms * sample_rate / 1000)
    chunk_length = int(np.ceil(total_samples / chunk_count))
    ranges: list[tuple[int, int]] = []

    for index in range(chunk_count):
        base_start = index * chunk_length
        base_end = min(total_samples, (index + 1) * chunk_length)
        if base_start >= base_end:
            break

        chunk_start = max(0, base_start - overlap_samples)
        chunk_end = min(total_samples, base_end + overlap_samples)
        chunk_audio = audio[chunk_start:chunk_end]
        pcm = (np.clip(chunk_audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        segment = AudioSegment(
            data=pcm.tobytes(),
            sample_width=2,
            frame_rate=sample_rate,
            channels=1,
        )
        local_ranges = detect_nonsilent(
            segment,
            min_silence_len=min_silence_len,
            silence_thresh=silence_thresh,
            seek_step=seek_step,
        )
        offset_ms = int(chunk_start * 1000 / sample_rate)
        for start_ms, end_ms in local_ranges:
            if end_ms > start_ms:
                ranges.append((int(start_ms) + offset_ms, int(end_ms) + offset_ms))

        pct = 100 if chunk_count == 1 else int(round((index + 1) * 100 / chunk_count))
        logger.info(f"[PROGRESS] VAD進捗: {pct}% ({index + 1}/{chunk_count})")

    return _merge_ranges_ms(ranges, gap_ms=150)


def _select_vad_backends(vad_profile: Optional[str]) -> list[str]:
    profile = (vad_profile or "auto").strip().lower()
    if profile == "fast":
        return ["webrtcvad", "pydub"]
    if profile == "accurate":
        return ["webrtcvad", "pydub"]
    return ["webrtcvad", "pydub"]


def _run_vad_backend(
    name: str,
    audio: np.ndarray,
    sample_rate: int,
    logger: logging.Logger,
    chunk_count: int,
) -> Optional[list[tuple[int, int]]]:
    try:
        if name == "webrtcvad":
            ranges = _webrtcvad_in_chunks(
                audio,
                sample_rate=sample_rate,
                logger=logger,
                chunk_count=chunk_count,
                overlap_ms=300,
                aggressiveness=None,
            )
            logger.info(f"[PROGRESS] WebRTC VAD 完了: {len(ranges)} セグメント検出")
            return ranges
        if name == "pydub":
            ranges = _pydub_vad_in_chunks(
                audio,
                sample_rate=sample_rate,
                logger=logger,
                chunk_count=chunk_count,
                overlap_ms=300,
                min_silence_len=400,
                silence_thresh=-50,
                seek_step=25,
            )
            logger.info(f"[PROGRESS] pydub VAD 完了: {len(ranges)} セグメント検出")
            return ranges
        raise ValueError(f"unknown VAD backend: {name}")
    except Exception as exc:
        logger.warning(f"[PROGRESS] VAD失敗: {name} -> フォールバック ({type(exc).__name__}: {exc})")
        return None


def _pad_edge_ranges(ranges: list[tuple[int, int]], audio_length_ms: int) -> list[tuple[int, int]]:
    if not ranges:
        return []
    padded = list(ranges)
    first_start, first_end = padded[0]
    last_start, last_end = padded[-1]
    padded[0] = (max(0, first_start - EDGE_PAD_MS), first_end)
    if len(padded) == 1:
        padded[0] = (padded[0][0], min(audio_length_ms, first_end + EDGE_PAD_MS))
    else:
        padded[-1] = (last_start, min(audio_length_ms, last_end + EDGE_PAD_MS))
    return padded


def _split_long_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    processed: list[tuple[int, int]] = []
    for start_ms, end_ms in ranges:
        duration = end_ms - start_ms
        if duration > LONG_SEG_THRESHOLD_MS:
            pos = start_ms
            while pos < end_ms:
                seg_end = min(pos + SPLIT_CHUNK_MS, end_ms)
                if seg_end - pos >= MIN_CHUNK_MS:
                    processed.append((pos, seg_end))
                pos += SPLIT_STEP_MS
        else:
            processed.append((start_ms, end_ms))
    return processed


def _merge_chunks(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    chunks: list[tuple[int, int]] = []
    cur_start = -1
    cur_end = -1

    for start_ms, end_ms in ranges:
        if cur_start < 0:
            cur_start, cur_end = start_ms, end_ms
            continue

        gap_ms = start_ms - cur_end
        merged_end = max(cur_end, end_ms)
        merged_span = merged_end - cur_start
        if gap_ms <= JOIN_GAP_MS and merged_span <= MAX_CHUNK_MS:
            cur_end = merged_end
        else:
            chunks.append((cur_start, cur_end))
            cur_start, cur_end = start_ms, end_ms

    if cur_start >= 0:
        chunks.append((cur_start, cur_end))
    return chunks


def prepare_audio_for_transcription(
    audio_data: Sequence[float],
    sample_rate: int,
    logger: logging.Logger,
    vad_profile: Optional[str] = None,
) -> PreprocessedAudio:
    audio = _normalize_audio_array(audio_data)
    if audio.size <= 0:
        return PreprocessedAudio(audio=audio, sample_rate=sample_rate, chunks=[])

    audio_duration_sec = float(audio.shape[0]) / float(sample_rate)
    audio_length_ms = int(audio_duration_sec * 1000)
    vad_chunk_count = max(1, int(audio_duration_sec // 3600))

    chunks: list[tuple[int, int]] = []
    for backend in _select_vad_backends(vad_profile):
        detected = _run_vad_backend(
            backend,
            audio=audio,
            sample_rate=sample_rate,
            logger=logger,
            chunk_count=vad_chunk_count,
        )
        if detected is not None:
            chunks = detected
            break

    if not chunks and audio_length_ms > 0:
        logger.warning("[PROGRESS] 警告: 利用可能なVADが無いため全区間をMoonshineへ渡します")
        chunks = [(0, audio_length_ms)]

    chunks = _pad_edge_ranges(chunks, audio_length_ms=audio_length_ms)
    chunks = _split_long_ranges(chunks)
    chunks = _merge_chunks(chunks)
    if not chunks and audio_length_ms > 0:
        chunks = [(0, audio_length_ms)]

    total_speech_sec = sum((end_ms - start_ms) / 1000 for start_ms, end_ms in chunks)
    logger.info(
        f"[PROGRESS] 前処理完了: チャンク数={len(chunks)} / 音声合計={total_speech_sec:.1f}秒 / Moonshine推論開始"
    )
    return PreprocessedAudio(audio=audio, sample_rate=sample_rate, chunks=chunks)


def extract_chunk_audio(
    preprocessed: PreprocessedAudio,
    chunk_idx: int,
) -> np.ndarray:
    if chunk_idx >= len(preprocessed.chunks):
        return np.zeros(0, dtype=np.float32)

    start_ms, end_ms = preprocessed.chunks[chunk_idx]
    start_sample = max(0, int(start_ms * preprocessed.sample_rate / 1000))
    end_sample = min(
        int(preprocessed.audio.shape[0]),
        int(end_ms * preprocessed.sample_rate / 1000),
    )
    if end_sample <= start_sample:
        return np.zeros(0, dtype=np.float32)

    chunk_audio = preprocessed.audio[start_sample:end_sample].copy()
    if chunk_audio.size <= 0:
        return np.zeros(0, dtype=np.float32)
    return _normalize_chunk_audio(chunk_audio)


__all__ = [
    "PreprocessedAudio",
    "extract_chunk_audio",
    "prepare_audio_for_transcription",
]
