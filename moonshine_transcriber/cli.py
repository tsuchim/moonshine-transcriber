#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CLI entry point."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from moonshine_transcriber.adapter import transcribe_file


def _decode_newlines(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    return value.replace("\\n", "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transcribe local audio/video files with Moonshine Voice")
    parser.add_argument("audio_files", nargs="+", help="Input audio or video files")
    parser.add_argument("--output", "-o", help="Output text file path (single input only)")
    parser.add_argument("--prompt", "-p", help="Compatibility argument. Accepted but not used by Moonshine backend.")
    parser.add_argument("--header", "-H", help="Header text to prepend to the output file. Use \\n for line breaks.")
    parser.add_argument(
        "--vad-profile",
        default="auto",
        choices=["auto", "fast", "accurate"],
        help="Voice activity detection profile for preprocessing",
    )
    parser.add_argument("--language", default="ja", help="Language code passed to Moonshine model selection")
    parser.add_argument(
        "--model-arch",
        default="base",
        choices=["tiny", "base", "tiny-streaming", "base-streaming", "small-streaming", "medium-streaming"],
        help="Moonshine model architecture",
    )
    parser.add_argument("--model-path", help="Explicit Moonshine model directory path")
    parser.add_argument("--ffmpeg-path", default="ffmpeg", help="ffmpeg executable path")
    parser.add_argument(
        "--moonshine-option",
        action="append",
        default=[],
        help="Moonshine transcriber option in key=value form. Repeatable.",
    )
    return parser


def _parse_options(values: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise SystemExit(f"--moonshine-option は key=value 形式で指定してください: {value}")
        key, raw_value = value.split("=", 1)
        parsed[key] = raw_value
    return parsed


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.output and len(args.audio_files) > 1:
        parser.error("--output は単一ファイル時のみ指定できます")

    options = _parse_options(args.moonshine_option)
    header = _decode_newlines(args.header)

    for index, audio_file in enumerate(args.audio_files):
        output_path = args.output or str(Path(audio_file).with_suffix(".txt"))
        if len(args.audio_files) > 1 and args.output:
            parser.error("--output は複数ファイルと併用できません")

        transcript_path = transcribe_file(
            audio_file=audio_file,
            output_path=output_path,
            prompt=args.prompt,
            header=header,
            vad_profile=args.vad_profile,
            language=args.language,
            model_arch=args.model_arch,
            model_path=args.model_path,
            ffmpeg_path=args.ffmpeg_path,
            moonshine_options=options,
        )
        print(transcript_path)

    return 0
