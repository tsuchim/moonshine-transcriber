#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Common adapter entry point for external host applications."""

from moonshine_transcriber.adapter import offload_model, restore_model, set_logger, transcribe_file

__all__ = ["transcribe_file", "offload_model", "restore_model", "set_logger"]
