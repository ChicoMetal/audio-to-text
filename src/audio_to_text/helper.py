"""Builds (and caches) the Swift ScreenCaptureKit helper that records system audio."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

SOURCE = Path(__file__).parent / "swift" / "sys_audio_recorder.swift"
CACHE_DIR = Path(os.environ.get("A2T_CACHE_DIR", "~/.cache/audio-to-text")).expanduser()
BINARY = CACHE_DIR / "sys-audio-recorder"


class HelperError(RuntimeError):
    pass


def is_built() -> bool:
    return BINARY.exists() and BINARY.stat().st_mtime >= SOURCE.stat().st_mtime


def ensure_built(force: bool = False) -> Path:
    if not force and is_built():
        return BINARY
    swiftc = shutil.which("swiftc")
    if not swiftc:
        raise HelperError("swiftc not found. Install the Xcode command line tools: xcode-select --install")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(
        [swiftc, "-O", "-swift-version", "5", str(SOURCE), "-o", str(BINARY)],
        capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise HelperError(f"Could not compile the system-audio helper:\n{result.stderr}")
    return BINARY
