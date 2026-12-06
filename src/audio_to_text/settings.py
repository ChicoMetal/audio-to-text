"""Small persistent app settings, kept in ~/.config/audio-to-text/settings.json.

Currently one: the ElevenLabs master switch for the web app. It is OFF unless someone turns it on, and any
problem reading the file (missing, corrupt, wrong type) also means OFF: the safe, local-only state.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = "~/.config/audio-to-text/settings.json"


def settings_path() -> Path:
    return Path(os.environ.get("A2T_SETTINGS_FILE") or DEFAULT_PATH).expanduser()


@dataclass(frozen=True)
class Settings:
    elevenlabs_enabled: bool = False


def load(path: Path | None = None) -> Settings:
    try:
        data = json.loads((path or settings_path()).read_text(encoding="utf-8"))
        return Settings(elevenlabs_enabled=isinstance(data, dict) and data.get("elevenlabs_enabled") is True)
    except (OSError, ValueError):
        return Settings()


def save(settings: Settings, path: Path | None = None) -> Path:
    """Write atomically, so a crash can never leave a half-written file."""
    path = path or settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        json.dump({"elevenlabs_enabled": settings.elevenlabs_enabled}, tmp, indent=2)
    Path(tmp.name).replace(path)
    return path
