"""Small persistent app settings, kept in ~/.config/audio-to-text/settings.json.

Currently one: the ElevenLabs master switch for the web app. It is OFF unless someone turns it on, and any
problem reading the file (missing, corrupt, wrong type) also means OFF: the safe, local-only state.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_PATH = "~/.config/audio-to-text/settings.json"


def settings_path() -> Path:
    return Path(os.environ.get("A2T_SETTINGS_FILE") or DEFAULT_PATH).expanduser()


@dataclass(frozen=True)
class Settings:
    elevenlabs_enabled: bool = False
    # Voice recognition (see voices.py). Scores are cosine similarities between voiceprints, 0..1.
    speaker_auto_label: bool = True          # label confident matches automatically (False = only suggest them)
    speaker_auto_threshold: float = 0.70     # at least this similar AND ahead of the runner-up by the margin → automatic
    speaker_suggest_threshold: float = 0.50  # at least this similar → "sounds like Maria?" for you to confirm
    speaker_margin: float = 0.12             # how far ahead of the second-best person an automatic match must be
    speaker_min_consistency: float = 0.75    # share of the speaker's speech that must individually match: guards against one 'speaker' being two people


def _number(data: dict, key: str, default: float, low: float = 0.0, high: float = 1.0) -> float:
    value = data.get(key)
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high else default


def load(path: Path | None = None) -> Settings:
    """Anything missing or invalid falls back to the safe default (ElevenLabs off, conservative thresholds)."""
    try:
        data = json.loads((path or settings_path()).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return Settings()
        d = Settings()
        auto = data.get("speaker_auto_label")
        suggest = _number(data, "speaker_suggest_threshold", d.speaker_suggest_threshold)
        automatic = _number(data, "speaker_auto_threshold", d.speaker_auto_threshold)
        if suggest > automatic:                                  # inconsistent: ignore both
            suggest, automatic = d.speaker_suggest_threshold, d.speaker_auto_threshold
        return Settings(
            elevenlabs_enabled=data.get("elevenlabs_enabled") is True,
            speaker_auto_label=auto if isinstance(auto, bool) else d.speaker_auto_label,
            speaker_auto_threshold=automatic,
            speaker_suggest_threshold=suggest,
            speaker_margin=_number(data, "speaker_margin", d.speaker_margin),
            speaker_min_consistency=_number(data, "speaker_min_consistency", d.speaker_min_consistency),
        )
    except (OSError, ValueError):
        return Settings()


def save(settings: Settings, path: Path | None = None) -> Path:
    """Write atomically, so a crash can never leave a half-written file."""
    path = path or settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(asdict(settings), tmp, indent=2)
    Path(tmp.name).replace(path)
    return path
