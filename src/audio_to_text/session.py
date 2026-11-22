"""A *session* is one folder holding the recorded tracks, metadata and transcripts of a meeting."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

META = "meta.json"


def recordings_root(override: str | Path | None = None) -> Path:
    """Where sessions live: --out-dir, $A2T_RECORDINGS_DIR, or ./recordings."""
    raw = override or os.environ.get("A2T_RECORDINGS_DIR") or "recordings"
    return Path(raw).expanduser().resolve()


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text).strip("-")[:60]


class Session:
    def __init__(self, directory: Path):
        self.dir = Path(directory)
        self.meta: dict = {}
        if self.meta_path.exists():
            self.meta = json.loads(self.meta_path.read_text())

    # ---- creation -----------------------------------------------------------------------
    @classmethod
    def create(cls, root: Path, name: str | None = None) -> "Session":
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        directory = root / (f"{stamp}_{_slug(name)}" if name else stamp)
        directory.mkdir(parents=True, exist_ok=False)
        session = cls(directory)
        session.meta = {"created": datetime.now().isoformat(timespec="seconds"), "name": name, "tracks": {}}
        session.save_meta()
        return session

    @classmethod
    def from_audio_file(cls, root: Path, audio: Path) -> "Session":
        """Wrap an existing audio file (e.g. a Zoom/Teams export) so it can be processed."""
        session = cls.create(root, name=audio.stem)
        session.meta["tracks"]["audio"] = {"file": str(audio.resolve()), "offset": 0.0}
        session.save_meta()
        return session

    # ---- paths --------------------------------------------------------------------------
    @property
    def meta_path(self) -> Path:
        return self.dir / META

    @property
    def raw_json(self) -> Path:
        return self.dir / "transcript.raw.json"

    @property
    def raw_md(self) -> Path:
        return self.dir / "transcript.raw.md"

    @property
    def final_json(self) -> Path:
        return self.dir / "transcript.json"

    @property
    def final_md(self) -> Path:
        return self.dir / "transcript.md"

    # ---- tracks -------------------------------------------------------------------------
    @property
    def tracks(self) -> dict[str, dict]:
        return self.meta.get("tracks", {})

    def track_path(self, track: str) -> Path:
        return self.dir / self.tracks[track]["file"]  # absolute "file" values win over self.dir

    def save_meta(self) -> None:
        self.meta_path.write_text(json.dumps(self.meta, indent=2, ensure_ascii=False))


def list_sessions(root: Path) -> list[Session]:
    if not root.exists():
        return []
    dirs = sorted((d for d in root.iterdir() if (d / META).exists()), reverse=True)
    return [Session(d) for d in dirs]


def resolve_target(target: str | None, root: Path) -> Session:
    """`None`/`latest` → newest session; a folder → that session; an audio file → imported session."""
    if target is None or target == "latest":
        sessions = list_sessions(root)
        if not sessions:
            raise FileNotFoundError(f"No sessions found in {root}. Record one with `a2t record`.")
        return sessions[0]

    path = Path(target).expanduser()
    if path.is_dir() and (path / META).exists():
        return Session(path)
    if path.is_file():
        return Session.from_audio_file(root, path)
    if (root / target / META).exists():
        return Session(root / target)
    raise FileNotFoundError(f"'{target}' is not a session folder or an audio file.")
