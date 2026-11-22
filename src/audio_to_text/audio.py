"""Small audio helpers (no ffmpeg needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

SILENT = 0.002  # peak below this (~ -54 dBFS) means nothing was captured


def _read_mono_int16(path: Path) -> tuple[np.ndarray, int]:
    data, rate = sf.read(str(path), dtype="int16", always_2d=True)
    if data.shape[1] > 1:
        data = data.astype(np.int32).mean(axis=1).astype(np.int16)
    else:
        data = data[:, 0]
    return data, rate


def mix_tracks(tracks: list[tuple[Path, float]], out_path: Path, rate: int = 16000) -> None:
    """Mix several tracks (path, start offset in seconds) into one mono WAV for easy playback."""
    pieces: list[tuple[int, np.ndarray]] = []
    for path, offset in tracks:
        data, src_rate = _read_mono_int16(path)
        if src_rate != rate:  # linear resampling is plenty for speech playback
            n = int(len(data) * rate / src_rate)
            data = np.interp(np.linspace(0, len(data) - 1, n), np.arange(len(data)), data).astype(np.int16)
        pieces.append((int(offset * rate), data))

    total = max(start + len(data) for start, data in pieces)
    mix = np.zeros(total, dtype=np.int32)
    for start, data in pieces:
        mix[start:start + len(data)] += data
    sf.write(str(out_path), np.clip(mix, -32768, 32767).astype(np.int16), rate, subtype="PCM_16")


def duration(path: Path) -> float | None:
    """Length in seconds of any audio/video file, or None if it cannot be probed."""
    try:
        return float(sf.info(str(path)).duration)
    except Exception:
        pass
    try:
        import av

        with av.open(str(path)) as container:
            return container.duration / 1_000_000 if container.duration else None
    except Exception:
        return None


def peak_level(path: Path) -> float:
    """Highest absolute sample of a WAV file, 0..1. ~0 means the track is silent."""
    peak = 0.0
    with sf.SoundFile(str(path)) as f:
        for block in f.blocks(blocksize=1 << 16, dtype="float32"):
            peak = max(peak, float(np.abs(block).max()))
    return peak
