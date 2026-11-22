"""Start and finish a recording session. Shared by the CLI and the web UI."""

from __future__ import annotations

import shutil

from . import audio, recorder
from .session import Session


def start_recorders(session: Session, system: bool, mic: bool, mic_device: int | str | None = None) -> list:
    """Start the requested recorders. On failure everything is stopped and the session folder removed."""
    recorders: list = []
    try:
        if not (system or mic):
            raise recorder.RecorderError("Nothing to record: enable system audio and/or the microphone.")
        if system:
            rec = recorder.SystemRecorder(session.dir / "system.wav", session.dir / "system.log")
            rec.start()
            recorders.append(rec)
        if mic:
            rec = recorder.MicRecorder(session.dir / "mic.wav", device=mic_device)
            rec.start()
            recorders.append(rec)
    except Exception:
        for rec in recorders:
            rec.stop()
        shutil.rmtree(session.dir, ignore_errors=True)
        raise
    return recorders


def finalize_session(session: Session, recorders: list) -> list[str]:
    """Stop-side bookkeeping: track offsets/levels, a mixed file, metadata. Returns warnings."""
    warnings: list[str] = []
    starts = [r.started_at for r in recorders if r.started_at]
    t0 = min(starts) if starts else 0.0
    for rec in recorders:
        wav = rec.wav_path
        if not wav.exists() or wav.stat().st_size < 1000:
            warnings.append(f"The {rec.name} track recorded nothing.")
            continue
        session.meta["tracks"][rec.name] = {
            "file": wav.name,
            "offset": round((rec.started_at - t0) if rec.started_at else 0.0, 3),
            "peak": round(audio.peak_level(wav), 4),
        }
    tracks = session.tracks
    if not tracks:
        raise recorder.RecorderError("Nothing was recorded.")

    if len(tracks) > 1:
        audio.mix_tracks([(session.track_path(t), tracks[t]["offset"]) for t in tracks], session.dir / "mixed.wav")
    durations = [(audio.duration(session.track_path(t)) or 0.0) + tracks[t]["offset"] for t in tracks]
    session.meta["duration"] = round(max(durations), 1)

    for name, track in tracks.items():
        if track["peak"] < audio.SILENT:
            hint = ("Was anything playing? Check the Screen & System Audio Recording permission of your terminal app."
                    if name == "system" else "Check the input device and the Microphone permission of your terminal app.")
            warnings.append(f"The {name} track is silent. {hint}")
    session.save_meta()
    return warnings
