"""Recorders for system audio (Swift helper) and the microphone (sounddevice)."""

from __future__ import annotations

import queue
import signal
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf

from . import helper

SAMPLE_RATE = 16000  # what Whisper wants; keeps files small


class RecorderError(RuntimeError):
    pass


class SystemRecorder:
    """Everything the Mac plays (Zoom, Teams, Meet in a browser...), via ScreenCaptureKit."""

    name = "system"

    def __init__(self, wav_path: Path, log_path: Path, sample_rate: int = SAMPLE_RATE):
        self.wav_path, self.log_path, self.sample_rate = wav_path, log_path, sample_rate
        self.started_at: float | None = None  # unix time of first audio buffer
        self.peak = 0.0
        self._level = 0.0
        self._proc: subprocess.Popen | None = None
        self._ready = threading.Event()

    def start(self, timeout: float = 20.0) -> None:
        binary = helper.ensure_built()
        log = open(self.log_path, "wb")
        self._proc = subprocess.Popen(
            [str(binary), "--output", str(self.wav_path), "--sample-rate", str(self.sample_rate)],
            stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1,
            start_new_session=True,  # Ctrl+C in the terminal must not hit it; we stop it ourselves
        )
        log.close()
        threading.Thread(target=self._read_stdout, daemon=True).start()

        deadline = time.monotonic() + timeout
        while not self._ready.is_set():
            if self._proc.poll() is not None:
                raise RecorderError(self._failure_message())
            if time.monotonic() > deadline:
                self.stop()
                raise RecorderError("Timed out starting system audio capture. " + self._failure_message())
            time.sleep(0.05)

    def _read_stdout(self) -> None:
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            kind, _, value = line.strip().partition(" ")
            if kind == "READY":
                self._ready.set()
            elif kind == "STARTED":
                self.started_at = float(value)
            elif kind == "LEVEL":
                self._level = float(value)
                self.peak = max(self.peak, self._level)

    def _failure_message(self) -> str:
        text = self.log_path.read_text(errors="replace") if self.log_path.exists() else ""
        errors = [ln[len("ERROR: "):] for ln in text.splitlines() if ln.startswith("ERROR: ")]
        message = errors[-1] if errors else text.strip()[-500:] or "unknown error"
        if self._proc and self._proc.returncode == 2:
            message += (
                "\nGrant your terminal app access in System Settings > Privacy & Security > "
                "Screen & System Audio Recording, then fully quit and reopen the terminal."
            )
        return message

    def take_level(self) -> float:
        return self._level

    def is_alive(self) -> bool:
        return bool(self._proc and self._proc.poll() is None)

    def stop(self) -> None:
        if self._proc and self._proc.poll() is None:
            self._proc.send_signal(signal.SIGINT)
            try:
                self._proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._proc.kill()


class MicRecorder:
    """Microphone input as its own track, so it can be labelled as "you" in the transcript."""

    name = "mic"

    def __init__(self, wav_path: Path, device: int | str | None = None, sample_rate: int = SAMPLE_RATE):
        self.wav_path, self.device, self.sample_rate = wav_path, device, sample_rate
        self.started_at: float | None = None
        self.peak = 0.0
        self.overflows = 0
        self._level = 0.0
        self._queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._stream: sd.InputStream | None = None
        self._writer: threading.Thread | None = None

    def start(self) -> None:
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="int16",
                device=self.device, callback=self._callback,
            )
        except Exception as exc:  # PortAudioError, ValueError for a bad device...
            raise RecorderError(f"Could not open the microphone: {exc}") from exc
        self._writer = threading.Thread(target=self._write_loop, daemon=True)
        self._writer.start()
        self._stream.start()

    def _callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if self.started_at is None:
            self.started_at = time.time()
        if status.input_overflow:
            self.overflows += 1
        peak = float(np.abs(indata).max()) / 32768.0
        self._level = max(self._level, peak)
        self.peak = max(self.peak, peak)
        self._queue.put(indata.copy())

    def _write_loop(self) -> None:
        with sf.SoundFile(str(self.wav_path), "w", self.sample_rate, 1, subtype="PCM_16") as f:
            while (block := self._queue.get()) is not None:
                f.write(block)

    def take_level(self) -> float:
        level, self._level = self._level, 0.0
        return level

    def is_alive(self) -> bool:
        return bool(self._stream and self._stream.active)

    def stop(self) -> None:
        if self._stream:
            self._stream.stop()
            self._stream.close()
        self._queue.put(None)
        if self._writer:
            self._writer.join(timeout=10)


def list_input_devices(refresh: bool = False) -> list[dict]:
    """Microphones. `refresh=True` re-scans (picks up headsets plugged in later); never use while recording."""
    if refresh:
        try:
            sd._terminate()
            sd._initialize()
        except Exception:
            pass
    default = sd.default.device[0]
    return [
        {"index": i, "name": d["name"], "channels": d["max_input_channels"],
         "rate": int(d["default_samplerate"]), "default": i == default}
        for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0
    ]
