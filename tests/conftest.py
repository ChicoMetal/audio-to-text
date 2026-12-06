"""Test isolation: no test may read the real .env (it holds a live API key), the real dictionary, or the network."""

import os

import pytest

from audio_to_text import elevenlabs


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    elevenlabs._AVAILABLE.clear()      # learned model availability must not leak between tests
    for key in [k for k in os.environ if k.startswith("ELEVENLABS_")]:
        monkeypatch.delenv(key)
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("")
    monkeypatch.setenv("A2T_ENV_FILE", str(empty_env))                      # found first → real .env files are ignored
    monkeypatch.setenv("A2T_DICTIONARY", str(tmp_path / "no-dictionary.txt"))
    monkeypatch.setenv("A2T_SETTINGS_FILE", str(tmp_path / "no-settings.json"))   # → every switch starts OFF
    monkeypatch.setenv("A2T_SPEAKERS_FILE", str(tmp_path / "no-voices.json"))      # → nobody is "known" unless a test says so
    monkeypatch.setenv("ELEVENLABS_BASE_URL", "http://127.0.0.1:9")          # a closed local port: stray calls fail fast
