"""The voice registry over HTTP: privacy properties and each operation."""

import json
import os
import stat
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from audio_to_text import voices
from audio_to_text.session import Session
from audio_to_text.transcript import Segment, load_json, save_json
from test_voices import EMB, SR, tone, vp
from test_web import H, env, wait_done  # noqa: F401  (env is a fixture)


@pytest.fixture(autouse=True)
def tone_voice_model(monkeypatch):
    monkeypatch.setattr(voices, "DEFAULT_EMBEDDER", EMB)          # pitch stands in for "who is speaking"


def voice_session(root, name, pitches=(200, 300), labels=("Maria", "Speaker 2")) -> Session:
    s = Session.create(root, name)
    audio, segs, t = [], [], 0.0
    for _ in range(2):
        for hz, label in zip(pitches, labels):
            audio.append(tone(hz, 4.0))
            segs.append(Segment(t, t + 4.0, "Hello again.", label))
            t += 4.0
    sf.write(s.dir / "system.wav", np.concatenate(audio), SR)
    s.meta["tracks"]["system"] = {"file": "system.wav", "offset": 0.0, "peak": 0.5}
    s.meta["duration"] = t
    s.save_meta()
    save_json(s.raw_json, segs, {"title": "T", "tracks": ["system"], "speakers": list(labels), "speaker_prefix": "Speaker"})
    s.raw_md.write_text("x")
    return s


def post(client, path, **body):
    return client.post(path, headers=H, json=body)


def test_registry_starts_empty_and_the_health_check_counts_people(env):
    client, _, _ = env
    assert client.get("/api/voices").json()["people"] == []
    assert client.get("/api/health").json()["voices"] == {"count": 0, "auto_label": True}


def test_remember_a_voice_and_it_never_exposes_the_voiceprint(env):
    client, root, _ = env
    s = voice_session(root, "a")
    r = post(client, f"/api/sessions/{s.dir.name}/voices/remember", label="Maria")
    assert r.status_code == 200
    person = r.json()["person"]
    assert person["name"] == "Maria" and person["recordings"] == 1
    assert r.json()["session"]["speaker_matches"]["Maria"]["status"] == "confirmed"
    listing = client.get("/api/voices")
    assert listing.json()["people"][0]["name"] == "Maria"
    assert "vec" not in listing.text and "exemplars" not in listing.text and "[0." not in listing.text    # numbers never leave the file
    path = voices.registry_path()
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert client.get("/api/health").json()["voices"]["count"] == 1


def test_remember_needs_the_client_header_and_a_real_speaker(env):
    client, root, _ = env
    s = voice_session(root, "b")
    assert client.post(f"/api/sessions/{s.dir.name}/voices/remember", json={"label": "Maria"}).status_code == 403
    assert post(client, f"/api/sessions/{s.dir.name}/voices/remember", label="Nobody").status_code == 400
    r = post(client, f"/api/sessions/{s.dir.name}/voices/remember", label="Speaker 2")
    assert r.status_code == 400 and "Name this speaker first" in r.json()["detail"]
    assert not voices.registry_path().exists()                                  # a failed attempt stores nothing


def test_a_generic_speaker_can_be_named_and_remembered_in_one_go(env):
    client, root, _ = env
    s = voice_session(root, "c")
    r = post(client, f"/api/sessions/{s.dir.name}/voices/remember", label="Speaker 2", name="Juan")
    assert r.status_code == 200 and r.json()["person"]["name"] == "Juan"
    assert "Juan" in load_json(s.raw_json)[1]["speakers"]


def test_recognise_known_voices_on_an_existing_recording(env):
    client, root, _ = env
    first = voice_session(root, "first")
    post(client, f"/api/sessions/{first.dir.name}/voices/remember", label="Maria")
    later = voice_session(root, "later", labels=("Speaker 1", "Speaker 2"))
    r = post(client, f"/api/sessions/{later.dir.name}/voices/recognize")
    assert r.status_code == 200
    assert r.json()["matches"]["Speaker 1"]["name"] == "Maria" and r.json()["matches"]["Speaker 1"]["status"] == "auto"
    summary = r.json()["session"]
    assert summary["speakers"] == ["Maria", "Speaker 2"] and summary["speaker_matches"]["Maria"]["was"] == "Speaker 1"


def test_accept_dismiss_and_undo_over_http(env):
    client, root, _ = env
    with voices.edit() as reg:
        reg.learn("Maria", vp(200), 10.0)
        reg.learn("Karen", vp(208), 10.0)                                       # sounds nearly like Maria
    s = voice_session(root, "d", pitches=(203, 400), labels=("Speaker 1", "Speaker 2"))
    r = post(client, f"/api/sessions/{s.dir.name}/voices/recognize").json()
    assert r["matches"]["Speaker 1"]["status"] == "suggested"                   # too close to call: asks you

    assert post(client, f"/api/sessions/{s.dir.name}/voices/dismiss", label="Speaker 1").status_code == 200
    assert "Speaker 1" not in client.get(f"/api/sessions/{s.dir.name}").json()["speaker_matches"]

    t = voice_session(root, "e", pitches=(203, 400), labels=("Speaker 1", "Speaker 2"))
    post(client, f"/api/sessions/{t.dir.name}/voices/recognize")
    accepted = post(client, f"/api/sessions/{t.dir.name}/voices/accept", label="Speaker 1")
    assert accepted.status_code == 200 and accepted.json()["person"]["name"] in {"Maria", "Karen"}
    assert post(client, f"/api/sessions/{t.dir.name}/voices/accept", label="Speaker 1").status_code == 400    # nothing left to accept

    clear = voice_session(root, "f", pitches=(300, 400), labels=("Speaker 1", "Speaker 2"))
    with voices.edit() as reg:
        reg.learn("Juan", vp(300), 10.0)
    assert post(client, f"/api/sessions/{clear.dir.name}/voices/recognize").json()["matches"]["Speaker 1"]["status"] == "auto"
    undone = post(client, f"/api/sessions/{clear.dir.name}/voices/undo", label="Juan")
    assert undone.status_code == 200 and undone.json()["restored"] == "Speaker 1"
    assert "Speaker 1" in undone.json()["session"]["speakers"]
    assert post(client, f"/api/sessions/{clear.dir.name}/voices/undo", label="Juan").status_code == 400


def test_manage_people_rename_merge_forget(env):
    client, root, _ = env
    with voices.edit() as reg:
        a = reg.learn("Maria", vp(200), 10.0)
        b = reg.learn("María García", vp(202), 10.0)
        reg.learn("Juan", vp(300), 10.0)
    assert client.patch(f"/api/voices/{a.id}", json={"name": "x"}).status_code == 403                          # header needed
    assert client.patch(f"/api/voices/{a.id}", headers=H, json={"name": "maría garcía"}).status_code == 400     # duplicate name
    assert client.patch(f"/api/voices/{a.id}", headers=H, json={"name": "Mari"}).json()["name"] == "Mari"
    merged = post(client, "/api/voices/merge", ids=[a.id, b.id], name="María García")
    assert merged.status_code == 200 and merged.json()["recordings"] == 2
    names = [p["name"] for p in client.get("/api/voices").json()["people"]]
    assert names == ["Juan", "María García"]
    assert client.delete("/api/voices/" + merged.json()["id"], headers=H).json() == {"forgotten": "María García"}
    assert [p["name"] for p in client.get("/api/voices").json()["people"]] == ["Juan"]
    assert client.delete("/api/voices/nope", headers=H).status_code == 400
    assert post(client, "/api/voices/merge", ids=["only-one", "nope"]).status_code == 400


def test_a_recording_being_processed_is_left_alone(env, monkeypatch):
    client, root, _ = env
    s = voice_session(root, "busy")
    from audio_to_text.web import server
    monkeypatch.setattr(server.pipeline, "transcribe_session", lambda *a, **k: (time.sleep(0.6), ([], {}))[1])
    client.post(f"/api/sessions/{s.dir.name}/process", headers=H, json={"refine": False})
    assert post(client, f"/api/sessions/{s.dir.name}/voices/remember", label="Maria").status_code == 409
    wait_done(client)


def test_auto_label_setting_changes_nothing_else(env):
    client, _, tmp = env
    assert client.put("/api/settings", headers=H, json={}).status_code == 400
    r = client.put("/api/settings", headers=H, json={"speaker_auto_label": False})
    assert r.status_code == 200 and r.json()["speaker_auto_label"] is False and r.json()["elevenlabs_enabled"] is False
    assert client.get("/api/voices").json()["auto_label"] is False and client.get("/api/health").json()["voices"]["auto_label"] is False
    saved = json.loads(Path(os.environ["A2T_SETTINGS_FILE"]).read_text())
    assert saved["speaker_auto_label"] is False and saved["speaker_auto_threshold"] == 0.70      # thresholds untouched


def test_missing_audio_is_explained(env):
    client, root, _ = env
    s = voice_session(root, "gone")
    (s.dir / "system.wav").unlink()
    r = post(client, f"/api/sessions/{s.dir.name}/voices/remember", label="Maria")
    assert r.status_code == 400 and "no longer on disk" in r.json()["detail"]
