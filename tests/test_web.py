import json
import time

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from audio_to_text import recording as recording_module
from audio_to_text.session import Session
from audio_to_text.transcript import Segment, save_json
from audio_to_text.web import server

H = {"X-A2T-Client": "test"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(server.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    (tmp_path / "home").mkdir()
    root = tmp_path / "rec"
    root.mkdir()
    app = server.create_app(root, extra_hosts=("testserver",), dictionary_path=tmp_path / "cfg" / "dictionary.txt")
    with TestClient(app) as client:
        yield client, root, tmp_path


def make_session(root, name="weekly", transcript=True) -> Session:
    s = Session.create(root, name)
    sf.write(s.dir / "system.wav", (np.sin(np.arange(32000) / 20) * 8000).astype(np.int16), 16000)
    s.meta["tracks"]["system"] = {"file": "system.wav", "offset": 0.0, "peak": 0.25}
    s.meta["duration"] = 2.0
    s.save_meta()
    if transcript:
        segs = [Segment(0, 1, "Hello there.", "Speaker 1"), Segment(1, 2, "Hi!", "Speaker 2")]
        save_json(s.raw_json, segs, {"title": "T", "tracks": ["system"], "speakers": ["Speaker 1", "Speaker 2"],
                                     "language": "en", "duration": 2.0})
        s.raw_md.write_text("# T\n")
    return s


def test_sessions_listing_and_detail(env):
    client, root, _ = env
    s = make_session(root)
    rows = client.get("/api/sessions").json()
    assert [r["id"] for r in rows] == [s.dir.name]
    assert rows[0]["status"] == "transcribed" and rows[0]["speakers"] == ["Speaker 1", "Speaker 2"]
    assert client.get(f"/api/sessions/{s.dir.name}/transcript").json()["segments"][0]["text"] == "Hello there."


def test_audio_supports_range_requests(env):
    client, root, _ = env
    s = make_session(root)
    r = client.get(f"/api/sessions/{s.dir.name}/audio", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100


def test_rejects_foreign_host_and_missing_client_header(env):
    client, root, _ = env
    assert client.get("/api/status", headers={"Host": "evil.example.com"}).status_code == 400  # DNS rebinding
    assert client.post("/api/jobs/cancel").status_code == 403                                  # no client header
    assert client.post("/api/jobs/cancel", headers=H).status_code == 200


@pytest.mark.parametrize("bad", ["..", ".hidden", "a%2F..%2Fb", "does-not-exist"])
def test_session_ids_cannot_escape_the_recordings_folder(env, bad):
    client, root, tmp = env
    (tmp / "outside").mkdir()
    (tmp / "outside" / "meta.json").write_text("{}")
    assert client.get(f"/api/sessions/{bad}").status_code == 404


def test_rename_speakers_merge_and_validation(env):
    client, root, _ = env
    s = make_session(root)
    r = client.post(f"/api/sessions/{s.dir.name}/rename-speakers", headers=H,
                    json={"mapping": {"Speaker 1": "Maria", "Speaker 2": "Maria"}})
    assert r.status_code == 200 and r.json()["speakers"] == ["Maria"]
    assert client.post(f"/api/sessions/{s.dir.name}/rename-speakers", headers=H, json={"mapping": {}}).status_code == 400


def test_delete_moves_to_trash(env):
    client, root, tmp = env
    s = make_session(root)
    assert client.delete(f"/api/sessions/{s.dir.name}", headers=H).status_code == 200
    assert not s.dir.exists() and (tmp / "home" / ".Trash" / s.dir.name / "meta.json").exists()


def test_process_request_validation(env):
    client, root, _ = env
    s = make_session(root)
    url = f"/api/sessions/{s.dir.name}/process"
    assert client.post(url, headers=H, json={"model": "someone/evil-repo"}).status_code == 422
    assert client.post(url, headers=H, json={"language": "english"}).status_code == 422
    assert client.post(url, headers=H, json={"device": "cuda"}).status_code == 422
    assert client.post(url, headers=H, json={"transcribe": False, "refine": False}).status_code == 400


def test_job_runs_reports_progress_and_can_be_cancelled(env, monkeypatch):
    client, root, _ = env
    s = make_session(root, transcript=False)

    def slow_transcribe(session, model, language, glossary, prompt, me, label, progress, device, diarize, speakers, dictionary):
        for i in range(100):
            progress("Transcribing system", i, 100)
            time.sleep(0.02)

    monkeypatch.setattr(server.pipeline, "transcribe_session", slow_transcribe)
    url = f"/api/sessions/{s.dir.name}/process"
    assert client.post(url, headers=H, json={"refine": False}).status_code == 200
    assert client.post(url, headers=H, json={"refine": False}).status_code == 409  # one job at a time
    time.sleep(0.3)
    job = client.get("/api/status").json()["job"]
    assert job["state"] == "running" and job["activities"][0]["label"] == "Transcribing system"
    client.post("/api/jobs/cancel", headers=H)
    for _ in range(50):
        if client.get("/api/status").json()["job"]["state"] != "running":
            break
        time.sleep(0.05)
    assert client.get("/api/status").json()["job"]["state"] == "cancelled"


def test_job_error_is_reported(env, monkeypatch):
    client, root, _ = env
    s = make_session(root, transcript=False)

    def boom(*a, **k):
        raise RuntimeError("Every recorded track is silent — nothing to transcribe.")

    monkeypatch.setattr(server.pipeline, "transcribe_session", boom)
    client.post(f"/api/sessions/{s.dir.name}/process", headers=H, json={"refine": False})
    for _ in range(50):
        job = client.get("/api/status").json()["job"]
        if job["state"] != "running" and job["state"] != "queued":
            break
        time.sleep(0.05)
    assert job["state"] == "error" and "silent" in job["error"]


def test_import_audio(env):
    client, root, tmp = env
    sf.write(tmp / "call.wav", np.zeros(16000, dtype=np.int16), 16000)
    with open(tmp / "call.wav", "rb") as f:
        r = client.post("/api/import", headers=H, files={"file": ("call.wav", f, "audio/wav")}, data={"name": "Call"})
    assert r.status_code == 200
    detail = client.get(f"/api/sessions/{r.json()['session_id']}").json()
    assert detail["tracks"] == ["audio"] and detail["duration"] == 1.0
    bad = client.post("/api/import", headers=H, files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert bad.status_code == 400
    junk = client.post("/api/import", headers=H, files={"file": ("x.wav", b"not audio", "audio/wav")})
    assert junk.status_code == 400 and len(list(root.iterdir())) == 1  # failed import leaves nothing behind


def test_recording_lifecycle_with_fake_recorders(env, monkeypatch):
    client, root, _ = env

    class Fake:
        def __init__(self, name, wav):
            self.name, self.wav_path, self.started_at, self.peak = name, wav, time.time(), 0.4

        def take_level(self): return 0.3
        def is_alive(self): return True
        def stop(self): pass

    def fake_start(session, system, mic, device):
        sf.write(session.dir / "system.wav", (np.sin(np.arange(16000) / 9) * 9000).astype(np.int16), 16000)
        return [Fake("system", session.dir / "system.wav")]

    monkeypatch.setattr(recording_module, "start_recorders", fake_start)
    r = client.post("/api/recording/start", headers=H, json={"system": True, "name": "Standup"})
    assert r.status_code == 200
    assert client.post("/api/recording/start", headers=H, json={}).status_code == 409
    time.sleep(0.3)
    snap = client.get("/api/status").json()["recording"]
    assert snap["active"] and snap["sources"][0]["name"] == "system" and snap["sources"][0]["level"] > 0
    stop = client.post("/api/recording/stop", headers=H).json()
    assert stop["session_id"] == r.json()["session_id"] and stop["warnings"] == []
    assert client.get("/api/status").json()["recording"] == {"active": False}
    assert client.get(f"/api/sessions/{stop['session_id']}").json()["status"] == "recorded"
    assert client.post("/api/recording/stop", headers=H).status_code == 409


def test_failed_starts_leave_no_empty_session_behind(env):
    client, root, _ = env
    assert client.post("/api/recording/start", headers=H, json={"system": False, "mic": False}).status_code == 400
    assert client.post("/api/recording/start", headers=H, json={"system": False, "mic": True, "mic_device": 999}).status_code == 400
    assert list(root.iterdir()) == []
    assert client.get("/api/status").json()["recording"] == {"active": False}


# ---- personal dictionary ------------------------------------------------------------------------
def test_dictionary_roundtrip_and_validation(env):
    client, root, tmp = env
    assert client.get("/api/dictionary").json()["text"] == ""
    bad = client.put("/api/dictionary", headers=H, json={"text": "calc: KalC\nbroken:\n: nothing"})
    assert bad.status_code == 422 and [i["line"] for i in bad.json()["detail"]["issues"]] == [2, 3]
    assert not (tmp / "cfg" / "dictionary.txt").exists()                      # nothing half-saved
    ok = client.put("/api/dictionary", headers=H, json={"text": "# mine\ncalc: KalC\nKobie"})
    assert ok.status_code == 200 and ok.json()["entries"] == 1 and ok.json()["terms"] == 1
    assert (tmp / "cfg" / "dictionary.txt").read_text().startswith("# mine")   # comments preserved
    assert client.put("/api/dictionary", json={"text": ""}).status_code == 403  # needs the client header


def test_dictionary_add_updates_in_place_and_keeps_comments(env):
    client, _, _ = env
    client.put("/api/dictionary", headers=H, json={"text": "# mine\ncalc: KalC\n"})
    r = client.post("/api/dictionary/add", headers=H, json={"heard": ["new thing, newthing"], "correct": "NewThing"})
    assert r.status_code == 200 and "new thing, newthing: NewThing" in r.json()["text"]
    r = client.post("/api/dictionary/add", headers=H, json={"heard": ["calc"], "correct": "Kalc"})
    assert r.json()["text"].count("calc:") == 1 and "calc: Kalc" in r.json()["text"] and "# mine" in r.json()["text"]
    assert client.post("/api/dictionary/add", headers=H, json={"heard": [" , "], "correct": "x"}).status_code == 400


def test_dictionary_test_uses_unsaved_text_or_saved_file(env):
    client, _, _ = env
    client.put("/api/dictionary", headers=H, json={"text": "calc: KalC"})
    saved = client.post("/api/dictionary/test", headers=H, json={"text": "the calc"}).json()
    assert saved["text"] == "the KalC" and saved["hits"] == [{"heard": "calc", "correct": "KalC", "count": 1}]
    draft = client.post("/api/dictionary/test", headers=H, json={"text": "the calc", "dictionary": "the: THE"}).json()
    assert draft["text"] == "THE calc"                                           # the editor's unsaved contents
    live = client.post("/api/dictionary/test", headers=H, json={"text": "", "dictionary": "a: b\nbad:"}).json()
    assert live["entries"] == 1 and [(i["line"], i["error"]) for i in live["issues"]] == [(1, False), (2, True)]


def test_dictionary_apply_to_one_or_all_sessions(env):
    client, root, _ = env
    a, b = make_session(root, "a"), make_session(root, "b")
    for s in (a, b):
        save_json(s.raw_json, [Segment(0, 1, "the calc works", "Me")], {"title": "T", "tracks": ["system"], "speakers": ["Me"]})
        s.raw_md.write_text("x")
    client.put("/api/dictionary", headers=H, json={"text": "calc: KalC"})

    one = client.post("/api/dictionary/apply", headers=H, json={"session_id": a.dir.name}).json()
    assert one["sessions_changed"] == 1 and one["replacements"] == 1
    assert client.get(f"/api/sessions/{a.dir.name}/transcript").json()["segments"][0]["text"] == "the KalC works"
    assert client.get(f"/api/sessions/{b.dir.name}/transcript").json()["segments"][0]["text"] == "the calc works"  # untouched
    assert client.get(f"/api/sessions/{a.dir.name}").json()["dictionary_replacements"] == 1

    everything = client.post("/api/dictionary/apply", headers=H, json={}).json()
    assert everything["sessions_changed"] == 1 and everything["details"][0]["session_id"] == b.dir.name  # a is already fixed
    assert client.post("/api/dictionary/apply", headers=H, json={"session_id": "nope"}).status_code == 404
