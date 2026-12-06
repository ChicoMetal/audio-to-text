import json
import os
import re
from pathlib import Path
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

    def slow_transcribe(session, model, language, glossary, prompt, me, label, progress, device, diarize, speakers, dictionary, **kw):
        for i in range(100):
            progress("Transcribing system", i, 100)
            time.sleep(0.02)
        return [], {}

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


# ---- optional ElevenLabs engine ---------------------------------------------------------------------------------
SECRET = "sk_SUPER_SECRET_API_KEY_VALUE"


def configure_elevenlabs(tmp_path, monkeypatch, extra=""):
    env = tmp_path / "eleven.env"
    env.write_text(f"ELEVENLABS_API_KEY={SECRET}\nELEVENLABS_VOICE_1=Ana:lib_ana\n{extra}")
    monkeypatch.setenv("A2T_ENV_FILE", str(env))


def test_health_reports_elevenlabs_status_and_never_the_key(env, monkeypatch):
    client, _, tmp = env
    off = client.get("/api/health").json()["elevenlabs"]
    assert off["configured"] is False and off["voices"] == [] and off["env_hint"].endswith(".env")
    configure_elevenlabs(tmp, monkeypatch, "ELEVENLABS_VOICE_2=Pat:speaker_3\n")
    r = client.get("/api/health")
    on = r.json()["elevenlabs"]
    assert on["configured"] is True and on["model"] == "scribe_v3" and on["keyterms"] is False
    assert on["voices"] == [{"name": "Ana", "id": "lib_ana"}, {"name": "Pat", "id": "speaker_3"}]
    assert any("Pat" in w and "per recording" in w for w in on["warnings"])        # generic ids are flagged
    assert SECRET not in r.text                                                    # the key never leaves the server


def test_elevenlabs_is_off_by_default_and_refused_when_not_configured(env, monkeypatch):
    client, root, tmp = env
    s = make_session(root, "e", transcript=False)
    url = f"/api/sessions/{s.dir.name}/process"
    seen = {}

    def fake_transcribe(session, *args, **kwargs):
        seen.update(kwargs)
        return [], {}

    monkeypatch.setattr(server.pipeline, "transcribe_session", fake_transcribe)
    assert client.post(url, headers=H, json={"refine": False, "engine": "elevenlabs"}).status_code == 400   # no key yet
    assert client.post(url, headers=H, json={"engine": "other"}).status_code == 422
    assert client.post(url, headers=H, json={"refine": False}).status_code == 200                           # default request
    for _ in range(50):
        if client.get("/api/status").json()["job"]["state"] == "done":
            break
        time.sleep(0.05)
    assert seen["engine"] == "whisper"                                                                      # → stays local


def test_elevenlabs_engine_reaches_the_pipeline_when_configured(env, monkeypatch):
    client, root, tmp = env
    configure_elevenlabs(tmp, monkeypatch)
    assert client.put("/api/settings", headers=H, json={"elevenlabs_enabled": True}).status_code == 200   # the master switch
    s = make_session(root, "e2", transcript=False)
    seen = {}
    monkeypatch.setattr(server.pipeline, "transcribe_session", lambda session, *a, **k: (seen.update(k), ([], {}))[1])
    r = client.post(f"/api/sessions/{s.dir.name}/process", headers=H, json={"refine": False, "engine": "elevenlabs"})
    assert r.status_code == 200
    for _ in range(50):
        if client.get("/api/status").json()["job"]["state"] == "done":
            break
        time.sleep(0.05)
    assert seen["engine"] == "elevenlabs"


def test_session_summary_reports_the_engine(env):
    client, root, _ = env
    s = make_session(root, "eng")
    meta = {"title": "T", "tracks": ["system"], "speakers": ["Ana"], "engine": "elevenlabs", "elevenlabs_model": "scribe_v3",
            "elevenlabs_speakers": {"system": {"lib_ana": "Ana"}}}
    save_json(s.raw_json, [Segment(0, 1, "Hi.", "Ana")], meta)
    d = client.get(f"/api/sessions/{s.dir.name}").json()
    assert d["engine"] == "elevenlabs" and d["elevenlabs_model"] == "scribe_v3" and d["elevenlabs_speakers"] == {"system": {"lib_ana": "Ana"}}
    assert client.get(f"/api/sessions/{make_session(root, 'plain').dir.name}").json()["engine"] == "whisper"


def test_static_files_must_be_revalidated_so_browsers_never_run_stale_code(env):
    client, _, _ = env
    for path in ("/static/app.js", "/static/app.css"):
        first = client.get(path)
        assert first.status_code == 200 and first.headers["cache-control"] == "no-cache"
        again = client.get(path, headers={"If-None-Match": first.headers["etag"]})
        assert again.status_code == 304                       # cheap when unchanged
    assert client.get("/").headers["cache-control"] == "no-cache"


def test_page_carries_a_build_id_that_busts_caches_and_detects_stale_tabs(env):
    client, _, _ = env
    page = client.get("/").text
    build = client.get("/api/status").json()["build"]
    assert re.fullmatch(r"[0-9a-f]{10}", build)
    assert f'content="{build}"' in page                                  # the tab knows which build it runs
    assert f"/static/app.js?v={build}" in page and f"/static/app.css?v={build}" in page   # old copies can't be reused
    assert "__BUILD__" not in page


def test_build_id_changes_when_the_ui_files_change(env):
    client, _, _ = env
    before = client.get("/api/status").json()["build"]
    css = server.STATIC / "app.css"
    stat = css.stat()
    try:
        os.utime(css, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        assert client.get("/api/status").json()["build"] != before
    finally:
        os.utime(css, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert client.get("/api/status").json()["build"] == before


# ---- the ElevenLabs master switch ---------------------------------------------------------------------------------
def settings_file():
    return Path(os.environ["A2T_SETTINGS_FILE"])


def wait_done(client):
    for _ in range(60):
        job = client.get("/api/status").json()["job"]
        if job and job["state"] in ("done", "error", "cancelled"):
            return job
        time.sleep(0.05)


def test_the_switch_is_off_by_default_everywhere(env):
    client, _, _ = env
    got = client.get("/api/settings").json()
    assert (got["elevenlabs_enabled"], got["elevenlabs_active"]) == (False, False)
    health = client.get("/api/health").json()["elevenlabs"]
    assert health["enabled"] is False and health["active"] is False
    assert client.get("/api/status").json()["elevenlabs_active"] is False
    assert not settings_file().exists()                                     # nothing is written until someone turns it on


def test_cannot_turn_the_switch_on_without_a_key_and_needs_the_client_header(env, monkeypatch):
    client, _, tmp = env
    assert client.put("/api/settings", headers=H, json={"elevenlabs_enabled": True}).status_code == 400
    assert client.get("/api/settings").json()["elevenlabs_enabled"] is False
    configure_elevenlabs(tmp, monkeypatch)
    assert client.put("/api/settings", json={"elevenlabs_enabled": True}).status_code == 403   # cross-site pages can't flip it
    assert client.put("/api/settings", headers=H, json={"elevenlabs_enabled": "yes please"}).status_code == 422
    assert client.get("/api/settings").json()["elevenlabs_enabled"] is False
    assert client.put("/api/settings", headers=H, json={"elevenlabs_enabled": False}).status_code == 200   # turning OFF never needs a key


def test_the_switch_persists_and_is_reported_everywhere(env, monkeypatch):
    client, _, tmp = env
    configure_elevenlabs(tmp, monkeypatch)
    r = client.put("/api/settings", headers=H, json={"elevenlabs_enabled": True})
    assert (r.json()["elevenlabs_enabled"], r.json()["elevenlabs_active"]) == (True, True)
    assert json.loads(settings_file().read_text())["elevenlabs_enabled"] is True                       # survives a restart
    assert client.get("/api/health").json()["elevenlabs"]["active"] is True
    assert client.get("/api/status").json()["elevenlabs_active"] is True                              # other tabs notice
    client.put("/api/settings", headers=H, json={"elevenlabs_enabled": False})
    assert client.get("/api/status").json()["elevenlabs_active"] is False


def test_switch_on_but_key_removed_is_not_active(env, monkeypatch):
    client, _, tmp = env
    configure_elevenlabs(tmp, monkeypatch)
    client.put("/api/settings", headers=H, json={"elevenlabs_enabled": True})
    (tmp / "eleven.env").write_text("")                                      # the key disappears from .env
    h = client.get("/api/health").json()["elevenlabs"]
    assert h["enabled"] is True and h["configured"] is False and h["active"] is False
    assert client.get("/api/status").json()["elevenlabs_active"] is False


def test_off_means_off_the_server_refuses_elevenlabs_even_from_an_old_tab(env, monkeypatch):
    client, root, tmp = env
    configure_elevenlabs(tmp, monkeypatch)                                   # key present, switch NOT turned on
    s = make_session(root, "off", transcript=False)
    seen = []
    monkeypatch.setattr(server.pipeline, "transcribe_session", lambda session, *a, **k: (seen.append(k["engine"]), ([], {}))[1])
    url = f"/api/sessions/{s.dir.name}/process"
    r = client.post(url, headers=H, json={"refine": False, "engine": "elevenlabs"})
    assert r.status_code == 409 and "turned off" in r.json()["detail"]
    assert client.get("/api/status").json()["job"] is None and seen == []   # nothing started, nothing uploaded
    assert client.post(url, headers=H, json={"refine": False, "engine": "whisper"}).status_code == 200
    wait_done(client)
    assert seen == ["whisper"]


def test_on_allows_elevenlabs_and_whisper_stays_available_per_run(env, monkeypatch):
    client, root, tmp = env
    configure_elevenlabs(tmp, monkeypatch)
    client.put("/api/settings", headers=H, json={"elevenlabs_enabled": True})
    s = make_session(root, "on", transcript=False)
    seen = []
    monkeypatch.setattr(server.pipeline, "transcribe_session", lambda session, *a, **k: (seen.append(k["engine"]), ([], {}))[1])
    url = f"/api/sessions/{s.dir.name}/process"
    assert client.post(url, headers=H, json={"refine": False, "engine": "elevenlabs"}).status_code == 200
    wait_done(client)
    assert client.post(url, headers=H, json={"refine": False, "engine": "whisper"}).status_code == 200
    wait_done(client)
    assert seen == ["elevenlabs", "whisper"]


def test_settings_file_problems_mean_off():
    from audio_to_text import settings as st
    path = settings_file()
    assert st.load() == st.Settings(False)                                   # missing
    for junk in ("not json", "[]", '{"elevenlabs_enabled": "true"}', '{"elevenlabs_enabled": 1}', ""):
        path.write_text(junk)
        assert st.load().elevenlabs_enabled is False, junk                   # corrupt / wrong type: only a real `true` counts
    st.save(st.Settings(True))
    assert st.load().elevenlabs_enabled is True


# ---- credits label data -------------------------------------------------------------------------------------------
USAGE = {"credits": 15, "seconds": 10.0, "cost": 0.0006, "cost_source": "calculated", "currency": "usd", "rate_per_hour": 0.2,
         "reported_cost": 0.002, "per_track": {"system": {"credits": 12, "seconds": 5.0, "model": "scribe_v3"}}, "transcription_ids": []}


def test_job_exposes_what_elevenlabs_charged(env, monkeypatch):
    client, root, tmp = env
    configure_elevenlabs(tmp, monkeypatch)
    client.put("/api/settings", headers=H, json={"elevenlabs_enabled": True})
    s = make_session(root, "cost", transcript=False)
    monkeypatch.setattr(server.pipeline, "transcribe_session", lambda session, *a, **k: ([], {"elevenlabs_usage": USAGE}))
    assert client.post(f"/api/sessions/{s.dir.name}/process", headers=H, json={"refine": False, "engine": "elevenlabs"}).status_code == 200
    job = wait_done(client)
    assert job["state"] == "done" and job["usage"]["credits"] == 15 and job["usage"]["cost"] == 0.0006


def test_whisper_jobs_have_no_usage(env, monkeypatch):
    client, root, _ = env
    s = make_session(root, "local", transcript=False)
    monkeypatch.setattr(server.pipeline, "transcribe_session", lambda session, *a, **k: ([], {}))
    client.post(f"/api/sessions/{s.dir.name}/process", headers=H, json={"refine": False})
    assert wait_done(client)["usage"] is None


def test_session_summary_carries_usage_and_the_requested_model(env):
    client, root, _ = env
    s = make_session(root, "u")
    meta = {"title": "T", "tracks": ["system"], "speakers": ["Ana"], "engine": "elevenlabs", "elevenlabs_model": "scribe_v2",
            "elevenlabs_model_requested": "scribe_v3", "elevenlabs_usage": USAGE}
    save_json(s.raw_json, [Segment(0, 1, "Hi.", "Ana")], meta)
    d = client.get(f"/api/sessions/{s.dir.name}").json()
    assert d["elevenlabs_usage"]["credits"] == 15 and d["elevenlabs_model"] == "scribe_v2" and d["elevenlabs_model_requested"] == "scribe_v3"


def test_health_reports_models_and_rate_without_secrets(env, monkeypatch):
    client, _, tmp = env
    env_file = tmp / "eleven.env"
    env_file.write_text(f"ELEVENLABS_API_KEY={SECRET}\nELEVENLABS_STT_MODEL=scribe_v3,scribe_v2\nELEVENLABS_PRICE_PER_HOUR=scribe_v3:0.25\n")
    monkeypatch.setenv("A2T_ENV_FILE", str(env_file))
    r = client.get("/api/health")
    e = r.json()["elevenlabs"]
    assert e["models"] == ["scribe_v3", "scribe_v2"] and e["model"] == "scribe_v3" and e["price_per_hour"] == 0.25
    assert SECRET not in r.text


def test_server_says_when_its_own_code_changed_after_it_started(tmp_path):
    code = tmp_path / "pkg"
    code.mkdir()
    module = code / "mod.py"
    module.write_text("x = 1\n")
    app = server.create_app(tmp_path / "rec", extra_hosts=("testserver",), watch_dir=code)
    with TestClient(app) as client:
        assert client.get("/api/status").json()["restart_needed"] is False
        later = module.stat().st_mtime_ns + 5_000_000_000
        os.utime(module, ns=(later, later))                                    # the code on disk is now newer
        assert client.get("/api/status").json()["restart_needed"] is True
        (code / "new_module.py").write_text("y = 2\n")                         # a brand-new file counts too
        assert client.get("/api/status").json()["restart_needed"] is True


def test_a_server_started_on_current_code_does_not_complain(env):
    client, _, _ = env
    assert client.get("/api/status").json()["restart_needed"] is False
