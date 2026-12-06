import re
import time

import httpx
import numpy as np
import pytest
import soundfile as sf

from audio_to_text import elevenlabs as el
from audio_to_text import pipeline
from audio_to_text.elevenlabs import Config, ElevenLabsError, RawWord, Voice, build_segments, parse_voices
from audio_to_text.session import Session
from audio_to_text.dictionary import Dictionary

KEY = "sk_test_SECRET_VALUE_123"


def cfg(**kw) -> Config:
    return Config(api_key=KEY, base_url="https://api.elevenlabs.io", **kw)


def words(*items):
    """('Hello', 0.0, 0.4, 'speaker_0') → word + trailing spacing items, like the real API returns."""
    out = []
    for text, start, end, spk in items:
        out.append(RawWord(text, start, end, "word", spk))
        out.append(RawWord(" ", end, end, "spacing", None))
    return out


def form_fields(request: httpx.Request) -> dict[str, list[str]]:
    body = request.read().decode("latin-1")
    fields: dict[str, list[str]] = {}
    for name, value in re.findall(r'name="([^"]+)"(?:; filename="[^"]*")?\r\n(?:[^\r\n]+\r\n)*?\r\n(.*?)\r\n--', body, re.S):
        fields.setdefault(name, []).append(value if name != "file" else "<file>")
    return fields


def wav(tmp_path, name="a.wav", seconds=1.0):
    path = tmp_path / name
    sf.write(path, (np.sin(np.arange(int(16000 * seconds)) / 9) * 8000).astype(np.int16), 16000)
    return path


def ok(words_list, language="eng"):
    return {"language_code": language, "language_probability": 0.99, "text": "x", "audio_duration_secs": 5.0,
            "words": [{"text": w.text, "start": w.start, "end": w.end, "type": w.kind, "speaker_id": w.speaker_id, "logprob": -0.1}
                      for w in words_list]}


# ---- configuration ---------------------------------------------------------------------------------
def test_voices_parse_from_numbered_lines_and_a_list():
    voices, warnings = parse_voices({
        "ELEVENLABS_VOICE_1": "María García:abc123", "ELEVENLABS_VOICE_2": "Juan:def456",
        "ELEVENLABS_VOICES": "Ana:ghi789, Luis:jkl012", "ELEVENLABS_API_KEY": "x"})
    assert [(v.name, v.id) for v in voices] == [("María García", "abc123"), ("Juan", "def456"), ("Ana", "ghi789"), ("Luis", "jkl012")]
    assert warnings == []


def test_voices_report_problems_instead_of_guessing():
    voices, warnings = parse_voices({
        "ELEVENLABS_VOICE_1": "no-colon-here", "ELEVENLABS_VOICE_2": ":missing-name", "ELEVENLABS_VOICE_3": "Pat:",
        "ELEVENLABS_VOICE_4": "Carlos:speaker_0", "ELEVENLABS_VOICE_5": "Other:speaker_0"})
    assert [(v.name, v.id) for v in voices] == [("Carlos", "speaker_0")]
    text = " ".join(warnings)
    assert text.count("ignored") == 4 and "numbers speakers per recording" in text   # bad lines, duplicate id, generic-id caveat


def test_load_config_reads_the_env_file_and_hides_the_key(tmp_path, monkeypatch):
    env = tmp_path / "my.env"
    env.write_text(f'ELEVENLABS_API_KEY="{KEY}"\nELEVENLABS_STT_MODEL=scribe_v2\nELEVENLABS_VOICE_1=Ana:lib_1\n'
                   "ELEVENLABS_KEYTERMS=true\nELEVENLABS_USE_SPEAKER_LIBRARY=yes\n")
    monkeypatch.setenv("A2T_ENV_FILE", str(env))
    c = el.load_config()
    assert c.configured and c.api_key == KEY and c.model == "scribe_v2" and c.keyterms and c.use_speaker_library
    assert [v.name for v in c.voices] == ["Ana"] and c.env_file == env
    assert KEY not in repr(c) and KEY not in str(c)


def test_real_environment_variables_override_the_file_and_defaults_are_off(tmp_path, monkeypatch):
    assert not el.load_config().configured                      # empty .env → not configured
    env = tmp_path / "my.env"
    env.write_text("ELEVENLABS_API_KEY=from_file\n")
    monkeypatch.setenv("A2T_ENV_FILE", str(env))
    monkeypatch.setenv("ELEVENLABS_API_KEY", "from_env")
    c = el.load_config()
    assert c.api_key == "from_env" and not c.keyterms and not c.use_speaker_library and c.model == el.DEFAULT_MODEL


def test_plain_http_base_url_is_refused_except_for_localhost(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_BASE_URL", "http://evil.example.com")
    c = el.load_config()
    assert c.base_url == el.DEFAULT_BASE_URL and any("https" in w for w in c.warnings)   # the key never goes over plain HTTP
    monkeypatch.setenv("ELEVENLABS_BASE_URL", "http://localhost:8123")
    assert el.load_config().base_url == "http://localhost:8123"


# ---- the API call ---------------------------------------------------------------------------------------
def test_request_shape(tmp_path):
    seen = {}

    def handler(request: httpx.Request):
        seen["url"], seen["key"], seen["fields"] = str(request.url), request.headers.get("xi-api-key"), form_fields(request)
        return httpx.Response(200, json=ok(words(("Hi", 0.0, 0.3, "speaker_0"))))

    el.transcribe_file(cfg(), wav(tmp_path), language="es", diarize=True, num_speakers=3,
                       client=httpx.Client(transport=httpx.MockTransport(handler)))
    f = seen["fields"]
    assert seen["url"] == "https://api.elevenlabs.io/v1/speech-to-text" and seen["key"] == KEY
    assert f["model_id"] == ["scribe_v3"] and f["diarize"] == ["true"] and f["language_code"] == ["es"]
    assert f["num_speakers"] == ["3"] and f["timestamps_granularity"] == ["word"] and f["tag_audio_events"] == ["false"]
    assert "file" in f and "keyterms" not in f and "use_speaker_library" not in f      # extras are strictly opt-in


def test_opt_in_extras_keyterms_and_speaker_library(tmp_path):
    seen = {}

    def handler(request):
        seen["url"], seen["fields"] = str(request.url), form_fields(request)
        return httpx.Response(200, json=ok(words(("Hi", 0.0, 0.3, "speaker_0"))))

    el.transcribe_file(cfg(keyterms=True, use_speaker_library=True), wav(tmp_path),
                       keyterms=["KalC", "Kobie", "bad<term>", "x" * 60, "one two three four five six", "kalc"],
                       client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert seen["fields"]["keyterms"] == ["KalC", "Kobie"]                 # invalid / over-long / duplicate terms dropped
    assert seen["fields"]["use_speaker_library"] == ["true"] and "use_speaker_library=true" in seen["url"]


def test_mic_track_is_sent_without_diarization(tmp_path):
    seen = {}

    def handler(request):
        seen["fields"] = form_fields(request)
        return httpx.Response(200, json=ok(words(("Hi", 0.0, 0.3, None))))

    el.transcribe_file(cfg(use_speaker_library=True), wav(tmp_path), diarize=False, num_speakers=4,
                       client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert seen["fields"]["diarize"] == ["false"] and "num_speakers" not in seen["fields"] and "use_speaker_library" not in seen["fields"]


def test_the_uploaded_filename_does_not_leak_folder_names(tmp_path):
    seen = {}
    secret_dir = tmp_path / "Q4-acquisition-call"
    secret_dir.mkdir()

    def handler(request):
        seen["body"] = request.read().decode("latin-1")
        return httpx.Response(200, json=ok(words(("Hi", 0.0, 0.3, "speaker_0"))))

    el.transcribe_file(cfg(), wav(secret_dir, "system.wav"), client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert 'filename="audio.wav"' in seen["body"] and "acquisition" not in seen["body"] and "system.wav" not in seen["body"]


@pytest.mark.parametrize("status, body, expect", [
    (401, {"detail": {"status": "invalid_api_key", "message": "Invalid API key"}}, "rejected the API key"),
    (403, {"detail": "no permission"}, "rejected the API key"),
    (429, {"detail": "slow down"}, "too many requests"),
    (422, {"detail": [{"loc": ["body", "model_id"], "msg": "unknown model", "type": "x"}]}, "unknown model"),
    (500, {"detail": "boom"}, "problem on its side"),
])
def test_http_errors_become_clear_messages(tmp_path, status, body, expect):
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(status, json=body)))
    with pytest.raises(ElevenLabsError) as exc:
        el.transcribe_file(cfg(), wav(tmp_path), client=client)
    assert expect in str(exc.value)


def test_error_messages_never_contain_the_api_key(tmp_path):
    client = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(401, json={"detail": {"message": f"bad key {KEY} supplied"}})))
    with pytest.raises(ElevenLabsError) as exc:
        el.transcribe_file(cfg(), wav(tmp_path), client=client)
    assert KEY not in str(exc.value) and "***" in str(exc.value)


def test_network_failure_and_missing_key(tmp_path):
    def boom(request):
        raise httpx.ConnectError("no route")

    with pytest.raises(ElevenLabsError, match="Could not reach ElevenLabs"):
        el.transcribe_file(cfg(), wav(tmp_path), client=httpx.Client(transport=httpx.MockTransport(boom)))
    with pytest.raises(ElevenLabsError, match="not configured"):
        el.transcribe_file(Config(), wav(tmp_path))


def test_cancel_aborts_while_waiting(tmp_path):
    class Cancelled(Exception):
        pass

    def slow(request):
        time.sleep(3)
        return httpx.Response(200, json=ok(words(("Hi", 0.0, 0.3, "speaker_0"))))

    def on_wait(elapsed, estimate):
        raise Cancelled()

    started = time.monotonic()
    with pytest.raises(Cancelled):
        el.transcribe_file(cfg(), wav(tmp_path), on_wait=on_wait, client=httpx.Client(transport=httpx.MockTransport(slow)))
    assert time.monotonic() - started < 2           # returned long before the slow request finished


# ---- words → segments ---------------------------------------------------------------------------------
def test_segments_split_on_sentences_and_speakers_and_voices_are_named():
    ws = words(("Hello", 0.0, 0.4, "speaker_0"), ("team.", 0.5, 0.9, "speaker_0"), ("Thanks,", 1.2, 1.6, "speaker_1"),
               ("everyone.", 1.7, 2.1, "speaker_1"), ("Ready?", 2.5, 2.9, "speaker_0"))
    segs, labels = build_segments(ws, (Voice("Carlos", "speaker_0"),))
    assert [(s.speaker, s.text) for s in segs] == [("Carlos", "Hello team."), ("Speaker 1", "Thanks, everyone."), ("Carlos", "Ready?")]
    assert labels == {"speaker_0": "Carlos", "speaker_1": "Speaker 1"} and segs[0].start == 0.0 and segs[0].end == 0.9


def test_unmatched_speakers_are_numbered_by_first_appearance():
    ws = words(("A.", 0, 1, "speaker_7"), ("B.", 1, 2, "speaker_3"), ("C.", 2, 3, "speaker_7"))
    segs, labels = build_segments(ws)
    assert [s.speaker for s in segs] == ["Speaker 1", "Speaker 2", "Speaker 1"]


def test_unresolved_speaker_keeps_the_current_one_and_events_are_ignored():
    ws = words(("Hello", 0, 1, "speaker_0")) + [RawWord("(laughter)", 1, 2, "audio_event", None)] + words(("again.", 2, 3, None))
    segs, _ = build_segments(ws)
    assert [(s.speaker, s.text) for s in segs] == [("Speaker 1", "Hello again.")]


def test_fixed_speaker_for_the_mic_track():
    segs, labels = build_segments(words(("Yes.", 0, 1, None)), fixed_speaker="Me")
    assert [(s.speaker, s.text) for s in segs] == [("Me", "Yes.")] and labels == {}


def test_long_runs_without_punctuation_are_split():
    ws = words(*[(f"w{i}", i * 0.5, i * 0.5 + 0.4, "speaker_0") for i in range(100)])
    segs, _ = build_segments(ws, max_words=40)
    assert [len(s.text.split()) for s in segs] == [40, 40, 20]


# ---- through the pipeline ------------------------------------------------------------------------------------
def make_session(tmp_path) -> Session:
    s = Session.create(tmp_path, "t")
    for track, off in (("system", 0.0), ("mic", 0.5)):
        sf.write(s.dir / f"{track}.wav", (np.sin(np.arange(32000) / 9) * 8000).astype(np.int16), 16000)
        s.meta["tracks"][track] = {"file": f"{track}.wav", "offset": off, "peak": 0.4}
    s.save_meta()
    return s


def test_pipeline_with_elevenlabs_labels_tracks_and_applies_dictionary(tmp_path, monkeypatch):
    class NoWhisper:
        def __init__(self, *a, **k):
            raise AssertionError("Whisper must not be used with the ElevenLabs engine")

    monkeypatch.setattr(pipeline, "Transcriber", NoWhisper)
    monkeypatch.setattr(pipeline.diarize_mod, "diarize", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no local diarization")))
    calls = []

    def handler(request):
        fields = form_fields(request)
        calls.append(fields)
        if fields["diarize"] == ["true"]:     # the system track
            return httpx.Response(200, json=ok(words(("The", 0.0, 0.2, "lib_ana"), ("calc", 0.3, 0.6, "lib_ana"), ("is", 0.7, 0.8, "lib_ana"),
                                                     ("slow.", 0.9, 1.3, "lib_ana"), ("Agreed.", 2.0, 2.5, "speaker_9"))))
        return httpx.Response(200, json=ok(words(("Thanks.", 0.0, 0.5, None))))

    config = Config(api_key=KEY, voices=(Voice("Ana", "lib_ana"),))
    session = make_session(tmp_path)
    segs, meta = pipeline.transcribe_session(
        session, "tiny", dictionary=Dictionary.parse("calc: KalC"), engine="elevenlabs", eleven_config=config,
        eleven_client=httpx.Client(transport=httpx.MockTransport(handler)), num_speakers=2)

    assert [(s.speaker, s.text) for s in segs] == [("Ana", "The KalC is slow."), ("Me", "Thanks."), ("Speaker 1", "Agreed.")]
    assert segs[1].start == 0.5                                              # mic offset applied
    assert meta["engine"] == "elevenlabs" and meta["whisper_model"] is None and meta["language"] == "en"
    assert meta["speakers"] == ["Ana", "Me", "Speaker 1"] and meta["elevenlabs_speakers"] == {"system": {"lib_ana": "Ana", "speaker_9": "Speaker 1"}}
    assert meta["dictionary_replacements"] == 1
    assert len(calls) == 2 and calls[0]["num_speakers"] == ["2"] and "num_speakers" not in calls[1]
    assert "Transcribed with ElevenLabs `scribe_v3`" in session.raw_md.read_text()


def test_pipeline_refuses_elevenlabs_without_credentials(tmp_path):
    session = make_session(tmp_path)
    with pytest.raises(ElevenLabsError, match="not configured"):
        pipeline.transcribe_session(session, "tiny", engine="elevenlabs", eleven_config=Config())
    with pytest.raises(ValueError, match="Unknown engine"):
        pipeline.transcribe_session(session, "tiny", engine="other")


# ---- which model: a preference list with fallback ---------------------------------------------------------------
def unsupported(available, bad="scribe_v3"):
    listed = ", ".join(f"'{m}'" for m in available)
    return httpx.Response(400, json={"detail": {"type": "validation_error", "code": "unsupported_model", "status": "invalid_model_id",
                                                 "param": "model_id", "message": f"'{bad}' is not a valid model_id. Available models: {listed}"}})


def test_model_preferences_are_parsed_and_realtime_models_refused():
    assert el.parse_models(None) == (["scribe_v3", "scribe_v2"], [])
    assert el.parse_models("scribe_v2") == (["scribe_v2"], [])
    assert el.parse_models(" Scribe_V3 , scribe_v2 scribe_v3 ")[0] == ["scribe_v3", "scribe_v2"]      # case/space tolerant, de-duplicated
    models, warnings = el.parse_models("scribe_v3_live, scribe_v2_realtime, scribe_v2")
    assert models == ["scribe_v2"] and len(warnings) == 2 and all("realtime" in w for w in warnings)
    models, warnings = el.parse_models("scribe_v3_live, $$$")
    assert models == list(el.DEFAULT_MODELS) and any("no usable model" in w for w in warnings)         # never ends up empty


def test_the_configured_model_comes_from_env(tmp_path, monkeypatch):
    env = tmp_path / "m.env"
    env.write_text("ELEVENLABS_API_KEY=k\nELEVENLABS_STT_MODEL=scribe_v2, scribe_v1\n")
    monkeypatch.setenv("A2T_ENV_FILE", str(env))
    c = el.load_config()
    assert c.models == ("scribe_v2", "scribe_v1") and c.model == "scribe_v2"
    assert el.load_config.__doc__                                                                       # (config is re-read each call)


def test_first_available_model_is_used_and_the_choice_is_remembered(tmp_path):
    seen = []

    def handler(request):
        model = form_fields(request)["model_id"][0]
        seen.append(model)
        if model == "scribe_v3":
            return unsupported(["scribe_v1", "scribe_v2"])
        return httpx.Response(200, json=ok(words(("Hi", 0.0, 0.3, "speaker_0"))))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    first = el.transcribe_file(cfg(), wav(tmp_path), client=client)
    assert seen == ["scribe_v3", "scribe_v2"] and first.model == "scribe_v2"        # asked for v3, fell back to v2
    seen.clear()
    second = el.transcribe_file(cfg(), wav(tmp_path), client=client)
    assert seen == ["scribe_v2"] and second.model == "scribe_v2"                    # learned: no wasted upload this time


def test_scribe_v3_is_used_when_available(tmp_path):
    seen = []
    client = httpx.Client(transport=httpx.MockTransport(lambda r: (seen.append(form_fields(r)["model_id"][0]),
                                                                    httpx.Response(200, json=ok(words(("Hi", 0, 1, "speaker_0")))))[1]))
    assert el.transcribe_file(cfg(), wav(tmp_path), client=client).model == "scribe_v3" and seen == ["scribe_v3"]


def test_no_available_model_gives_an_actionable_error_and_stops_asking(tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        return unsupported(["scribe_v1", "scribe_v2_medical"])

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(ElevenLabsError) as exc:
        el.transcribe_file(cfg(models=("scribe_v3", "scribe_v2")), wav(tmp_path), client=client)
    text = str(exc.value)
    assert "ELEVENLABS_STT_MODEL" in text and "scribe_v1, scribe_v2_medical" in text
    assert len(calls) == 1                                                           # its list shows v2 is unavailable too: no 2nd upload
    with pytest.raises(ElevenLabsError):                                             # remembered: no more uploads at all
        el.transcribe_file(cfg(models=("scribe_v3", "scribe_v2")), wav(tmp_path), client=client)
    assert len(calls) == 1


def test_other_errors_do_not_trigger_a_model_fallback(tmp_path):
    calls = []

    def handler(request):
        calls.append(form_fields(request)["model_id"][0])
        return httpx.Response(429, json={"detail": "quota"})

    with pytest.raises(ElevenLabsError, match="too many requests"):
        el.transcribe_file(cfg(), wav(tmp_path), client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert calls == ["scribe_v3"]


# ---- what it cost: credits from the response headers, dollars from the configured rate ----------------------
def test_credits_and_cost_are_read_from_the_response_headers(tmp_path):
    headers = {"character-cost": "37", "fiat-cost-before-overages": "0.0123", "fiat-currency": "usd", "transcription-id": "tr_1"}
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=ok(words(("Hi", 0, 1, "speaker_0"))), headers=headers)))
    t = el.transcribe_file(cfg(), wav(tmp_path), client=client)
    assert (t.credits, t.reported_cost, t.currency, t.transcription_id) == (37, 0.0123, "usd", "tr_1")
    bare = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=ok(words(("Hi", 0, 1, "speaker_0"))))))
    t = el.transcribe_file(cfg(), wav(tmp_path), client=bare)
    assert t.credits is None and t.reported_cost is None                              # missing headers: unknown, never invented


def test_prices_parse_and_apply_per_model():
    assert el.parse_prices("scribe_v3:0.20, scribe_v2:0.40") == ({"scribe_v3": 0.2, "scribe_v2": 0.4}, None, [])
    assert el.parse_prices("0.25") == ({}, 0.25, [])
    explicit, single, warnings = el.parse_prices("scribe_v3:free, -1, 0, x:nan")
    assert explicit == {} and single is None and len(warnings) == 4
    assert Config().price_per_hour("scribe_v3") == 0.2 and Config().price_per_hour("scribe_v2") is None   # built-in: only v3
    assert Config(prices=(("scribe_v2", 0.4),), any_price=None).price_per_hour("scribe_v2") == 0.4
    assert Config(prices=(), any_price=0.5).price_per_hour("anything") == 0.5


def test_prices_from_env_override_the_built_in_rate(tmp_path, monkeypatch):
    env = tmp_path / "p.env"
    monkeypatch.setenv("A2T_ENV_FILE", str(env))
    env.write_text("ELEVENLABS_API_KEY=k\nELEVENLABS_PRICE_PER_HOUR=scribe_v2:0.40\n")
    c = el.load_config()
    assert c.price_per_hour("scribe_v3") == 0.2 and c.price_per_hour("scribe_v2") == 0.4        # built-in kept, v2 added
    env.write_text("ELEVENLABS_API_KEY=k\nELEVENLABS_PRICE_PER_HOUR=0.30\n")
    c = el.load_config()
    assert c.price_per_hour("scribe_v3") == 0.3 and c.price_per_hour("scribe_v2") == 0.3        # one rate for everything


def test_cost_estimate_is_hours_times_rate():
    cost, rate = el.estimate_cost(Config(), "scribe_v3", 3600)
    assert (cost, rate) == (0.2, 0.2)
    assert el.estimate_cost(Config(), "scribe_v3", 1800)[0] == pytest.approx(0.1)
    assert el.estimate_cost(Config(), "scribe_v2", 3600) == (None, None)                         # no rate → no invented number
    assert el.estimate_cost(Config(), "scribe_v3", None)[0] is None


@pytest.mark.parametrize("amount, text", [(0.2, "$0.20"), (1234.5, "$1,234.50"), (0.0123, "$0.01"), (0.0099, "$0.0099"),
                                          (0.00012, "$0.0001"), (0.00001, "<$0.0001"), (None, "")])
def test_money_formatting(amount, text):
    assert el.format_money(amount) == text


def test_usage_summary_sums_tracks_and_prefers_the_calculated_cost():
    tracks = {"system": {"model": "scribe_v3", "credits": 12, "seconds": 1800.0, "reported_cost": 0.1, "currency": "usd", "transcription_id": "a"},
              "mic": {"model": "scribe_v3", "credits": 3, "seconds": 1800.0, "reported_cost": 0.1, "currency": "usd", "transcription_id": "b"}}
    u = el.summarize_usage(Config(), tracks)
    assert u["credits"] == 15 and u["seconds"] == 3600.0
    assert u["cost"] == pytest.approx(0.2) and u["cost_source"] == "calculated" and u["rate_per_hour"] == 0.2
    assert u["per_track"]["mic"]["credits"] == 3 and u["transcription_ids"] == ["a", "b"]
    assert el.describe_usage(u) == "ElevenLabs charged 15 credits · ≈ $0.20"


def test_usage_summary_falls_back_to_the_reported_cost_or_to_nothing():
    one = {"mic": {"model": "scribe_v2", "credits": 1, "seconds": 2.0, "reported_cost": 0.0001, "currency": "usd", "transcription_id": None}}
    u = el.summarize_usage(Config(), one)                                                        # no rate for scribe_v2
    assert u["cost_source"] == "reported" and u["cost"] == 0.0001 and u["rate_per_hour"] is None
    nothing = {"mic": {"model": "scribe_v2", "credits": None, "seconds": 2.0, "reported_cost": None, "currency": None, "transcription_id": None}}
    u = el.summarize_usage(Config(), nothing)
    assert u["credits"] is None and u["cost"] is None and el.describe_usage(u) == "ElevenLabs did not report what this cost."
    assert el.describe_usage(None) == ""


def test_pipeline_records_the_model_used_and_the_total_cost(tmp_path):
    def handler(request):
        fields = form_fields(request)
        if fields["model_id"] == ["scribe_v3"]:
            return unsupported(["scribe_v2"])
        credits = "12" if fields["diarize"] == ["true"] else "3"
        return httpx.Response(200, json=ok(words(("Hello", 0.0, 0.5, "speaker_0"), ("there.", 0.5, 1.0, "speaker_0"))),
                              headers={"character-cost": credits, "fiat-cost-before-overages": "0.002", "fiat-currency": "usd"})

    config = Config(api_key=KEY, prices=(("scribe_v2", 0.40),))
    session = make_session(tmp_path)
    _, meta = pipeline.transcribe_session(session, "tiny", engine="elevenlabs", eleven_config=config, dictionary=Dictionary(),
                                          eleven_client=httpx.Client(transport=httpx.MockTransport(handler)))
    assert meta["elevenlabs_model"] == "scribe_v2" and meta["elevenlabs_model_requested"] == "scribe_v3"      # fell back
    u = meta["elevenlabs_usage"]
    assert u["credits"] == 15 and u["seconds"] == 10.0                                                         # 2 tracks × 5 s billed
    assert u["cost"] == pytest.approx(10 / 3600 * 0.40, rel=1e-3) and u["rate_per_hour"] == 0.40
    md = session.raw_md.read_text()
    assert "Transcribed with ElevenLabs `scribe_v2` (scribe_v3 was not available)" in md
    assert "ElevenLabs charged 15 credits · ≈ $0.0011" in md
