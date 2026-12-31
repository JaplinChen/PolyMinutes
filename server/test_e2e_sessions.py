"""Sessions over HTTP: recording control, the subtitle socket, import, and what 404s."""

from __future__ import annotations

import asyncio
import io
import json
import shutil
import subprocess
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from . import asr_gpu, config, jobs, main, routes_sessions
from .e2e_support import seed_session, wait_for


def test_recording_lifecycle(client: TestClient) -> None:
    assert client.post("/api/recording/stop").status_code == 409
    status = client.get("/api/recording/status").json()
    assert status["recording"] is False and status["sessionId"] is None


def test_websocket_receives_config_and_events(client: TestClient) -> None:
    with client.websocket_connect("/ws/live") as ws:
        first = ws.receive_json()
        assert first["type"] == "config"
        assert "display" in first and "languages" in first

        # Publishing crosses the thread boundary the pipeline uses.
        threading.Thread(target=lambda: main.hub.publish({"type": "line", "line": {"id": 1}})).start()
        assert ws.receive_json()["line"]["id"] == 1


def test_websocket_announces_the_session(client: TestClient) -> None:
    """/live keys lines by start time within a meeting, so it must learn when the meeting changes."""
    with client.websocket_connect("/ws/live") as ws:
        first = ws.receive_json()
        assert "sessionId" in first and first["sessionId"] is None
        threading.Thread(target=lambda: main.hub.publish({"type": "session", "sessionId": 7})).start()
        assert ws.receive_json() == {"type": "session", "sessionId": 7}


def test_idle_websocket_is_pinged(client: TestClient) -> None:
    from . import routes_capture
    saved, routes_capture.PING_SECONDS = routes_capture.PING_SECONDS, 0.2
    try:
        with client.websocket_connect("/ws/live") as ws:
            assert ws.receive_json()["type"] == "config"
            assert ws.receive_json() == {"type": "ping"}
    finally:
        routes_capture.PING_SECONDS = saved


def test_known_voice_can_be_heard_and_renamed(client: TestClient) -> None:
    """A learned voice is only inspectable if you can play it back and fix the name on it."""
    import soundfile as sf

    wav = config.RECORDINGS_DIR / "voice.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), np.zeros(config.SAMPLE_RATE * 10, dtype="float32"), config.SAMPLE_RATE)

    session = main.store.start_session("now", str(wav))
    main.store.add_line(session, 5.0, "S1", "en", "hello", {})
    main.store.save_voiceprint(session, "S1", b"\x00" * 8)
    assert client.put(f"/api/sessions/{session}/speakers", json={"S1": "Ana"}).status_code == 200

    known = client.get("/api/speakers/known").json()
    assert [s["name"] for s in known] == ["Ana"] and known[0]["sessions"] >= 1

    clip = client.get("/api/speakers/known/Ana/clip", params={"session": session})
    assert clip.status_code == 200 and clip.headers["content-type"] == "audio/wav"
    heard, rate = sf.read(io.BytesIO(clip.content))
    assert len(heard) == main.CLIP_SECONDS * rate, len(heard)
    # No session = the newest one: the naming screen's compare button asks only what this person
    # sounds like, and requiring the parameter silently muted it (422 into an empty catch).
    latest = client.get("/api/speakers/known/Ana/clip")
    assert latest.status_code == 200 and latest.content == clip.content

    renamed = client.put("/api/speakers/known/Ana", json={"name": "Ana Lee"}).json()
    assert [s["name"] for s in renamed] == ["Ana Lee"]
    # The transcript must follow the rename, or it keeps showing a name that no longer exists.
    assert client.get(f"/api/sessions/{session}/lines").json()["speakers"]["S1"] == "Ana Lee"
    assert client.get("/api/speakers/known/Ana/clip",
                      params={"session": session}).status_code == 404

    assert client.delete("/api/speakers/known/Ana%20Lee").json() == []


def test_slash_names_reach_their_routes(client: TestClient) -> None:
    """The dashboard sends '/' as %2F, which Starlette decodes before routing; a plain {name} 404'd."""
    import soundfile as sf

    wav = config.RECORDINGS_DIR / "slash-voice.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), np.zeros(config.SAMPLE_RATE * 10, dtype="float32"), config.SAMPLE_RATE)
    session = main.store.start_session("now", str(wav))
    main.store.add_line(session, 1.0, "S1", "en", "hello there", {}, end_time=6.0)
    main.store.save_voiceprint(session, "S1", b"\x00" * 8)
    assert client.put(f"/api/sessions/{session}/speakers", json={"S1": "A/B"}).status_code == 200

    def entry(name: str) -> dict:
        return next(s for s in client.get("/api/speakers/known").json() if s["name"] == name)

    # Each suffix route must still win over the greedy rename/delete catch-alls.
    lang = config.load().languages[0]
    assert client.put("/api/speakers/known/A%2FB/language", json={"language": lang}).status_code == 200
    assert entry("A/B")["language"] == lang
    assert client.put("/api/speakers/known/A%2FB/department", json={"department": "R&D"}).status_code == 200
    assert entry("A/B")["department"] == "R&D"
    clip = client.get("/api/speakers/known/A%2FB/clip", params={"session": session})
    assert clip.status_code == 200 and clip.headers["content-type"] == "audio/wav"

    renamed = client.put("/api/speakers/known/A%2FB", json={"name": "C/D"}).json()
    assert "C/D" in [s["name"] for s in renamed] and "A/B" not in [s["name"] for s in renamed]
    assert client.delete("/api/speakers/known/C%2FD").status_code == 200
    assert all(s["name"] != "C/D" for s in client.get("/api/speakers/known").json())

    main.store.add_correction("x/y", "z")
    fixed = client.put("/api/corrections/x%2Fy", json={"right": "w"})
    assert fixed.status_code == 200 and {"x/y": "w"}.items() <= {c["wrong"]: c["right"] for c in fixed.json()}.items()
    client.delete("/api/corrections/x%2Fy")
    assert all(c["wrong"] != "x/y" for c in client.get("/api/corrections").json())


def test_an_identified_voice_survives_its_meetings_deletion(client: TestClient) -> None:
    """Deleting a meeting removes its wav — but an identified voice must keep a playable sample.

    The clip is harvested into the database at deletion time and only forgetting the voice itself
    removes it; otherwise "who does this name sound like" becomes unanswerable the day the last
    meeting they spoke in is cleaned up.
    """
    import soundfile as sf

    wav = config.RECORDINGS_DIR / "kept-voice.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), np.zeros(config.SAMPLE_RATE * 10, dtype="float32"), config.SAMPLE_RATE)
    siblings = [wav.with_suffix(".loopback.wav"), wav.with_name(wav.name + ".turns.json")]
    for path in siblings:
        path.write_bytes(b"x")

    session = main.store.start_session("now", str(wav))
    main.store.add_line(session, 1.0, "S1", "zh", "這段話夠長，聽得出是誰", {}, end_time=6.0)
    main.store.save_voiceprint(session, "S1", b"\x00" * 8)
    assert client.put(f"/api/sessions/{session}/speakers", json={"S1": "林保留"}).status_code == 200

    assert client.get(f"/api/speakers/known/%E6%9E%97%E4%BF%9D%E7%95%99/clip?session={session}").status_code == 200
    assert client.delete(f"/api/sessions/{session}").status_code == 200
    assert not wav.exists()
    assert not any(path.exists() for path in siblings)

    # The meeting and its wav are gone; the voice still plays, from the harvested clip.
    clip = client.get(f"/api/speakers/known/%E6%9E%97%E4%BF%9D%E7%95%99/clip?session={session}")
    assert clip.status_code == 200 and clip.headers["content-type"] == "audio/wav"
    sf.read(io.BytesIO(clip.content))  # valid WAV, not an empty blob

    kept = [s for s in client.get("/api/speakers/known").json() if s["name"] == "林保留"]
    # A harvested clip's meeting is deleted, so it carries no date or line text — only the id.
    assert kept and kept[0]["clip_sessions"] == [{"session": session, "started": None, "text": None}]

    # Manual forget is the one thing that removes it.
    client.delete("/api/speakers/known/%E6%9E%97%E4%BF%9D%E7%95%99")
    assert client.get(f"/api/speakers/known/%E6%9E%97%E4%BF%9D%E7%95%99/clip?session={session}").status_code == 404


def test_a_line_can_be_reassigned_to_another_speaker(client: TestClient) -> None:
    """The shared-mic collapse puts every line on one speaker; the human splits them back apart.

    Reassigning relabels the line and leaves the voiceprint alone — the centroid the clustering
    built from a collapsed speaker is the thing that was wrong.
    """
    wav = config.RECORDINGS_DIR / "split.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    import soundfile as sf
    sf.write(str(wav), np.zeros(config.SAMPLE_RATE * 10, dtype="float32"), config.SAMPLE_RATE)

    session = main.store.start_session("now", str(wav))
    a = main.store.add_line(session, 1.0, "S1", "en", "mine", {})
    b = main.store.add_line(session, 5.0, "S1", "en", "actually yours", {})

    moved = client.put(f"/api/sessions/{session}/lines/{b}/speaker", json={"speaker": "S2"})
    assert moved.status_code == 200, moved.text
    by_id = {l["id"]: l for l in moved.json()["lines"]}
    assert by_id[a]["speaker"] == "S1" and by_id[b]["speaker"] == "S2", by_id

    assert client.put(f"/api/sessions/{session}/lines/{b}/speaker", json={"speaker": ""}).status_code == 400
    assert client.put(f"/api/sessions/{session}/lines/99999/speaker", json={"speaker": "S2"}).status_code == 404


def test_several_codes_for_one_person_merge_into_one(client: TestClient) -> None:
    """The diariser splits one drifting voice into several codes; merging folds them back to one.

    Every absorbed line moves to the kept code, and the absorbed codes leave the meeting — the
    speaker list is derived from which codes still label a line.
    """
    session = main.store.start_session("now", "")
    a = main.store.add_line(session, 1.0, "S1", "en", "one", {})
    b = main.store.add_line(session, 5.0, "S17", "en", "two", {})
    c = main.store.add_line(session, 9.0, "S20", "en", "three", {})
    main.store.save_voiceprint(session, "S17", b"\x00" * 8)
    client.put(f"/api/sessions/{session}/speakers", json={"S1": "Vince", "S17": "Vince"})

    merged = client.post(f"/api/sessions/{session}/speakers/merge",
                         json={"into": "S1", "from": ["S17", "S20"]})
    assert merged.status_code == 200, merged.text
    by_id = {l["id"]: l["speaker"] for l in merged.json()["lines"]}
    assert by_id == {a: "S1", b: "S1", c: "S1"}, by_id
    # The absorbed codes are gone from the meeting: no line carries them, no name lingers.
    assert set(l["speaker"] for l in merged.json()["lines"]) == {"S1"}
    assert "S17" not in merged.json()["speakers"] and "S20" not in merged.json()["speakers"]
    assert main.store.voiceprint(session, "S17") is None

    assert client.post(f"/api/sessions/{session}/speakers/merge",
                       json={"into": "S1", "from": []}).status_code == 400


def test_unnamed_codes_get_a_who_it_sounds_like_hint(client: TestClient) -> None:
    """The pass only writes a name above KNOWN_SPEAKER_THRESHOLD; the near-misses it throws away
    are shown to the naming screen instead. Named codes, printless fragments and resemblances
    below the floor are all excluded — a hint feed full of noise teaches people to ignore it."""
    session = main.store.start_session("now", "")
    for i, code in enumerate(("S1", "S2", "S3", "S4")):
        main.store.add_line(session, float(i), code, "zh", f"第{i}句", {})
    close = np.array([1.0, 0.2, 0.0], dtype=np.float32)
    stranger = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    main.store.save_voiceprint(session, "S1", close.tobytes())
    main.store.save_voiceprint(session, "S2", stranger.tobytes())
    main.store.save_voiceprint(session, "S3", close.tobytes())
    main.store.set_speaker_name(session, "S3", "已命名者")
    main.store.remember_speaker("陳柏宇", np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes())

    r = client.get(f"/api/sessions/{session}/speakers/suggestions")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["S1"]["name"] == "陳柏宇" and body["S1"]["similarity"] >= 0.9, body
    assert "S2" not in body, "an orthogonal voice is below the floor — no hint"
    assert "S3" not in body, "a named code needs no hint"
    assert "S4" not in body, "a code without a voiceprint has nothing to compare"
    assert client.get("/api/sessions/999999/speakers/suggestions").status_code == 404

    # A second person nearly as close turns the hint into an open question: asserting either name
    # would be a coin flip, but hiding it robs the one screen built for a human to listen and pick.
    main.store.remember_speaker("聲紋近者", np.array([1.0, 0.05, 0.0], dtype=np.float32).tobytes())
    tied = client.get(f"/api/sessions/{session}/speakers/suggestions").json()["S1"]
    assert tied["basis"] == "unsure", tied
    assert tied["alternative"] and tied["alternative"]["name"] != tied["name"], tied
    assert {tied["name"], tied["alternative"]["name"]} == {"陳柏宇", "聲紋近者"}, tied
    assert tied["similarity"] > 0 and tied["alternative"]["similarity"] > 0, tied

    # Shared store, alphabetical order: leave neither the meeting nor the learned voice behind.
    client.delete("/api/speakers/known/%E9%99%B3%E6%9F%8F%E5%AE%87")
    client.delete("/api/speakers/known/%E8%81%B2%E7%B4%8B%E8%BF%91%E8%80%85")
    main.store.delete_session(session)


def test_merging_codes_joins_the_fragments_they_held_apart(client: TestClient) -> None:
    """A stutter's pieces handed to a phantom code stay separate lines only because the codes
    differ; folding the codes back together must also stitch the sentence back together."""
    session = main.store.start_session("now", "")
    main.store.add_line(session, 1.0, "S1", "zh", "這個專案我們", {}, end_time=3.0)
    main.store.add_line(session, 3.4, "S9", "zh", "呃就是說", {}, end_time=4.2)
    main.store.add_line(session, 4.6, "S1", "zh", "下週會給結論", {}, end_time=6.0)
    main.store.add_line(session, 20.0, "S1", "zh", "隔了很久的另一句", {}, end_time=22.0)

    merged = client.post(f"/api/sessions/{session}/speakers/merge",
                         json={"into": "S1", "from": ["S9"]})
    assert merged.status_code == 200, merged.text
    texts = [l["source"] for l in merged.json()["lines"]]
    # Three fragments stitched into one line; the distant sentence stays its own.
    assert len(texts) == 2, texts
    assert "這個專案我們" in texts[0] and "下週會給結論" in texts[0], texts
    assert "隔了很久" in texts[1], texts
    assert session in main.postmeeting.segment_calls


def test_a_session_exports_as_a_word_document(client: TestClient) -> None:
    """The enterprise deliverable is a .docx, and it has to carry the transcript, not just open."""
    session = main.store.start_session("now", "")
    main.store.add_line(session, 1.0, "S1", "en", "quarterly numbers", {"zh": "季度數字"})
    main.store.add_line(session, 5.0, "S2", "zh", "料號要確認", {})

    r = client.get(f"/api/sessions/{session}/docx")
    assert r.status_code == 200, r.text
    assert "wordprocessingml" in r.headers["content-type"], r.headers["content-type"]
    assert r.content[:2] == b"PK", "a .docx is a zip and must start with the zip magic"

    from docx import Document
    text = "\n".join(p.text for p in Document(io.BytesIO(r.content)).paragraphs)
    assert "quarterly numbers" in text and "料號要確認" in text, text
    assert "季度數字" in text, "translations must survive into the export"

    assert client.get("/api/sessions/99999/docx").status_code == 404


def test_importing_a_recording_makes_it_a_session(client: TestClient) -> None:
    """An uploaded file has to land as an ordinary session, or nothing can be learned from it."""
    if shutil.which("ffmpeg") is None:
        print("  (skipped: ffmpeg not installed)")
        return

    import soundfile as sf

    # Not named import-*: that prefix belongs to what the endpoint writes, and this test counts those.
    src = config.RECORDINGS_DIR / "fixture.m4a"
    src.parent.mkdir(parents=True, exist_ok=True)
    tone = np.sin(np.arange(config.SAMPLE_RATE * 3) * 0.05).astype("float32")
    raw = config.RECORDINGS_DIR / "fixture.wav"
    sf.write(str(raw), tone, config.SAMPLE_RATE)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), str(src)], check=True)

    before = len(client.get("/api/sessions").json())
    r = client.post("/api/sessions/import?filename=meeting.m4a", content=src.read_bytes())
    assert r.status_code == 200, r.text
    session_id = r.json()["id"]
    # The response carries the queued job's state. "refined" is fine too — the stubbed pass can
    # finish before the response is assembled; what matters is that a pass was queued at all.
    assert r.json()["state"] in ("refining", "refined"), r.text
    assert wait_for(lambda: session_id in main.postprocess.calls), "import never queued its pass"
    assert wait_for(lambda: (jobs.state(session_id) or {}).get("state") == "refined")

    listed = client.get("/api/sessions").json()
    assert len(listed) == before + 1
    imported = next(s for s in listed if s["id"] == session_id)
    # Ended, or /reprocess and the clip endpoint would treat it as still recording.
    assert imported["ended"] and Path(imported["wav_path"]).is_file()
    # The upload is kept, and reachable: watching a line is what the extracted wav cannot do.
    assert list(config.RECORDINGS_DIR.glob("import-*-meeting.m4a"))
    assert imported["hasVideo"]
    assert client.get(f"/api/sessions/{session_id}/video").status_code == 200

    assert client.post("/api/sessions/import?filename=empty.mp4", content=b"").status_code == 400
    assert client.post("/api/sessions/import?filename=x.mp4", content=b"not a video").status_code == 400
    # A rejected upload must leave nothing behind, or the next import inherits a stale wav.
    assert len(list(config.RECORDINGS_DIR.glob("import-*.wav"))) == 1

    # A second import in the same second must not overwrite the first one's audio.
    again = client.post("/api/sessions/import?filename=meeting.m4a", content=src.read_bytes())
    assert again.status_code == 200, again.text
    imports = [s for s in client.get("/api/sessions").json() if s["id"] in (session_id, again.json()["id"])]
    assert len({s["wav_path"] for s in imports}) == 2, imports


def test_importing_from_a_url_makes_it_a_session(client: TestClient) -> None:
    """A link is imported the way a file is: the fetch rides inside the refine job, so the
    response returns at once and a bad link is a failed job on the chip, not a hung request."""
    from . import ingest

    # Not a link, and no such file on the server: named as a path problem, not swallowed as a job.
    r = client.post("/api/sessions/import-url", json={"url": "\\\\nas\\nowhere\\gone.mp4"})
    assert r.status_code == 400 and "no file" in r.json()["detail"], r.text
    assert client.post("/api/sessions/import-url", json={}).status_code == 400

    real_have = ingest.have_downloader
    ingest.have_downloader = lambda: False
    try:
        r = client.post("/api/sessions/import-url", json={"url": "https://example.com/v"})
        assert r.status_code == 503, r.text
    finally:
        ingest.have_downloader = real_have

    if shutil.which("ffmpeg") is None or not ingest.have_downloader():
        print("  (skipped success path: ffmpeg or yt-dlp not installed)")
        return

    import soundfile as sf

    def fake_download(url: str, dest: Path) -> None:
        tone = np.sin(np.arange(config.SAMPLE_RATE * 2) * 0.05).astype("float32")
        raw = config.RECORDINGS_DIR / "urlfixture.wav"
        sf.write(str(raw), tone, config.SAMPLE_RATE)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), "-f", "mp4", str(dest)],
                       check=True)
        raw.unlink()

    real_download = ingest.download_audio
    real_subs = ingest.download_subtitles
    ingest.download_audio = fake_download
    # Subtitle probing hits the network; these checks are about the audio path.
    ingest.download_subtitles = lambda *a: None
    try:
        r = client.post("/api/sessions/import-url", json={"url": "https://example.com/talk"})
        assert r.status_code == 200 and r.json()["state"] in ("refining", "refined"), r.text
        session_id = r.json()["id"]
        assert wait_for(lambda: (jobs.state(session_id) or {}).get("state") == "refined")
    finally:
        ingest.download_audio = real_download

    imported = next(s for s in client.get("/api/sessions").json() if s["id"] == session_id)
    wav = Path(config.recording_path(imported["wav_path"]))
    assert imported["ended"] and wav.is_file() and wav.stat().st_size > 0
    assert session_id in main.postprocess.calls
    # The fetched media is not kept — only the extracted wav is.
    assert not list(config.RECORDINGS_DIR.glob("import-*.download"))
    wav.unlink(missing_ok=True)

    # A download that fails must surface on the job, with the tool's reason.
    ingest.download_audio = lambda url, dest: (_ for _ in ()).throw(ValueError("HTTP 404"))
    try:
        r = client.post("/api/sessions/import-url", json={"url": "https://example.com/gone"})
        failed = r.json()["id"]
        assert wait_for(lambda: (jobs.state(failed) or {}).get("state") == "failed")
        assert "404" in (jobs.state(failed) or {}).get("error", "")
    finally:
        ingest.download_audio = real_download
    Path(config.recording_path(
        next(s for s in client.get("/api/sessions").json() if s["id"] == failed)["wav_path"]
    )).unlink(missing_ok=True)

    # A non-link is a path the server reads directly — and the original must survive the import.
    shared = config.RECORDINGS_DIR / "share-fixture.m4a"
    fake_download("", shared)
    r = client.post("/api/sessions/import-url", json={"url": str(shared)})
    assert r.status_code == 200, r.text
    from_path = r.json()["id"]
    assert wait_for(lambda: (jobs.state(from_path) or {}).get("state") == "refined")
    kept = next(s for s in client.get("/api/sessions").json() if s["id"] == from_path)
    assert Path(config.recording_path(kept["wav_path"])).stat().st_size > 0
    assert shared.is_file(), "the source on the share must not be deleted"
    shared.unlink()
    Path(config.recording_path(kept["wav_path"])).unlink(missing_ok=True)

    # A link whose uploader wrote subtitles skips the decode: the cues become the transcript.
    def fake_subs(url, languages, dest_dir, stem):
        vtt = dest_dir / f"{stem}.en.vtt"
        vtt.write_text("WEBVTT\n\n00:00.000 --> 00:02.000\nhello there\n", encoding="utf-8")
        return vtt, "en"

    ingest.download_audio = fake_download
    ingest.download_subtitles = fake_subs
    try:
        r = client.post("/api/sessions/import-url", json={"url": "https://example.com/subbed"})
        subbed = r.json()["id"]
        assert wait_for(lambda: (jobs.state(subbed) or {}).get("state") == "refined")
    finally:
        ingest.download_audio = real_download
        ingest.download_subtitles = real_subs
    assert subbed in main.postprocess.subtitle_calls, "subtitles must feed the subtitle path"
    assert subbed not in main.postprocess.calls, "with subtitles there must be no decode"
    row = next(s for s in client.get("/api/sessions").json() if s["id"] == subbed)
    wav = Path(config.recording_path(row["wav_path"]))
    assert wav.stat().st_size > 0, "the audio is still fetched for playback and reprocess"
    assert not list(config.RECORDINGS_DIR.glob("import-*.vtt")), "the vtt is not kept"
    wav.unlink(missing_ok=True)


def test_subtitle_cues_become_ordinary_translated_lines(tmp: Path) -> None:
    """The real subtitle path — parse_vtt through subtitle_session — off the stubs: cues land as
    S1 lines with translations from the shared row loop, and markup/karaoke tags are stripped."""
    from . import ingest, postprocess as postprocess_mod
    from .e2e_support import StubTranslator

    vtt = tmp / "talk.en.vtt"
    vtt.write_text(
        "WEBVTT\nKind: captions\n\n"
        "1\n00:01.000 --> 00:03,500\n<c.yellow>Hello</c> <b>everyone</b>\n\n"
        "NOTE a comment block with no timestamp\n\n"
        "2\n01:00:00.000 --> 01:00:02.000\nsecond line\nwrapped onto two\n\n"
        "00:05.000 --> 00:06.000\n   \n",  # tag-only/blank cue must be dropped
        encoding="utf-8")
    cues = ingest.parse_vtt(vtt)
    assert cues == [(1.0, 3.5, "Hello everyone"), (3600.0, 3602.0, "second line wrapped onto two")]

    session_id = main.store.start_session("2026-01-01T09:00:00", str(tmp / "talk.wav"))
    main.store.end_session(session_id, "2026-01-01T10:00:00")
    main.state["cfg"].languages = ["en", "zh"]
    rows = postprocess_mod.subtitle_session(main.store, session_id, cues, "en",
                                            main.state["cfg"], StubTranslator())
    stored = main.store.lines(session_id)
    assert len(stored) == 2 and all(l["speaker"] == "S1" for l in stored)
    assert stored[0]["lang"] == "en" and stored[0]["source"] == "Hello everyone"
    assert stored[0]["translations"]["zh"] == "[zh] Hello everyone"
    assert rows[1]["start"] == 3600.0

    try:
        postprocess_mod.subtitle_session(main.store, session_id, [], "en", main.state["cfg"])
        raise AssertionError("an empty cue list must not wipe the transcript")
    except ValueError:
        pass
    assert len(main.store.lines(session_id)) == 2


def test_recordings_survive_a_renamed_project_directory(tmp: Path) -> None:
    """Stored paths must not pin a recording to the folder name the project had that day.

    Renaming the project once stranded every session: wav_path held an absolute path into the old
    directory, and nothing reads a session without reading its audio. Not reachable through the
    API — `isolate` puts recordings outside the repo root, which is exactly the case that stays
    absolute — so the three pieces are checked where they live.
    """
    import sqlite3

    from . import schema, store as store_mod

    under_root = config.ROOT / "recordings" / "meeting.wav"
    assert store_mod._portable(str(under_root)) == "recordings/meeting.wav"
    # Nothing to be relative to: kept as given rather than mangled into a wrong path.
    outside = tmp.resolve() / "elsewhere.wav"
    assert store_mod._portable(str(outside)) == str(outside)

    assert config.recording_path("recordings/meeting.wav") == under_root
    assert config.recording_path(str(outside)) == outside

    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.execute("CREATE TABLE session (id INTEGER PRIMARY KEY, wav_path TEXT NOT NULL)")
    # Absolute, and built from a real path so this reads the same on the mac side of the project.
    stale = tmp.resolve() / "OldProjectName" / "recordings" / "old.wav"
    rows = [(1, str(stale)),
            (2, "recordings/already-relative.wav"),
            (3, str(outside))]
    db.executemany("INSERT INTO session (id, wav_path) VALUES (?,?)", rows)
    schema._relativise_recordings(db)
    after = {r["id"]: r["wav_path"] for r in db.execute("SELECT id, wav_path FROM session")}
    db.close()
    assert after[1] == "recordings/old.wav", after
    # Untouched: one is already relative, and the other was deliberately stored outside the project.
    assert after[2] == "recordings/already-relative.wav" and after[3] == str(outside), after


def test_import_decodes_off_the_event_loop(client: TestClient) -> None:
    """ffmpeg and the ASR decode are blocking; on the event loop they freeze every other request —
    a live meeting's subtitle socket included — for the length of the import. They must run in a
    worker thread. Proven by whether extract_audio sees a running loop in its own thread."""
    if shutil.which("ffmpeg") is None:
        print("  (skipped: ffmpeg not installed)")
        return

    import soundfile as sf

    from . import ingest

    src = config.RECORDINGS_DIR / "loopprobe.m4a"
    src.parent.mkdir(parents=True, exist_ok=True)
    tone = np.sin(np.arange(config.SAMPLE_RATE * 2) * 0.05).astype("float32")
    raw = config.RECORDINGS_DIR / "loopprobe.wav"
    sf.write(str(raw), tone, config.SAMPLE_RATE)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(raw), str(src)], check=True)

    real = ingest.extract_audio
    saw: dict[str, bool] = {}

    def spy(s: Path, d: Path) -> None:
        try:
            asyncio.get_running_loop()
            saw["on_loop"] = True
        except RuntimeError:
            saw["on_loop"] = False
        return real(s, d)

    ingest.extract_audio = spy
    try:
        r = client.post("/api/sessions/import?filename=probe.m4a", content=src.read_bytes())
    finally:
        ingest.extract_audio = real

    assert r.status_code == 200, r.text
    assert saw.get("on_loop") is False, "import decode ran on the event loop thread"

    # Let the queued pass finish before deleting the wav from under it.
    wait_for(lambda: (jobs.state(r.json()["id"]) or {}).get("state") == "refined")
    # Shared RECORDINGS_DIR: leave no import-*.wav behind, or the next import test miscounts.
    imported = next(s for s in client.get("/api/sessions").json() if s["id"] == r.json()["id"])
    Path(imported["wav_path"]).unlink(missing_ok=True)
    raw.unlink(missing_ok=True)
    src.unlink(missing_ok=True)


def test_summary_lifecycle_none_then_stored_then_stale(client: TestClient) -> None:
    """The three answers to "where is my summary": never ran, here it is, and it is out of date."""
    jobs.reset()
    session_id = seed_session("summary-life.wav")

    body = client.get(f"/api/sessions/{session_id}/summary").json()
    assert body["state"] == "none" and body["summary"] is None, body
    assert client.get("/api/sessions/999999/summary").status_code == 404

    rev = main.store.session(session_id)["lines_rev"]
    main.store.set_summary(session_id, json.dumps(
        {"zh": {"title": "週會", "summary": "談了排程", "decisions": ["交期延後"],
                "actions": [{"text": "追蹤供應商", "speaker": "S1"}]}}, ensure_ascii=False),
        "ok", rev, "2026-08-05T10:00:00")

    body = client.get(f"/api/sessions/{session_id}/summary").json()
    assert body["state"] == "ok" and not body["stale"], body
    assert body["summary"]["zh"]["title"] == "週會", body

    # Editing a line moves the revision; the same summary now admits it is stale.
    line_id = main.store.lines(session_id)[0]["id"]
    main.store.update_line(line_id, "改過的一行", {})
    body = client.get(f"/api/sessions/{session_id}/summary").json()
    assert body["stale"] is True, body


def test_regenerating_a_fresh_summary_is_refused(client: TestClient) -> None:
    """No auth in front of this endpoint, and every call spends money or minutes of compute."""
    import time as _time

    jobs.reset()
    session_id = seed_session("summary-cool.wav")
    rev = main.store.session(session_id)["lines_rev"]
    now = _time.strftime("%Y-%m-%dT%H:%M:%S")
    main.store.set_summary(session_id, "{}", "ok", rev, now)

    assert client.post(f"/api/sessions/{session_id}/summarize").status_code == 429

    # A stale summary is exempt: regenerating it is the point of tracking staleness.
    line_id = main.store.lines(session_id)[0]["id"]
    main.store.update_line(line_id, "剛改的一行", {})
    r = client.post(f"/api/sessions/{session_id}/summarize")
    assert r.status_code == 200, r.text
    jobs.cancel_all(wait=2.0)

    # And a failed summary is also exempt — retrying a failure is not abuse.
    main.store.set_summary(session_id, "{}", "failed",
                           main.store.session(session_id)["lines_rev"], now)
    jobs.reset()
    r = client.post(f"/api/sessions/{session_id}/summarize")
    assert r.status_code == 200, r.text
    jobs.cancel_all(wait=2.0)


def test_markdown_export_carries_the_summary(client: TestClient) -> None:
    """The export's reader was not in the room; the summary rides along, staleness admitted."""
    jobs.reset()
    session_id = seed_session("summary-md.wav")
    rev = main.store.session(session_id)["lines_rev"]
    main.store.set_summary(session_id, json.dumps(
        {"zh": {"title": "產線週會", "summary": "確認委外排程。", "decisions": ["交期延到週五"],
                "actions": [{"text": "回覆採購單", "speaker": "S1"}],
                "risks": [{"text": "供應商缺料", "line": None}],
                "open_questions": [{"text": "是否加班", "line": None}]},
         "en": {"title": "Line weekly", "summary": "Confirmed outsourcing schedule.",
                "decisions": [], "actions": []}}, ensure_ascii=False),
        "ok", rev, "2026-08-05T10:00:00")
    main.store.set_speaker_name(session_id, "S1", "陳經理")

    md = client.get(f"/api/sessions/{session_id}/markdown").text
    assert "## 會議摘要" in md and "產線週會" in md and "Line weekly" in md, md[:400]
    assert "陳經理：回覆採購單" in md, md
    from docx import Document
    word = Document(io.BytesIO(client.get(f"/api/sessions/{session_id}/docx").content)).paragraphs
    for heading, item in (("決議", "交期延到週五"), ("風險與待確認", "供應商缺料"), ("未決議題與推測", "是否加班")):
        assert f"**{heading}**\n\n- {item}" in md, md
        assert item in [p.text for p in word], heading
        assert any(p.text == heading and p.runs[0].bold for p in word), heading
    assert "⚠" not in md

    # Post-summary edits surface as a warning, not as silence.
    line_id = main.store.lines(session_id)[0]["id"]
    main.store.update_line(line_id, "後來改的", {})
    md = client.get(f"/api/sessions/{session_id}/markdown").text
    assert "摘要生成後逐字稿曾被修改" in md

    # A failed summary never reaches the export.
    main.store.set_summary(session_id, "{}", "failed", 0, "2026-08-05T10:00:00")
    md = client.get(f"/api/sessions/{session_id}/markdown").text
    assert "## 會議摘要" not in md


def test_unknown_api_path_is_json_404(client: TestClient) -> None:
    r = client.get("/api/definitely-not-a-route")
    assert r.status_code == 404
    assert r.headers["content-type"].startswith("application/json")

    # Whatever the method: a 405 here would report "wrong method" for a route that does not exist,
    # which is exactly how a server running older code presents itself.
    for send in (client.post, client.put, client.delete):
        r = send("/api/definitely-not-a-route")
        assert r.status_code == 404, (send.__name__, r.status_code)
        assert r.headers["content-type"].startswith("application/json")


def test_rerunning_a_line_refuses_what_it_should(client: TestClient) -> None:
    """The rerun endpoint has no authentication in front of it, so its guards are the only ones."""
    jobs.reset()
    session_id = seed_session("rerun.wav")
    line_id = main.store.lines(session_id)[0]["id"]

    assert client.post(f"/api/sessions/{session_id}/lines/999999/rerun").status_code == 404
    assert client.post(f"/api/sessions/999999/lines/{line_id}/rerun").status_code == 404

    # A line id belonging to another session must not be reachable through this session's path.
    other = seed_session("rerun-other.wav")
    other_line = main.store.lines(other)[0]["id"]
    assert client.post(f"/api/sessions/{session_id}/lines/{other_line}/rerun").status_code == 404

    # Not while that session is recording: the wav is still being written.
    main.state["session"] = session_id
    try:
        assert client.post(f"/api/sessions/{session_id}/lines/{line_id}/rerun").status_code == 409
    finally:
        main.state["session"] = None

    # A line with no duration is refused rather than decoded as a 60-second span.
    main.store.replace_line(line_id, "一行", "zh", {}, "ok")
    assert client.post(f"/api/sessions/{session_id}/lines/{line_id}/rerun").status_code == 400


def test_a_rerun_falls_back_to_an_unbiased_decode(client: TestClient) -> None:
    """The glossary prompt looped one 42-second line into 智慧化工廠 thirty times — refused as
    degenerate — and the re-run kept failing, while the same clip decoded cleanly without it."""
    import soundfile as sf

    class PromptLocked:
        _hotwords = "智慧化工廠"

        def transcribe(self, samples, language):
            return "", language

        def transcribe_unbiased(self, samples, language):
            self.last_confidence = [-1.2]
            return "數位化智慧化工廠的部分", language

    jobs.reset()
    session_id = seed_session("rerun-unbiased.wav")
    sf.write(str(config.RECORDINGS_DIR / "rerun-unbiased.wav"),
             np.zeros(config.SAMPLE_RATE * 2, dtype=np.float32), config.SAMPLE_RATE)
    line = main.store.lines(session_id)[0]
    main.store._db.execute("UPDATE line SET end_time=1.5 WHERE id=?", (line["id"],))

    original = asr_gpu.maybe
    asr_gpu.maybe = lambda *a, **k: PromptLocked()
    try:
        r = client.post(f"/api/sessions/{session_id}/lines/{line['id']}/rerun")
    finally:
        asr_gpu.maybe = original
    assert r.status_code == 200, r.text
    rerun = main.store.lines(session_id)[0]
    assert rerun["source"] == "數位化智慧化工廠的部分"
    assert rerun["confidence"] == -1.2, rerun  # still a guess, so it keeps its fade


def test_unnamed_speaker_can_be_heard_before_naming(client: TestClient) -> None:
    """The naming screen shows S1..S35 and asks who they are; it has to let you hear them.

    /api/speakers/known/{name}/clip resolves a voice through the name attached to it, so it can only
    play back a speaker who has already been identified — no use to the screen doing the identifying.
    """
    import soundfile as sf

    wav = config.RECORDINGS_DIR / "unnamed.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), np.zeros(config.SAMPLE_RATE * 30, dtype="float32"), config.SAMPLE_RATE)

    session = main.store.start_session("now", str(wav))
    # "謝謝" first and longer speech later: picking the earliest line would play the useless one.
    main.store.add_line(session, 1.0, "S1", "zh", "謝謝", {}, end_time=1.4)
    main.store.add_line(session, 12.0, "S1", "zh", "這段話長得多，聽得出是誰", {}, end_time=20.0)
    main.store.add_line(session, 3.0, "S2", "zh", "另一個人", {}, end_time=5.0)

    # Nobody has been named — the endpoint keyed on names finds nothing to play.
    assert client.get(f"/api/speakers/known/S1/clip?session={session}").status_code == 404

    clip = client.get(f"/api/sessions/{session}/speakers/S1/clip")
    assert clip.status_code == 200 and clip.headers["content-type"] == "audio/wav"
    heard, rate = sf.read(io.BytesIO(clip.content))
    assert len(heard) == main.CLIP_SECONDS * rate, len(heard)

    # Which line it picked cannot be heard — the fixture is silence — so assert it directly:
    # the 8-second utterance at 12.0s, not the 0.4-second "謝謝" that comes first. Its head is
    # shaved by SAMPLE_EDGE_TRIM: the line follows S2, and a handover edge is where the other
    # voice sits.
    got = main.store.session_speaker_sample(session, "S1")
    assert got is not None and got[0] == str(wav)
    assert (round(got[1], 3), round(got[2], 3)) == (12.6, 7.4)

    assert client.get(f"/api/sessions/{session}/speakers/S2/clip").status_code == 200
    assert client.get(f"/api/sessions/{session}/speakers/S9/clip").status_code == 404
    assert client.get(f"/api/sessions/999999/speakers/S1/clip").status_code == 404


def test_a_sample_never_runs_past_the_utterance_it_came_from(client: TestClient) -> None:
    """A speaker whose longest utterance is short must not be sampled over the next person.

    Four seconds from the start of a two-second answer is two seconds of whoever spoke next, and a
    sample holding two voices cannot answer the only question the naming screen asks. Measured on a
    real meeting before this: 5 of 14 sampled speakers had someone else starting inside the clip.
    """
    import soundfile as sf

    wav = config.RECORDINGS_DIR / "short-turn.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), np.zeros(config.SAMPLE_RATE * 30, dtype="float32"), config.SAMPLE_RATE)

    session = main.store.start_session("now", str(wav))
    main.store.add_line(session, 2.0, "S1", "zh", "好 沒問題", {}, end_time=4.0)
    main.store.add_line(session, 4.1, "S2", "zh", "接下來換我報告這一段", {}, end_time=12.0)

    # 1.5s, not 2.0: S2 speaks right after, so the tail edge is shaved (capped at span/4).
    heard, rate = sf.read(io.BytesIO(client.get(f"/api/sessions/{session}/speakers/S1/clip").content))
    assert len(heard) == 1.5 * rate, f"{len(heard)/rate}s played of a 2s utterance"

    # The long one is still capped at CLIP_SECONDS: the question is whose voice, not what was said.
    heard, rate = sf.read(io.BytesIO(client.get(f"/api/sessions/{session}/speakers/S2/clip").content))
    assert len(heard) == main.CLIP_SECONDS * rate

    # A transcript written before end_time existed has nothing to bound the clip with, and still
    # has to play something.
    main.store.add_line(session, 20.0, "S3", "zh", "沒有結束時間的舊資料", {})
    heard, rate = sf.read(io.BytesIO(client.get(f"/api/sessions/{session}/speakers/S3/clip").content))
    assert len(heard) == main.CLIP_SECONDS * rate


def test_a_sample_avoids_the_longest_line_and_plays_the_middle(client: TestClient) -> None:
    """The longest line is the dirtiest sample: a line is long exactly when the segmenter missed a
    speaker turn inside it. Prefer a mid-length utterance, and cut the clip from its middle — the
    edges are where the other voice sits."""
    import soundfile as sf

    wav = config.RECORDINGS_DIR / "clean-sample.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    # Nonzero audio only inside 18s–22s: the middle of the 10s–30s utterance. A clip cut from the
    # head would read silence; only a centred cut reads ones.
    audio = np.zeros(config.SAMPLE_RATE * 40, dtype="float32")
    audio[config.SAMPLE_RATE * 18:config.SAMPLE_RATE * 22] = 1.0
    sf.write(str(wav), audio, config.SAMPLE_RATE)

    session = main.store.start_session("now", str(wav))
    main.store.add_line(session, 0.0, "S1", "zh", "六十秒的超長句最可能藏著漏切的換手", {}, end_time=60.0)
    main.store.add_line(session, 10.0, "S1", "zh", "二十秒的中等句比較乾淨", {}, end_time=30.0)
    main.store.add_line(session, 31.0, "S1", "zh", "謝謝", {}, end_time=31.5)

    # The 20s line wins over both the 60s monster and the sub-3s "謝謝".
    assert main.store.session_speaker_sample(session, "S1") == (str(wav), 10.0, 20.0)

    heard, rate = sf.read(io.BytesIO(client.get(f"/api/sessions/{session}/speakers/S1/clip").content))
    assert len(heard) == main.CLIP_SECONDS * rate
    assert float(np.abs(heard).mean()) > 0.9, "the clip must come from the utterance's middle"

    # A line's own clip still plays from its start, whole: 10s–30s, capped at 60s elsewhere.
    line_id = next(l["id"] for l in main.store.lines(session) if l["start"] == 10.0)
    heard, rate = sf.read(io.BytesIO(client.get(f"/api/sessions/{session}/lines/{line_id}/clip").content))
    assert len(heard) == 20.0 * rate, "a line clip is the whole line, not a centred slice"

    main.store.delete_session(session)


def test_a_sample_slides_off_an_interruption_inside_the_line(client: TestClient) -> None:
    """The clip must dodge a voice the splitter deliberately left in the line.

    Every other rule here compares a line against its neighbours, so an interruption *inside* one is
    invisible to all of them — and under MIN_PIECE_SECONDS the splitter folds such a turn away
    rather than spend a transcript line on it, which is right for reading and wrong for a clip whose
    only job is one voice. Measured on a real meeting: a 0.44s interruption 3.6s into the chosen
    line landed inside the four seconds played, and the naming screen asked whose voice it was.
    """
    import json

    import soundfile as sf

    from . import diarize

    wav = config.RECORDINGS_DIR / "interruption-inside.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    # Loud only where the other speaker is, so a clip holding him is audible as a nonzero mean.
    audio = np.zeros(config.SAMPLE_RATE * 30, dtype="float32")
    audio[int(config.SAMPLE_RATE * 15.4):int(config.SAMPLE_RATE * 15.9)] = 1.0
    sf.write(str(wav), audio, config.SAMPLE_RATE)
    diarize._cache_path(wav).write_text(json.dumps({
        "key": diarize._turns_key(wav, config.SPEAKER_THRESHOLD), "duration": 30.0,
        # S1 holds the whole line; somebody else interrupts for 0.5s, 5.4s in.
        "turns": [[10.0, 20.0, 0], [15.4, 15.9, 1]]}), encoding="utf-8")

    session = main.store.start_session("now", str(wav))
    main.store.add_line(session, 10.0, "S1", "zh", "被插話打斷的十秒句", {}, end_time=20.0)
    try:
        heard, rate = sf.read(io.BytesIO(
            client.get(f"/api/sessions/{session}/speakers/S1/clip").content))
        assert len(heard) == main.CLIP_SECONDS * rate
        # The centred cut would have run 13.0s-17.0s and carried the interruption whole.
        assert float(np.abs(heard).mean()) == 0.0, "the clip still holds the other voice"
    finally:
        main.store.delete_session(session)
        diarize._cache_path(wav).unlink(missing_ok=True)
        wav.unlink(missing_ok=True)


def test_a_sample_prefers_mid_monologue_over_a_speaker_boundary(client: TestClient) -> None:
    """A line flanked by other speakers sits exactly where a missed turn leaves their voice in it.

    Found on a real import: the sample rule picked a 7.8s line wedged between two other people
    while the same speaker had a 7.3s line inside his own monologue. Duration proximity must not
    outrank being nowhere near a speaker change.
    """
    import soundfile as sf

    wav = config.RECORDINGS_DIR / "boundary-sample.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), np.zeros(config.SAMPLE_RATE * 60, dtype="float32"), config.SAMPLE_RATE)

    session = main.store.start_session("now", str(wav))
    # An 8s line wedged between two other speakers — ideal length, dirtiest position.
    main.store.add_line(session, 0.0, "S2", "zh", "前一位", {}, end_time=9.5)
    main.store.add_line(session, 10.0, "S1", "zh", "夾在別人中間的八秒句", {}, end_time=18.0)
    main.store.add_line(session, 18.5, "S3", "zh", "後一位", {}, end_time=20.0)
    # A 5s line inside S1's own monologue — farther from eight, nowhere near a boundary.
    main.store.add_line(session, 30.0, "S1", "zh", "獨白第一句", {}, end_time=36.0)
    main.store.add_line(session, 36.5, "S1", "zh", "獨白中段的五秒句", {}, end_time=41.5)
    main.store.add_line(session, 42.0, "S1", "zh", "獨白最後一句", {}, end_time=50.0)

    assert main.store.session_speaker_sample(session, "S1") == (str(wav), 36.5, 5.0)

    # The named path applies the same rule.
    main.store.set_speaker_name(session, "S1", "邊界測試員")
    assert main.store.speaker_sample("邊界測試員", session) == (str(wav), 36.5, 5.0)

    main.store.delete_session(session)
    wav.unlink(missing_ok=True)


def test_a_learned_correction_can_be_fixed_in_place(client: TestClient) -> None:
    """Deleting and re-learning means reproducing the line it came from, which a typo rarely is."""
    session = seed_session("editable.wav")
    # This suite shares one store in one global order, so a check that seeds rows has to remove
    # them again — a later one asserts the exact contents of this table.
    before = len(client.get("/api/corrections").json())
    main.store.add_correction("缺消疫", "切削夜")
    main.store.add_correction("CNT", "吸菸")

    # The right-hand side was itself mistyped: fix it without touching what it matches.
    fixed = client.put("/api/corrections/缺消疫", json={"right": "切削液"}).json()
    assert {c["wrong"]: c["right"] for c in fixed}["缺消疫"] == "切削液"

    # The left-hand side is the key, so changing it is a rename: the old text stops matching.
    renamed = client.put("/api/corrections/缺消疫", json={"wrong": "缺خ疫", "right": "切削液"}).json()
    pairs = {c["wrong"]: c["right"] for c in renamed}
    assert "缺消疫" not in pairs and pairs["缺خ疫"] == "切削液"

    # Renaming onto an existing pair would drop whichever one the user was not looking at.
    assert client.put("/api/corrections/缺خ疫", json={"wrong": "CNT", "right": "切削液"}).status_code == 400
    assert client.put("/api/corrections/缺خ疫", json={"right": ""}).status_code == 400
    assert client.put("/api/corrections/缺خ疫", json={"wrong": "同", "right": "同"}).status_code == 400
    assert client.put("/api/corrections/nothing-here", json={"right": "x"}).status_code == 404

    # The rejected edits above left nothing behind: still the two seeded here and whatever existed.
    assert len(client.get("/api/corrections").json()) == before + 2
    assert client.get(f"/api/sessions/{session}/lines").status_code == 200

    client.delete("/api/corrections/缺خ疫")
    client.delete("/api/corrections/CNT")
    assert len(client.get("/api/corrections").json()) == before


def test_learning_the_inverse_of_a_rule_forgets_the_original(client: TestClient) -> None:
    """首先→昨天 plus 昨天→首先 flips whichever word the speaker actually said, every pass."""
    before = len(client.get("/api/corrections").json())
    main.store.add_correction("首先", "昨天")
    main.store.add_correction("昨天", "首先")
    pairs = {c["wrong"]: c["right"] for c in client.get("/api/corrections").json()}
    assert "首先" not in pairs and "昨天" not in pairs
    assert len(client.get("/api/corrections").json()) == before


def test_a_transcript_line_can_be_played_back(client: TestClient) -> None:
    """Correcting a line means judging text against audio; the page had only the text."""
    import soundfile as sf

    wav = config.RECORDINGS_DIR / "playable.wav"
    wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(wav), np.zeros(config.SAMPLE_RATE * 120, dtype="float32"), config.SAMPLE_RATE)

    session = main.store.start_session("now", str(wav))
    short = main.store.add_line(session, 2.0, "S1", "zh", "短句", {}, end_time=5.0)
    # Longer than the 4s a voice sample uses: a sentence cut off there cannot be checked.
    long = main.store.add_line(session, 10.0, "S1", "zh", "很長的一句話", {}, end_time=25.0)
    unbounded = main.store.add_line(session, 40.0, "S1", "zh", "沒有結束時間", {})

    heard, rate = sf.read(io.BytesIO(client.get(f"/api/sessions/{session}/lines/{short}/clip").content))
    assert len(heard) == 3 * rate, len(heard)

    heard, rate = sf.read(io.BytesIO(client.get(f"/api/sessions/{session}/lines/{long}/clip").content))
    assert len(heard) == 15 * rate, len(heard)

    # No end_time: falls back to the sample length rather than reading to the end of the meeting.
    heard, rate = sf.read(io.BytesIO(client.get(f"/api/sessions/{session}/lines/{unbounded}/clip").content))
    assert len(heard) == main.CLIP_SECONDS * rate, len(heard)

    # A line id from another session must not be playable through this one's recording.
    other = seed_session("elsewhere.wav")
    assert client.get(f"/api/sessions/{other}/lines/{short}/clip").status_code == 404
    assert client.get(f"/api/sessions/{session}/lines/999999/clip").status_code == 404


def test_a_session_exports_as_markdown(client: TestClient) -> None:
    """The point of correcting 943 lines is taking the result somewhere else."""
    session = seed_session("exportable.wav")
    main.store.add_line(session, 65.0, "S2", "zh", "切削液要換了", {"en": "the coolant needs changing"})
    main.store.set_speaker_name(session, "S2", "王經理")

    md = client.get(f"/api/sessions/{session}/markdown")
    assert md.status_code == 200
    assert md.headers["content-type"].startswith("text/markdown")
    body = md.text

    # A named speaker appears by name; one nobody named is still listed, marked as such.
    assert "- **王經理**" in body
    assert "（未命名）" in body

    # Timestamp, speaker and the line itself, with the translation stacked under it.
    assert "**[1:05] 王經理**" in body
    assert "> 切削液要換了" in body
    assert "> _en_ the coolant needs changing" in body

    assert client.get("/api/sessions/999999/markdown").status_code == 404


def test_a_session_exports_as_subtitles(client: TestClient) -> None:
    """A transcript is only subtitles if the cues are well-formed for a player that never saw us."""
    session = main.store.start_session("now", "")
    # Overlapping speech: the first line's end runs past the second's start.
    main.store.add_line(session, 3661.5, "S1", "zh", "切削液要換了",
                        {"en": "the coolant needs changing"}, end_time=3666.0)
    main.store.add_line(session, 3664.0, "S2", "zh", "a < b & c", {}, end_time=3665.0)
    # An old line with no end time at all.
    main.store.add_line(session, 3700.0, "S1", "zh", "沒有結束時間的一句", {})
    main.store.set_speaker_name(session, "S1", "王經理")

    r = client.get(f"/api/sessions/{session}/vtt")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/vtt"), r.headers["content-type"]
    body = r.text
    assert body.startswith("WEBVTT\n"), body[:40]

    # Hours, and milliseconds, both of which a naive mm:ss stamp gets wrong.
    assert "01:01:01.500 --> " in body, body
    # Clamped to the next cue's start rather than overlapping it.
    assert "01:01:01.500 --> 01:01:04.000" in body, body
    # A named speaker rides in the voice tag; markup in the text is escaped, not emitted.
    assert "<v 王經理>切削液要換了" in body, body
    assert "<v S2>a &lt; b &amp; c" in body, body
    # No end_time still produces a cue with positive duration.
    assert "01:01:40.000 --> 01:01:42.000" in body, body

    # A translation track carries only the lines that have that translation.
    en = client.get(f"/api/sessions/{session}/vtt", params={"lang": "en"}).text
    assert "the coolant needs changing" in en, en
    assert "沒有結束時間" not in en, en
    # Nothing translated into Vietnamese: a valid, empty track beats a 404.
    assert client.get(f"/api/sessions/{session}/vtt", params={"lang": "vi"}).text.strip() == "WEBVTT"

    assert client.get("/api/sessions/999999/vtt").status_code == 404

    # Rounding happens in milliseconds: carrying a rounded fraction of a second on its own
    # writes `.1000`, and a player that meets one drops the rest of the file.
    from .postprocess import _vtt_time
    assert _vtt_time(3.9996) == "00:00:04.000"
    assert _vtt_time(3599.9995) == "01:00:00.000"


def test_starting_without_models_says_which_file_is_missing(client: TestClient) -> None:
    """The one thing a first run gets wrong, and the app knows exactly what it is.

    Loading the recogniser happens while the request is still open, so a missing weights file left
    the route as an unhandled FileNotFoundError — a bare 500 with no body, which the dashboard can
    only render as "HTTP 500". The exception names the file; the answer is to say so.
    """
    import os

    from . import audio

    cfg = main.state["cfg"]
    saved = (cfg.whisper_model, config.WHISPER_DIRS["small"], audio.candidate_devices,
             os.environ.get("POLYMINUTES_NO_GPU"))
    # Deterministic on any machine: point the size this config resolves to at a path that is not
    # there (whisper_dir falls back to "small" for anything it does not know), keep the GPU
    # recogniser out of it since that one would succeed, and stub device resolution because it runs
    # first and fails on any runner without a virtual audio device.
    cfg.whisper_model = "small"
    config.WHISPER_DIRS["small"] = config.MODELS_DIR / "definitely-not-downloaded"
    audio.candidate_devices = lambda fragment: [None]
    os.environ["POLYMINUTES_NO_GPU"] = "1"
    try:
        started = client.post("/api/recording/start")
    finally:
        cfg.whisper_model, config.WHISPER_DIRS["small"], audio.candidate_devices, no_gpu = saved
        if no_gpu is None:
            os.environ.pop("POLYMINUTES_NO_GPU", None)
        else:
            os.environ["POLYMINUTES_NO_GPU"] = no_gpu

    assert started.status_code != 500, started.text
    assert started.status_code == 503, f"{started.status_code}: {started.text}"
    detail = started.json()["detail"]
    assert "model" in detail.lower(), detail
    # It has to name the thing to go and get, not just say something is missing.
    assert "whisper" in detail.lower() or "weights" in detail.lower(), detail

    # And the failed start must not leave the card claimed or a session half-open.
    assert client.get("/api/recording/status").json()["recording"] is False


def _seed_idiolect(name: str, phrases: tuple[str, str], count: int = 60) -> tuple[int, str]:
    """One meeting where `name` speaks `count` lines carrying a distinctive verbal tic."""
    session = main.store.start_session("now", "")
    for i in range(count):
        main.store.add_line(session, float(i), "S1", "zh",
                            f"{phrases[0]}第{i}個進度我們再確認{phrases[1]}", {})
    main.store.set_speaker_name(session, "S1", name)
    return session, "S1"


def test_wording_identifies_a_speaker_and_flags_a_mislabelled_code(client: TestClient) -> None:
    """Idiolect is evidence the voiceprint cannot produce: a print learned from a mislabelled
    meeting agrees with itself forever, while the words do not. Only above the measured line
    counts, though — under MIN_LINES a two-way duel is 51%, so wording must break no ties there."""
    from . import idiolect

    # Two meetings each: the conflict scan excludes a code's own meeting, so a name with a single
    # meeting has no profile left to defend itself with.
    a_sessions = [_seed_idiolect("口頭禪甲", ("齁反正", "啦"))[0] for _ in range(2)]
    b_sessions = [_seed_idiolect("口頭禪乙", ("基本上其實", "嗯"))[0] for _ in range(2)]

    profiles = idiolect.profiles(main.store.named_lines())
    fresh = [f"齁反正這個案子我們下週再看啦第{i}次" for i in range(30)]
    assert idiolect.rank(profiles, fresh)[0][0] == "口頭禪甲"

    # A code deliberately named as B while talking exactly like A: the conflict scan must see it,
    # and must not report the two honest codes.
    wrong = main.store.start_session("now", "")
    for i in range(idiolect.CONFLICT_LINES + 5):
        main.store.add_line(wrong, float(i), "S1", "zh", f"齁反正第{i}個進度我們再確認啦", {})
    main.store.set_speaker_name(wrong, "S1", "口頭禪乙")

    conflicts = client.get("/api/speakers/conflicts")
    assert conflicts.status_code == 200, conflicts.text
    found = {(c["session"], c["code"]): c for c in conflicts.json()}
    hit = found.get((wrong, "S1"))
    assert hit and hit["named"] == "口頭禪乙" and hit["sounds_like"] == "口頭禪甲", conflicts.json()
    assert hit["lines"] == idiolect.CONFLICT_LINES + 5
    assert not [s for s in a_sessions + b_sessions if (s, "S1") in found], "clean codes flagged"

    # Below MIN_LINES wording must not decide — the tie is reported as an open question instead.
    short = main.store.start_session("now", "")
    for i in range(idiolect.MIN_LINES - 1):
        main.store.add_line(short, float(i), "S2", "zh", f"齁反正第{i}句啦", {})
    main.store.save_voiceprint(short, "S2", np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes())
    main.store.remember_speaker("口頭禪甲", np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes())
    main.store.remember_speaker("口頭禪乙", np.array([1.0, 0.02, 0.0], dtype=np.float32).tobytes())
    hint = client.get(f"/api/sessions/{short}/speakers/suggestions").json()["S2"]
    assert hint["basis"] == "unsure", "under MIN_LINES wording is a coin flip and must not decide"
    assert {hint["name"], hint["alternative"]["name"]} == {"口頭禪甲", "口頭禪乙"}, hint

    for name in ("口頭禪甲", "口頭禪乙"):
        main.store.forget_speaker(name)
    for sid in a_sessions + b_sessions + [wrong, short]:
        main.store.delete_session(sid)


def test_meeting_time_from_filename(tmp: Path) -> None:
    """The date on the recorder's filename is the meeting, not the evening it was imported."""
    from .ingest import meeting_time

    assert meeting_time("VPIC1-20260817_064921-Meeting Recording.mp4") == "2026-08-17T06:49:21"
    assert meeting_time("20260817-064921.mp4") == "2026-08-17T06:49:21"
    # A serial number that looks like a date must not become one.
    assert meeting_time("part-20261332_999999.mp4").startswith(("19", "20"))
    assert meeting_time("part-20261332_999999.mp4") != "2026-13-32T99:99:99"
    # No date in the name: the file's own mtime beats the import clock.
    src = tmp / "friday.mp4"
    src.write_bytes(b"x")
    import os, time as _t
    os.utime(src, (1_000_000_000, 1_000_000_000))
    assert meeting_time(src.name, src) == _t.strftime("%Y-%m-%dT%H:%M:%S", _t.localtime(1_000_000_000))


def test_video_serves_ranges_and_disappears_with_the_meeting(client: TestClient) -> None:
    """A line is watched by seeking one <video>, which needs Range — without it the browser has to
    fetch a two-hour meeting before it can play the line an hour in."""
    session = seed_session("range-test.wav")
    # Named as the room names them: a header is latin-1, and the raw name in one answered 500.
    video = config.RECORDINGS_DIR / "週會 họp.mp4"
    video.write_bytes(bytes(range(256)) * 8)
    main.store.set_media_path(session, str(video))

    assert next(s for s in client.get("/api/sessions").json() if s["id"] == session)["hasVideo"]

    whole = client.get(f"/api/sessions/{session}/video")
    assert whole.status_code == 200 and len(whole.content) == 2048
    assert whole.headers["accept-ranges"] == "bytes"

    part = client.get(f"/api/sessions/{session}/video", headers={"Range": "bytes=10-19"})
    assert part.status_code == 206
    assert part.content == video.read_bytes()[10:20]
    assert part.headers["content-range"] == "bytes 10-19/2048"

    open_ended = client.get(f"/api/sessions/{session}/video", headers={"Range": "bytes=2040-"})
    assert open_ended.status_code == 206 and len(open_ended.content) == 8

    for bad in ("bytes=9000-", "bytes=10-5"):
        assert client.get(f"/api/sessions/{session}/video", headers={"Range": bad}).status_code == 416, bad

    with patch.object(routes_sessions, "VIDEO_CHUNK", 100):
        greedy = client.get(f"/api/sessions/{session}/video", headers={"Range": "bytes=0-2047"})
    assert len(greedy.content) == 100 and greedy.headers["content-range"] == "bytes 0-99/2048"

    # A copy this project made goes with the meeting; nothing can reach it once the session is gone.
    assert client.delete(f"/api/sessions/{session}").status_code == 200
    assert not video.exists()


def test_video_404s_for_a_meeting_that_has_none(client: TestClient) -> None:
    session = seed_session("no-video.wav")
    assert client.get(f"/api/sessions/{session}/video").status_code == 404


def test_a_common_wrong_side_waits_for_confirmation(client: TestClient) -> None:
    """自動→之後 learned silently rewrote every 自動 in every meeting; a common wrong side asks first."""
    before = len(client.get("/api/corrections").json())
    session = main.store.start_session("now", "x.wav")
    for i in range(3):
        main.store.add_line(session, float(i), "S1", "zh", f"第{i}台機器會鋁擠自動停", {})
    line = main.store.add_line(session, 9.0, "S1", "zh", "那個鋁擠出問題", {})

    r = client.put(f"/api/sessions/{session}/lines/{line}", json={"source": "那個綠擠出問題"})
    assert r.status_code == 200, r.text
    pending = r.json()["pending_rules"]
    assert [(p["wrong"], p["right"], p["lang"], p["count"]) for p in pending] == \
        [("鋁擠", "綠擠", "zh", 3)], pending
    assert len(pending[0]["examples"]) == 3 and all("鋁擠" in e for e in pending[0]["examples"])
    assert "鋁擠" not in {c["wrong"] for c in client.get("/api/corrections").json()}
    assert len(client.get("/api/corrections").json()) == before


def test_a_confirmed_rule_can_be_added_directly(client: TestClient) -> None:
    before = len(client.get("/api/corrections").json())
    added = client.post("/api/corrections", json={"wrong": "鋁擠", "right": "綠擠", "lang": "zh"})
    assert added.status_code == 200, added.text
    assert {c["wrong"]: c["right"] for c in added.json()}["鋁擠"] == "綠擠"
    assert client.post("/api/corrections", json={"wrong": "", "right": "x"}).status_code == 400
    assert client.post("/api/corrections", json={"wrong": "x", "right": " "}).status_code == 400
    assert client.post("/api/corrections", json={}).status_code == 400
    client.delete("/api/corrections/鋁擠")
    assert len(client.get("/api/corrections").json()) == before
