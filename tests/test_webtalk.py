import json

from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

from voiceq.webtalk import WebTransport, _key_ok, router


def test_key_required(monkeypatch):
    monkeypatch.delenv("VOICEQ_TALK_KEY", raising=False)
    assert not _key_ok("anything") and not _key_ok("")  # unset key = feature off, never open
    monkeypatch.setenv("VOICEQ_TALK_KEY", "s3cret")
    assert _key_ok("s3cret") and not _key_ok("nope") and not _key_ok(None)


def test_page_hidden_without_key(monkeypatch):
    monkeypatch.setenv("VOICEQ_TALK_KEY", "s3cret")
    app = FastAPI(); app.include_router(router)
    c = TestClient(app)
    assert c.get("/talk").status_code == 404 and c.get("/talk?key=bad").status_code == 404
    r = c.get("/talk?key=s3cret")
    assert r.status_code == 200 and "Start call" in r.text and 'key:"s3cret"' in r.text


def test_socket_rejected_without_key(monkeypatch):
    monkeypatch.setenv("VOICEQ_TALK_KEY", "s3cret")
    app = FastAPI(); app.include_router(router)
    c = TestClient(app)
    try:
        with c.websocket_connect("/web/ws?key=bad"):
            assert False, "should have been refused"
    except Exception:
        pass


def test_transport_roundtrip():
    app = FastAPI()

    @app.websocket("/t")
    async def t(ws: WebSocket):
        await ws.accept()
        tr = WebTransport(ws)
        got = [f async for f in tr.frames()]
        await tr.send_audio(b"".join(got))
        await tr.clear()
        await ws.close()

    with TestClient(app).websocket_connect("/t") as ws:
        ws.send_bytes(b"\x01\x00\x02\x00")
        ws.send_bytes(b"\x03\x00")
        ws.send_text("stop")
        assert ws.receive_bytes() == b"\x01\x00\x02\x00\x03\x00"
        assert json.loads(ws.receive_text()) == {"event": "clear"}


def test_page_plays_at_the_servers_rate(monkeypatch):
    monkeypatch.setenv("VOICEQ_TALK_KEY", "k")
    monkeypatch.setenv("VOICEQ_WEB_RATE", "24000")
    app = FastAPI(); app.include_router(router)
    html = TestClient(app).get("/talk?key=k").text
    assert "outRate=24000" in html and "createBuffer(1,i16.length,outRate)" in html and "__RATE__" not in html
    assert '<option value="8000" selected>' in html  # 8 kHz phone audio is the default choice


def test_llmcheck_reports_error(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    monkeypatch.setenv("VOICEQ_TALK_KEY", "k")

    class Boom:
        async def respond(self, system, history):
            raise RuntimeError("credit balance too low")

    app = FastAPI()
    app.include_router(router)
    app.state.llm = Boom()
    c = TestClient(app)
    assert c.get("/llmcheck?key=bad").status_code == 404
    r = c.get("/llmcheck?key=k").json()
    assert r["ok"] is False and "credit balance" in r["error"]


def test_page_lists_voices(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    monkeypatch.setenv("VOICEQ_TALK_KEY", "k")
    app = FastAPI()
    app.include_router(router)
    body = TestClient(app).get("/talk?key=k").text
    assert 'id="voice"' in body and "simran_enhi_customer" in body and "__VOICES__" not in body
    assert 'value="aparna_hi_customer" selected' in body


def test_test_overrides_are_range_checked():
    from voiceq.config import Settings
    from voiceq.webtalk import _test_overrides

    st = Settings()
    o = _test_overrides({"pace": "1.1", "vary": "off", "fillers": "off", "emotion": "off", "wait": "0.6"}, st)
    assert o["tts_pace"] == 1.1 and o["tts_pace_jitter"] == 0.0 and o["filler_after_s"] == 0.0
    assert o["emotion_on"] is False and o["endpoint_min_s"] == 0.6
    assert _test_overrides({"pace": "9", "wait": "abc", "fillers": "maybe"}, st) == {}
