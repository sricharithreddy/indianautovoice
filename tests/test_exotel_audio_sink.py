import asyncio
import base64
import json
import struct

import httpx

from voiceq.audio import FRAME_BYTES, chunk_pcm, strip_wav_header
from voiceq.exotel import ExotelTransport, parse_custom
from voiceq.schema import CallResult, Outcome, Slots
from voiceq.sink import FileAndWebhookSink
from voiceq.speech import CachedTTS


class FakeWS:
    def __init__(self, incoming):
        self.incoming = [json.dumps(m) for m in incoming]
        self.out = []

    async def receive_text(self):
        if not self.incoming:
            raise ConnectionError("closed")
        return self.incoming.pop(0)

    async def send_text(self, s):
        self.out.append(json.loads(s))


async def test_exotel_start_media_stop():
    pcm = b"\x01\x02" * 160
    ws = FakeWS([
        {"event": "connected"},
        {"event": "start", "start": {"stream_sid": "S1", "call_sid": "C1", "custom_parameters": "lead=42&loc=blr",
                                      "media_format": {"sample_rate": "8000"}}},
        {"event": "media", "media": {"payload": base64.b64encode(pcm).decode()}},
        {"event": "dtmf", "dtmf": {"digit": "1"}},
        {"event": "stop"},
    ])
    tr = ExotelTransport(ws)
    info = await tr.wait_start()
    assert (info.stream_sid, info.call_sid, info.custom["lead"], info.sample_rate) == ("S1", "C1", "42", 8000)
    frames = [f async for f in tr.frames()]
    assert frames == [pcm]


async def test_exotel_outgoing_messages():
    ws = FakeWS([])
    tr = ExotelTransport(ws)
    tr.info.stream_sid = "S1"
    await tr.send_audio(b"\x00\x01")
    await tr.clear()
    assert ws.out[0] == {"event": "media", "stream_sid": "S1", "media": {"payload": base64.b64encode(b"\x00\x01").decode()}}
    assert ws.out[1] == {"event": "clear", "stream_sid": "S1"}


def test_parse_custom_both_shapes():
    assert parse_custom({"lead": 7}) == {"lead": "7"}
    assert parse_custom("lead=7&x=y") == {"lead": "7", "x": "y"}
    assert parse_custom(None) == {}


def test_wav_header_stripped_and_raw_untouched():
    raw = b"\x01\x00" * 100
    wav = b"RIFF" + struct.pack("<I", 36 + len(raw)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16)
    wav += b"data" + struct.pack("<I", len(raw)) + raw
    assert strip_wav_header(wav) == raw
    assert strip_wav_header(raw) == raw


def test_chunks_are_whole_frames():
    chunks = list(chunk_pcm(b"\x01" * (FRAME_BYTES * 10 + 7)))
    assert all(len(c) % FRAME_BYTES == 0 for c in chunks)
    assert sum(len(c) for c in chunks) == FRAME_BYTES * 11


async def test_cache_hit_skips_the_paid_call(tmp_path):
    class Inner:
        n = 0

        async def synth(self, text, language="hi-IN", rate=None, emotion=None):
            Inner.n += 1
            yield b"\x01\x00" * 800

        async def close(self):
            pass

    c = CachedTTS(Inner(), str(tmp_path), "priya", "bulbul:v3", 8000)
    a = b"".join([x async for x in c.synth("धन्यवाद")])
    b = b"".join([x async for x in c.synth("धन्यवाद")])
    assert a == b and Inner.n == 1 and (c.hits, c.misses) == (1, 1)


async def test_cache_not_poisoned_by_interrupted_playback(tmp_path):
    class Inner:
        async def synth(self, text, language="hi-IN", rate=None, emotion=None):
            yield b"\x01\x00" * 800
            yield b"\x01\x00" * 800

        async def close(self):
            pass

    c = CachedTTS(Inner(), str(tmp_path), "priya", "bulbul:v3", 8000)
    gen = c.synth("hello")
    await gen.__anext__()
    await gen.aclose()  # barge-in after the first chunk
    assert not list(tmp_path.glob("*.pcm"))


def _result():
    return CallResult("L1", "C1", Outcome.INTERESTED_HOT, 90, Slots(wants_car="yes"), "hi-IN", "ok", started_at=1000.0)


async def test_sink_writes_file_and_retries_webhook(tmp_path, monkeypatch):
    calls = []

    def handler(req: httpx.Request):
        calls.append(req)
        return httpx.Response(500 if len(calls) < 3 else 200)

    real = httpx.AsyncClient
    monkeypatch.setattr("voiceq.sink.httpx.AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda *_: real_sleep(0))  # no real backoff in tests
    sink = FileAndWebhookSink(str(tmp_path), "http://x/hook", token="t0k")
    await sink.publish(_result())
    assert len(calls) == 3 and calls[-1].headers["authorization"] == "Bearer t0k"
    saved = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert saved["outcome"] == "interested_hot" and saved["lead_id"] == "L1"
    assert json.loads(calls[-1].content)["outcome"] == "interested_hot"


async def test_sink_keeps_file_when_webhook_is_down(tmp_path, monkeypatch):
    real = httpx.AsyncClient
    monkeypatch.setattr(
        "voiceq.sink.httpx.AsyncClient",
        lambda **kw: real(transport=httpx.MockTransport(lambda r: httpx.Response(503)), **kw),
    )
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda *_: real_sleep(0))
    await FileAndWebhookSink(str(tmp_path), "http://x/hook").publish(_result())
    assert len(list(tmp_path.glob("*.json"))) == 1
