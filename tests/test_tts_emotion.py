import base64
from types import SimpleNamespace

import pytest

from voiceq.brain import Brain
from voiceq.speech import SarvamTTS


class FakeWS:
    def __init__(self):
        self.configs, self.texts, self._queue = [], [], []

    async def configure(self, **kw):
        self.configs.append(kw)

    async def convert(self, text):
        self.texts.append(text)

    async def flush(self):
        pcm = base64.b64encode(b"\x01\x00" * 100).decode()
        self._queue = [
            SimpleNamespace(type="audio", data=SimpleNamespace(audio=pcm)),
            SimpleNamespace(type="event", data=None),
        ]

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        while self._queue:
            yield self._queue.pop(0)


def _tts(model="bulbul:v4-flash"):
    t = SarvamTTS("k", model, "aparna_hi_customer", 24000, 1.0)
    ws = FakeWS()
    connects = []

    async def fake_connect():
        connects.append(1)
        t._ws, t._cfg = ws, None

    t._connect = fake_connect

    async def noop():  # keep the fake socket across drops
        t._cm = None

    return t, ws, connects


async def _drain(t, text, emo=None):
    return [c async for c in t.synth(text, "hi-IN", 24000, emo)]


@pytest.mark.asyncio
async def test_one_socket_reused_and_reconfigured_only_when_emotion_changes():
    t, ws, connects = _tts()
    await _drain(t, "एक", "warm")
    await _drain(t, "दो", "warm")
    assert len(connects) == 1 and len(ws.configs) == 1
    await _drain(t, "तीन", "empathetic")
    assert len(connects) == 1 and len(ws.configs) == 2
    assert ws.configs[1]["pace"] < ws.configs[0]["pace"] and ws.configs[1]["pitch"] < 0
    assert "temperature" not in ws.configs[0]  # v4-flash has no temperature


@pytest.mark.asyncio
async def test_v3_gets_temperature_per_emotion():
    t, ws, _ = _tts("bulbul:v3")
    await _drain(t, "x", "cheerful")
    assert ws.configs[0]["temperature"] == 0.8


@pytest.mark.asyncio
async def test_unknown_emotion_falls_back_to_warm():
    t, ws, _ = _tts()
    await _drain(t, "x", "furious")
    assert ws.configs[0]["pitch"] == 0.0


@pytest.mark.asyncio
async def test_llm_emotion_parsed_and_validated():
    class LLM:
        def __init__(self, emo):
            self.emo = emo

        async def respond(self, system, history):
            return {"say": "जी", "end_call": False, "slots": {}, "emotion": self.emo}

    from voiceq.script import Lead

    for emo, want in (("empathetic", "empathetic"), ("rage", "warm")):
        b = Brain(Lead(lead_id="1", name="A", dealer="D", model="Venue", language="hi-IN"), LLM(emo))
        t = await b.handle("budget kam hai")
        assert t.emotion == want


@pytest.mark.asyncio
async def test_pace_varies_slightly_between_lines():
    t = SarvamTTS("k", "bulbul:v4-flash", "aparna_hi_customer", 24000, 1.0, pace_jitter=0.03)
    ws = FakeWS()

    async def fake_connect():
        t._ws, t._cfg = ws, None

    t._connect = fake_connect
    for i in range(12):
        await _drain(t, f"line {i}", "warm")
    paces = {c["pace"] for c in ws.configs}
    assert len(paces) > 1 and all(0.97 <= p <= 1.03 for p in paces)
