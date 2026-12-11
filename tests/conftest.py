import asyncio
import json

import pytest

from voiceq.config import Settings
from voiceq.script import Lead


@pytest.fixture
def settings(tmp_path):
    return Settings(
        silence_timeout_s=0.6,
        wait_for_hello_s=0.0,
        breath=False,  # random breaths would make timing-based tests flaky; tested on their own
        max_call_s=20,
        results_dir=str(tmp_path / "results"),
        cache_dir=str(tmp_path / "cache"),
    )


@pytest.fixture
def lead():
    return Lead(lead_id="L42", name="Ravi", dealer="Sri Hyundai", model="Creta", language="hi-IN")


class FakeLLM:
    """Returns scripted tool outputs in order; an Exception instance in the list is raised."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0

    async def respond(self, system, history, on_say=None):
        self.calls += 1
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        if callable(out):
            return await out()
        if on_say is not None and isinstance(out, dict) and out.get("say"):
            on_say({"say": out["say"], "emotion": out.get("emotion", "warm"), "lang": out.get("lang", "hi-IN")})
        return out


class SlowLLM:
    async def respond(self, system, history, on_say=None):
        await asyncio.sleep(10)


class FakeSTT:
    def __init__(self, fail_start=False):
        self.q = asyncio.Queue()
        self.fed = 0
        self.fail_start = fail_start
        self.closed = False

    async def start(self, language):
        if self.fail_start:
            raise RuntimeError("stt down")

    async def feed(self, pcm):
        self.fed += len(pcm)

    async def events(self):
        while (item := await self.q.get()) is not None:
            yield item

    def push(self, kind, text=""):
        self.q.put_nowait((kind, text))

    async def close(self):
        self.closed = True
        self.q.put_nowait(None)


class FakeTTS:
    """Each utterance is `seconds` of silence in 200 ms chunks, so pacing and barge-in are real."""

    def __init__(self, seconds=0.1):
        self.seconds = seconds
        self.spoken = []
        self.spoken_q = asyncio.Queue()

    async def synth(self, text, language="hi-IN", rate=None, emotion=None):
        self.spoken.append((text, language))
        self.spoken_q.put_nowait(text)
        total = int(self.seconds * 16000)
        for i in range(0, total, 3200):
            yield b"\x01\x00" * (min(3200, total - i) // 2)

    async def close(self):
        pass


class FakeTransport:
    def __init__(self):
        self.sent = []
        self.clears = 0
        self.inbound = asyncio.Queue()

    async def send_audio(self, pcm):
        self.sent.append(pcm)

    async def clear(self):
        self.clears += 1
        self.sent_at_clear = sum(len(p) for p in self.sent)

    async def frames(self):
        while (item := await self.inbound.get()) is not None:
            yield item

    def hangup(self):
        self.inbound.put_nowait(None)


class MemorySink:
    def __init__(self):
        self.results = []

    async def publish(self, result):
        self.results.append(result)
