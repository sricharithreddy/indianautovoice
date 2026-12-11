"""Sarvam speech-to-text and text-to-speech, behind small interfaces so tests can fake them."""
from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import logging
from pathlib import Path
from typing import AsyncIterator, Protocol

from .audio import strip_wav_header

log = logging.getLogger("voiceq.speech")

# Hyundai names the STT should not mangle (saaras:v4 only; the list is capped at 50 terms).
KEYTERMS = [
    "Creta", "Venue", "Verna", "i20", "Exter", "Alcazar", "Tucson", "Aura", "Grand i10 Nios", "Ioniq 5",
    "Creta Electric", "Hyundai", "test drive", "EMI", "showroom", "exchange", "down payment", "booking",
]


class STT(Protocol):
    """Yields ("speech_start", "") and ("transcript", text) events."""

    async def start(self, language: str) -> None: ...
    async def feed(self, pcm: bytes) -> None: ...
    def events(self) -> AsyncIterator[tuple[str, str]]: ...
    async def close(self) -> None: ...


class TTS(Protocol):
    def synth(self, text: str, language: str, rate: int | None = None) -> AsyncIterator[bytes]: ...  # raw PCM chunks
    async def close(self) -> None: ...


class SarvamSTT:
    def __init__(self, api_key: str, model: str, sample_rate: int = 8000):
        self._key, self._model, self._rate = api_key, model, sample_rate
        self._cm = None
        self._ws = None
        self._q: asyncio.Queue[tuple[str, str] | None] = asyncio.Queue()
        self._reader: asyncio.Task | None = None

    async def start(self, language: str = "hi-IN") -> None:
        from sarvamai import AsyncSarvamAI

        client = AsyncSarvamAI(api_subscription_key=self._key)
        kw = dict(
            model=self._model,
            mode="transcribe",
            language_code=language,
            sample_rate=str(self._rate),
            input_audio_codec="pcm_s16le",
            high_vad_sensitivity="true",  # ends an utterance after ~0.5 s of silence, not 1 s
            vad_signals="true",
        )
        if self._model == "saaras:v4":
            kw["keyterms"] = json.dumps(KEYTERMS)
        self._cm = client.speech_to_text_streaming.connect(**kw)
        self._ws = await self._cm.__aenter__()
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        try:
            async for msg in self._ws:
                kind = getattr(msg, "type", None)
                data = getattr(msg, "data", None)
                if kind == "events" and getattr(data, "signal_type", None) == "START_SPEECH":
                    await self._q.put(("speech_start", ""))
                elif kind == "data":
                    text = (getattr(data, "transcript", "") or "").strip()
                    if text:
                        await self._q.put(("transcript", text))
                elif kind == "error":
                    log.error("Sarvam STT error: %s", data)
        except Exception as e:
            log.warning("STT reader ended: %s", e)
        finally:
            await self._q.put(None)

    async def feed(self, pcm: bytes) -> None:
        if self._ws is not None:
            await self._ws.transcribe(audio=base64.b64encode(pcm).decode(), sample_rate=self._rate)

    async def events(self) -> AsyncIterator[tuple[str, str]]:
        while (item := await self._q.get()) is not None:
            yield item

    async def close(self) -> None:
        if self._reader:
            self._reader.cancel()
        if self._cm is not None:
            with contextlib.suppress(Exception):
                await self._cm.__aexit__(None, None, None)


class SarvamTTS:
    """One short-lived streaming connection per utterance: simple, and a barge-in just closes it."""

    def __init__(self, api_key: str, model: str, speaker: str, sample_rate: int = 8000):
        self._key, self._model, self._speaker, self._rate = api_key, model, speaker, sample_rate

    async def synth(self, text: str, language: str = "hi-IN", rate: int | None = None) -> AsyncIterator[bytes]:
        from sarvamai import AsyncSarvamAI

        client = AsyncSarvamAI(api_subscription_key=self._key)
        async with client.text_to_speech_streaming.connect(model=self._model, send_completion_event=True) as ws:
            await ws.configure(
                target_language_code=language,
                speaker=self._speaker,
                speech_sample_rate=rate or self._rate,
                output_audio_codec="linear16",
                enable_preprocessing=True,  # reads numbers / English words in mixed text properly
            )
            await ws.convert(text)
            await ws.flush()
            async for msg in ws:
                kind = getattr(msg, "type", None)
                if kind == "audio":
                    yield strip_wav_header(base64.b64decode(msg.data.audio))
                elif kind == "error":
                    raise RuntimeError(f"Sarvam TTS error: {getattr(msg, 'data', msg)}")
                elif kind == "event":
                    break  # completion event

    async def close(self) -> None:
        return None


class CachedTTS:
    """Disk cache over any TTS. Fixed lines (goodbyes, re-prompts) cost nothing after the first call."""

    def __init__(self, inner: TTS, cache_dir: str, speaker: str, model: str, rate: int):
        self._inner = inner
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._tag = f"{model}|{speaker}|{rate}"
        self.hits = 0
        self.misses = 0

    def _path(self, text: str, language: str, rate: int | None) -> Path:
        h = hashlib.sha256(f"{self._tag}|{rate}|{language}|{text}".encode()).hexdigest()[:24]
        return self._dir / f"{h}.pcm"

    async def synth(self, text: str, language: str = "hi-IN", rate: int | None = None) -> AsyncIterator[bytes]:
        p = self._path(text, language, rate)
        if p.exists():
            self.hits += 1
            data = p.read_bytes()
            for i in range(0, len(data), 6400):
                yield data[i : i + 6400]
            return
        self.misses += 1
        buf = bytearray()
        async for chunk in self._inner.synth(text, language, rate):
            buf += chunk
            yield chunk
        if buf:  # only reached when the stream was fully consumed (not on barge-in)
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(bytes(buf))
            tmp.replace(p)

    async def close(self) -> None:
        await self._inner.close()
