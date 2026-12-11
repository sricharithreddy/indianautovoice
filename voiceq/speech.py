"""Sarvam speech-to-text and text-to-speech, behind small interfaces so tests can fake them."""
from __future__ import annotations

import asyncio
import base64
import random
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
    def synth(
        self, text: str, language: str, rate: int | None = None, emotion: str | None = None
    ) -> AsyncIterator[bytes]: ...  # raw PCM chunks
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
                    await self._q.put(("stt_error", str(data)[:120]))
        except Exception as e:
            log.warning("STT reader ended: %s", e)
            await self._q.put(("stt_error", f"connection ended: {e}"[:120]))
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


# Bulbul v4 Flash personas worth comparing for Hindi/Hinglish sales calls: id -> (label, gender).
# Gender drives the Hindi verb forms in the script ("बोल रही"/"बोल रहा"), so it must match the voice.
VOICES = {
    "aparna_hi_customer": ("Aparna - Hindi, warm (Sarvam's top pick for Hindi sales)", "f"),
    "simran_enhi_customer": ("Simran - Hinglish, customer calls", "f"),
    "ishita_enhi_customer": ("Ishita - Hinglish, customer calls", "f"),
    "ishita_enhi_customer_expressive": ("Ishita - Hinglish, expressive", "f"),
    "shalini_enhi_customer": ("Shalini - Hinglish, customer calls", "f"),
    "ritu_hi_sales": ("Ritu - Hindi, sales", "f"),
    "simran_hi_automobile": ("Simran - Hindi, automobile", "f"),
    "kavya_hi_conversational": ("Kavya - Hindi, conversational", "f"),
    "shreya_hi_conversational": ("Shreya - Hindi, conversational", "f"),
    "shubh_hi_customer": ("Shubh - Hindi, male (Sarvam's top male pick for Hindi sales)", "m"),
    "shubh_enhi_banking": ("Shubh - Hinglish, male, soft-spoken", "m"),
    "sunny_enhi_customer": ("Sunny - Hinglish, male", "m"),
    "aditya_hi_sales": ("Aditya - Hindi, male, sales", "m"),
    "tarun_hi_sales": ("Tarun - Hindi, male, sales", "m"),
}

# How each emotion changes delivery. pace multiplies the base pace; pitch is added (-0.5..0.5).
# v3 also takes temperature (more expressive when higher); v4-flash ignores it.
EMOTIONS = {
    "warm": (1.0, 0.0, 0.6),
    "cheerful": (1.06, 0.12, 0.8),
    "playful": (1.04, 0.08, 0.85),
    "empathetic": (0.92, -0.08, 0.7),
    "apologetic": (0.94, -0.06, 0.6),
    "calm": (0.95, -0.1, 0.5),
    "brisk": (1.1, 0.03, 0.6),
}


class SarvamTTS:
    """One streaming connection kept open for the whole call, so only the first line pays the
    TLS + handshake cost (~150-300 ms). Create one instance per call; it is not shared.

    If a line is cut short (barge-in), the socket may still hold that line's audio, so we drop the
    connection and reconnect for the next line instead of risking stale audio leaking into it."""

    def __init__(
        self,
        api_key: str,
        model: str,
        speaker: str,
        sample_rate: int = 8000,
        pace: float = 1.0,
        temperature: float | None = None,
        pace_jitter: float = 0.0,
    ):
        self._key, self._model, self._speaker, self._rate = api_key, model, speaker, sample_rate
        self._pace = pace
        self._jitter = pace_jitter  # people never say two lines at exactly the same speed
        self._temperature = temperature  # bulbul:v3 only; v4-flash has no temperature
        self._cm = None
        self._ws = None
        self._cfg: tuple | None = None  # (language, rate, emotion, pace) the socket is configured for

    async def _connect(self) -> None:
        from sarvamai import AsyncSarvamAI

        client = AsyncSarvamAI(api_subscription_key=self._key)
        self._cm = client.text_to_speech_streaming.connect(model=self._model, send_completion_event=True)
        self._ws = await self._cm.__aenter__()
        self._cfg = None

    async def _drop(self) -> None:
        cm, self._cm, self._ws, self._cfg = self._cm, None, None, None
        if cm is not None:
            with contextlib.suppress(Exception):
                await cm.__aexit__(None, None, None)

    async def _ready(self, language: str, rate: int, emotion: str | None = None) -> None:
        emo = emotion if emotion in EMOTIONS else "warm"
        pace_k, pitch, temp = EMOTIONS[emo]
        if self._jitter:
            pace_k *= 1 + random.uniform(-self._jitter, self._jitter)
        pace = round(min(1.3, max(0.7, self._pace * pace_k)), 2)
        if self._ws is None:
            await self._connect()
        if self._cfg != (language, rate, emo, pace):
            kw = dict(
                target_language_code=language,
                speaker=self._speaker,
                speech_sample_rate=rate,
                output_audio_codec="linear16",
                pace=pace,
                pitch=pitch,
                enable_preprocessing=True,  # numbers, dates and mixed script read properly
                min_buffer_size=30,  # lowest allowed; we flush after every line anyway
            )
            if self._model == "bulbul:v3":
                kw["temperature"] = self._temperature if self._temperature is not None else temp
            await self._ws.configure(**kw)
            self._cfg = (language, rate, emo, pace)

    async def prewarm(self, language: str = "hi-IN", rate: int | None = None) -> None:
        with contextlib.suppress(Exception):
            await self._ready(language, rate or self._rate)

    async def synth(
        self, text: str, language: str = "hi-IN", rate: int | None = None, emotion: str | None = None
    ) -> AsyncIterator[bytes]:
        rate = rate or self._rate
        got_audio = False
        finished = False
        try:
            for attempt in (0, 1):
                try:
                    await self._ready(language, rate, emotion)
                    await self._ws.convert(text)
                    await self._ws.flush()
                    async for msg in self._ws:
                        kind = getattr(msg, "type", None)
                        if kind == "audio":
                            got_audio = True
                            yield strip_wav_header(base64.b64decode(msg.data.audio))
                        elif kind == "error":
                            raise RuntimeError(f"Sarvam TTS error: {getattr(msg, 'data', msg)}")
                        elif kind == "event":
                            finished = True
                            break  # completion event for this line
                    return
                except Exception:
                    if got_audio or attempt == 1:
                        raise
                    await self._drop()  # stale socket (idle timeout): reconnect once, silently
        finally:
            if not finished:
                await self._drop()

    async def close(self) -> None:
        await self._drop()


class CachedTTS:
    """Disk cache over any TTS. Fixed lines (goodbyes, re-prompts) cost nothing after the first call."""

    def __init__(self, inner: TTS, cache_dir: str, speaker: str, model: str, rate: int, pace: float = 1.0):
        self._inner = inner
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._tag = f"{model}|{speaker}|{rate}|{pace}"
        self.hits = 0
        self.misses = 0

    def _path(self, text: str, language: str, rate: int | None, emotion: str | None = None) -> Path:
        h = hashlib.sha256(f"{self._tag}|{rate}|{language}|{emotion or 'warm'}|{text}".encode()).hexdigest()[:24]
        return self._dir / f"{h}.pcm"

    async def synth(
        self, text: str, language: str = "hi-IN", rate: int | None = None, emotion: str | None = None
    ) -> AsyncIterator[bytes]:
        p = self._path(text, language, rate, emotion)
        if p.exists():
            self.hits += 1
            data = p.read_bytes()
            for i in range(0, len(data), 6400):
                yield data[i : i + 6400]
            return
        self.misses += 1
        buf = bytearray()
        async for chunk in self._inner.synth(text, language, rate, emotion):
            buf += chunk
            yield chunk
        if buf:  # only reached when the stream was fully consumed (not on barge-in)
            tmp = p.with_suffix(".tmp")
            tmp.write_bytes(bytes(buf))
            tmp.replace(p)

    async def prefetch(self, text: str, language: str = "hi-IN", rate: int | None = None, emotion: str | None = None) -> None:
        """Synthesise into the cache now, so speaking it later starts instantly."""
        if not self._path(text, language, rate, emotion).exists():
            async for _ in self.synth(text, language, rate, emotion):
                pass

    async def prewarm(self, language: str = "hi-IN", rate: int | None = None) -> None:
        fn = getattr(self._inner, "prewarm", None)
        if fn:
            await fn(language, rate)

    async def close(self) -> None:
        await self._inner.close()
