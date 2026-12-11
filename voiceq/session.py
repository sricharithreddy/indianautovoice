"""One phone call, start to finish."""
from __future__ import annotations

import asyncio
import random
import re
import contextlib
import logging
import time
from typing import AsyncIterator, Protocol

from .audio import PrimarySpeakerGate, chunk_pcm, seconds
from .brain import Brain
from .config import Settings
from .llm import LLM
from .outcome import derive_outcome, score, summarize
from .schema import CallResult, Outcome
from .script import Lead
from .speech import STT, TTS

log = logging.getLogger("voiceq.session")

# Sarvam pay-as-you-go list prices, Rs. Used only for the per-call estimate in the result.
RS_PER_TTS_CHAR = {"bulbul:v4-flash": 2.0 / 1000, "bulbul:v3": 3.0 / 1000}  # Sarvam pay-as-you-go list prices
RS_PER_STT_MINUTE = 0.49
LEAD_SECONDS_AHEAD = 0.6  # how far ahead of real time we let audio run before pacing


class Transport(Protocol):
    async def send_audio(self, pcm: bytes) -> None: ...
    async def clear(self) -> None: ...  # drop audio already queued on the phone line
    def frames(self) -> AsyncIterator[bytes]: ...  # caller audio; ends when the call ends


class ResultSink(Protocol):
    async def publish(self, result: CallResult) -> None: ...


class CallSession:
    def __init__(
        self,
        settings: Settings,
        lead: Lead,
        transport: Transport,
        stt: STT,
        tts: TTS,
        llm: LLM | None,
        sink: ResultSink,
        *,
        call_sid: str | None = None,
    ):
        self.s = settings
        self.lead = lead
        self.transport = transport
        self.stt = stt
        self.tts = tts
        self.sink = sink
        self.call_sid = call_sid
        self.brain = Brain(
            lead, llm, gender=settings.agent_gender, max_turns=settings.max_turns, llm_timeout_s=settings.llm_timeout_s
        )
        self._events: asyncio.Queue[tuple[str, str]] = asyncio.Queue()
        self._speaking = False
        self._barge = asyncio.Event()
        self._tasks: list[asyncio.Task] = []
        self._tts_chars = 0
        self._last_filler: str | None = None
        self._speak_lock = asyncio.Lock()
        self.gate = PrimarySpeakerGate(settings.gate_ratio, settings.primary_gate)
        self._stt_bytes = 0
        self._crashed = False
        self._t0 = time.time()

    # ------------------------------------------------------------------ public
    async def run(self) -> CallResult:
        try:
            await asyncio.wait_for(self._converse(), timeout=self.s.max_call_s)
        except asyncio.TimeoutError:
            log.info("call %s hit max duration", self.call_sid)
        except Exception:
            self._crashed = True
            log.exception("call %s crashed", self.call_sid)
        finally:
            for t in self._tasks:
                t.cancel()
            with contextlib.suppress(Exception):
                await self.stt.close()
        result = self._build_result()
        try:
            await self.sink.publish(result)
        except Exception:
            log.exception("publishing result failed for call %s", self.call_sid)
        return result

    # ----------------------------------------------------------------- the call
    async def _converse(self) -> None:
        await self.stt.start(self.lead.language)
        self._tasks = [asyncio.create_task(self._pump_audio()), asyncio.create_task(self._pump_stt())]

        greeting = self.brain.open()
        prep = None
        if hasattr(self.tts, "prefetch"):
            rate = getattr(self.transport, "out_rate", self.s.sample_rate)
            prep = asyncio.create_task(self.tts.prefetch(greeting, self.brain.lang, rate))
        await self._wait_for_hello()
        if prep is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(prep, 4.0)
        await self._speak(greeting)
        silences = 0
        while True:
            text = await self._listen()
            if text is None:  # hung up
                return
            if text == "":  # silence
                silences += 1
                await self._notify("sys", "(heard nothing from your mic)")
                if silences >= 2:
                    return
                await self._speak(self.brain.reprompt())
                continue
            silences = 0
            turn = await self._think_and_speak(text)
            if not turn.used_llm and self.brain.last_llm_error:
                await self._notify("sys", f"CLAUDE NOT ANSWERING ({self.brain.last_llm_error}); using basic keyword rules")
            if turn.end_call:
                return

    # Words a person says while working out the answer. Used only when the reply is slow, not every time,
    # and never the same one twice in a row, so there is no fixed pattern to notice.
    FILLERS = {
        "hi-IN": ["जी,", "अच्छा,", "हम्म,", "हाँ जी,", "अच्छा अच्छा,", "ओके,", "जी, एक सेकंड,"],
        "en-IN": ["Right,", "Okay,", "Hmm,", "Got it,", "Sure,"],
    }

    async def _think_and_speak(self, text: str):
        """Get the reply and speak it. The line starts playing as soon as Claude has written it, while the
        rest of its answer (the extracted facts) is still streaming in. If even that is slow, say a short
        natural filler first so the line never goes dead."""
        loop = asyncio.get_running_loop()
        t0 = loop.time()
        early: dict = {}
        ready = asyncio.Event()
        lang0 = self.brain.lang

        def on_say(say: str, lang: str, emotion: str) -> None:
            early["say"], early["at"] = say, loop.time() - t0
            spoken = strip_leading_ack(say, early["filler"]) if early.get("filler") else say
            early["task"] = asyncio.create_task(self._speak(spoken, lang, emotion))
            ready.set()

        task = asyncio.create_task(self.brain.handle(text, on_say if self.s.stream_reply else None))
        filler_task = None
        options = self.FILLERS.get(lang0)
        if self.s.filler_after_s > 0 and options and random.random() < self.s.filler_chance:
            waiter = asyncio.create_task(ready.wait())
            done, _ = await asyncio.wait({task, waiter}, timeout=self.s.filler_after_s, return_when=asyncio.FIRST_COMPLETED)
            waiter.cancel()
            if not done:
                choices = [f for f in options if f != self._last_filler] or options
                early["filler"] = self._last_filler = random.choice(choices)
                filler_task = asyncio.create_task(self._speak(early["filler"], lang0, "warm"))
        turn = await task
        took = loop.time() - t0
        if filler_task is not None:
            await filler_task
        if "task" in early:
            await self._notify("sys", f"(started speaking after {early['at']:.1f}s; full answer {took:.1f}s)")
            await early["task"]
            if turn.say != early["say"]:  # a safety rule replaced the line (e.g. do-not-call): say it too
                await self._speak(turn.say, turn.lang, turn.emotion)
        else:
            await self._notify("sys", f"(reply took {took:.1f}s{' via Claude' if turn.used_llm else ''})")
            say = strip_leading_ack(turn.say, early["filler"]) if early.get("filler") else turn.say
            await self._speak(say, turn.lang, turn.emotion)
        return turn

    async def _wait_for_hello(self) -> None:
        """On a real call the person who picks up says "हेलो?" first; a human caller answers that instead of
        talking over it. Wait briefly for it (the greeting audio is prepared meanwhile), then greet."""
        limit = self.s.wait_for_hello_s
        if limit <= 0:
            return
        loop = asyncio.get_running_loop()
        end = loop.time() + limit
        heard_start = False
        while True:
            left = end - loop.time()
            if left <= 0:
                return
            try:
                kind, _ = await asyncio.wait_for(self._events.get(), timeout=left)
            except asyncio.TimeoutError:
                return
            if kind in ("transcript", "hangup"):
                if kind == "hangup":
                    await self._events.put(("hangup", ""))
                return
            if kind == "speech_start" and not heard_start:
                heard_start = True
                end = max(end, loop.time() + 1.5)  # let them finish their hello

    async def _listen(self) -> str | None:
        """Next thing the customer said. '' = silence timeout, None = line closed."""
        parts: list[str] = []
        deadline = self.s.silence_timeout_s
        while True:
            try:
                kind, text = await asyncio.wait_for(self._events.get(), timeout=deadline)
            except asyncio.TimeoutError:
                return " ".join(parts) if parts else ""
            if kind == "hangup":
                return " ".join(parts) if parts else None
            if kind == "transcript":
                parts.append(text)
                deadline = 0.35  # brief wait in case the STT splits one sentence into two
            elif kind == "speech_start" and parts:
                deadline = max(deadline, 1.5)  # they are still talking

    # --------------------------------------------------------------- speaking
    async def _notify(self, who: str, text: str) -> None:
        fn = getattr(self.transport, "notify", None)
        if fn:
            with contextlib.suppress(Exception):
                await fn(who, text)

    async def _speak(self, text: str, language: str | None = None, emotion: str | None = None) -> None:
        """Play `text`; stop immediately if the customer starts talking over it. One line at a time."""
        async with self._speak_lock:
            await self._speak_locked(text, language, emotion)

    async def _speak_locked(self, text: str, language: str | None = None, emotion: str | None = None) -> None:
        await self._notify("bot", text)
        lang = language or self.brain.lang
        self._tts_chars += len(text)
        self._barge.clear()
        self._speaking = True
        player = asyncio.create_task(self._play(text, lang, emotion))
        barge = asyncio.create_task(self._barge.wait())
        try:
            await asyncio.wait({player, barge}, return_when=asyncio.FIRST_COMPLETED)
            if not player.done():
                player.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await player
                await self.transport.clear()
                log.info("barge-in on call %s", self.call_sid)
            elif (exc := player.exception()) is not None:
                log.error("TTS failed on call %s: %s", self.call_sid, exc)
        finally:
            barge.cancel()
            self._speaking = False

    async def _play(self, text: str, lang: str, emotion: str | None = None) -> None:
        loop = asyncio.get_running_loop()
        play_end = loop.time()  # when everything sent so far will have finished playing
        rate = getattr(self.transport, "out_rate", self.s.sample_rate)
        async for pcm in self.tts.synth(text, lang, rate, emotion):
            for piece in chunk_pcm(pcm):
                await self.transport.send_audio(piece)
                play_end = max(play_end, loop.time()) + seconds(len(piece), rate)
                ahead = play_end - loop.time()
                if ahead > LEAD_SECONDS_AHEAD:
                    await asyncio.sleep(ahead - LEAD_SECONDS_AHEAD)
        # Wait for the tail to play out so the next listen window starts when the bot has finished.
        await asyncio.sleep(max(0.0, play_end - loop.time()))

    # --------------------------------------------------------------- pumps
    async def _pump_audio(self) -> None:
        try:
            async for pcm in self.transport.frames():
                self._stt_bytes += len(pcm)
                await self.stt.feed(self.gate.process(pcm))
        finally:
            await self._events.put(("hangup", ""))

    async def _pump_stt(self) -> None:
        async for kind, text in self.stt.events():
            if kind == "transcript":
                await self._notify("you", text)
            elif kind == "stt_error":
                await self._notify("sys", f"SPEECH-RECOGNITION PROBLEM: {text}")
                continue
            if self._speaking and self._is_interruption(kind, text):
                self._barge.set()
            await self._events.put((kind, text))

    def _is_interruption(self, kind: str, text: str) -> bool:
        mode = self.s.barge_in
        if mode == "vad":
            return kind == "speech_start"
        if mode == "transcript":
            # Noise rarely produces words. Require a real utterance: 2+ words, or one longer word.
            if kind != "transcript":
                return False
            if is_stop_word(text):  # "रुको", "wait", "नहीं", "हेलो": a person stops talking at once
                return True
            return len(text.split()) >= 2 or len(text.strip()) >= 5
        return False

    # --------------------------------------------------------------- result
    def _build_result(self) -> CallResult:
        b = self.brain
        outcome = derive_outcome(b.slots, customer_turns=b.customer_turns)
        if self._crashed and b.customer_turns == 0:
            outcome = Outcome.NO_AI_RESPONSE  # we broke before learning anything; Autoprism falls back to its own rules
        stt_s = seconds(self._stt_bytes, self.s.sample_rate)
        return CallResult(
            lead_id=self.lead.lead_id,
            call_sid=self.call_sid,
            outcome=outcome,
            score=score(b.slots, outcome) if outcome != Outcome.NO_AI_RESPONSE else 0,
            slots=b.slots,
            language=b.lang,
            summary=summarize(b.slots, outcome) if outcome != Outcome.NO_AI_RESPONSE else "AI call failed; no data.",
            transcript=b.transcript,
            started_at=self._t0,
            duration_s=round(time.time() - self._t0, 1),
            customer_turns=b.customer_turns,
            fallback_turns=b.fallback_turns,
            ai_complete=(b.fallback_turns == 0 and not self._crashed),
            usage={
                "tts_chars": self._tts_chars,
                "gated_frames": self.gate.muted_frames,
                "stt_seconds": round(stt_s, 1),
                "est_cost_inr": round(self._tts_chars * RS_PER_TTS_CHAR.get(self.s.tts_model, 3.0 / 1000) + stt_s / 60 * RS_PER_STT_MINUTE, 2),
            },
        )


_STOP = {
    "रुको", "रुकिए", "रुकिये", "एक मिनट", "एक सेकंड", "सुनो", "सुनिए", "अरे", "नहीं", "हेलो", "हैलो", "हलो",
    "wait", "stop", "hold on", "sorry", "excuse me", "no", "hello", "listen", "one minute",
}


def is_stop_word(text: str) -> bool:
    t = re.sub(r"[।.,!?\-]", " ", text.lower()).split()
    joined = " ".join(t)
    return joined in _STOP or (len(t) <= 3 and any(w in _STOP for w in t[:1])) or " ".join(t[:2]) in _STOP


_ACKS = ("जी", "अच्छा", "हम्म", "ओके", "ठीक है", "हाँ जी", "समझ गई", "समझ गया", "right", "okay", "ok", "hmm", "got it", "sure")


def strip_leading_ack(say: str, filler: str) -> str:
    """After a filler, drop the reply's own opening acknowledgement ('जी,' then 'जी, ...' sounds robotic)."""
    s = say.lstrip()
    low = s.lower()
    for ack in sorted(_ACKS, key=len, reverse=True):
        if low.startswith(ack):
            rest = s[len(ack):]
            if not rest or rest[0] in " ,।.!?-":
                rest = rest.lstrip(" ,।.!?-")
                if rest:
                    return rest
            break
    return say
