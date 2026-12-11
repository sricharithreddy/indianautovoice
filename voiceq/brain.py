"""Conversation brain: LLM first, keyword rules whenever the LLM can't answer in time."""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any

from . import rules
from .llm import LLM
from .script import SUPPORTED_LANGS, Lead, greeting, system_prompt
from .schema import Slots

log = logging.getLogger("voiceq.brain")

_ENUMS = {
    "wants_car": {"yes", "no", "unsure"},
    "payment_mode": {"cash", "loan"},
    "test_drive": {"yes", "no"},
    "payment_kind": {"partial", "full"},
}
_STR = ("model", "visit_when", "callback_when", "not_interested_reason")
_BOOL = ("exchange", "wrong_number", "dnd", "busy", "wants_human")


@dataclass
class Turn:
    say: str
    end_call: bool
    lang: str
    used_llm: bool
    emotion: str = "warm"


EMOTIONS = {"warm", "cheerful", "playful", "empathetic", "apologetic", "calm", "brisk"}


class Speculation:
    """An LLM call started on a draft of the customer's turn, before we are sure they have finished.

    Borrowed from LiveKit Agents' "preemptive generation": if the turn ends with exactly this text, the
    reply is already on its way; if they keep talking, it is cancelled and a new one is started."""

    def __init__(self, text: str):
        self.text = text
        self.task: asyncio.Task | None = None
        self.early: dict | None = None
        self.listener = None

    def relay(self, early: dict) -> None:
        self.early = early
        if self.listener is not None:
            self.listener(early)

    def cancel(self) -> None:
        if self.task is not None and not self.task.done():
            self.task.cancel()


def merge_slots(slots: Slots, patch: dict[str, Any]) -> None:
    """Apply an LLM patch defensively. Anything malformed is dropped, never raised."""
    for k, allowed in _ENUMS.items():
        v = patch.get(k)
        if isinstance(v, str) and v.lower() in allowed:
            setattr(slots, k, v.lower())
    for k in _STR:
        v = patch.get(k)
        if isinstance(v, str) and v.strip():
            setattr(slots, k, v.strip()[:80])
    for k in _BOOL:
        v = patch.get(k)
        if isinstance(v, bool) and v:  # flags only ever switch on
            setattr(slots, k, True)
        elif k == "exchange" and isinstance(v, bool):
            slots.exchange = v
    for k, cast, lo, hi in (
        ("timeline_days", int, 0, 3650),
        ("payment_amount", int, 1, 10**8),
        ("budget_lakh", float, 0.1, 500.0),
    ):
        v = patch.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi:
            setattr(slots, k, cast(v))


class Brain:
    def __init__(
        self,
        lead: Lead,
        llm: LLM | None,
        *,
        gender: str = "f",
        max_turns: int = 7,
        llm_timeout_s: float = 4.0,
        name: str | None = None,
    ):
        self.name = name  # the AI assistant's name, taken from its voice
        self.lead = lead
        self.llm = llm
        self.gender = gender
        self.max_turns = max_turns
        self.llm_timeout_s = llm_timeout_s
        self.last_llm_error: str | None = None  # why the LLM did not answer the last turn
        self._skip: set[str] = set()  # questions we gave up on (rules fallback)
        self._reasked: set[str] = set()
        self.slots = Slots()
        self.lang = lead.language
        self.customer_turns = 0
        self.fallback_turns = 0
        self.history: list[dict[str, str]] = []  # alternating user/assistant for the LLM
        self.transcript: list[dict[str, str]] = []
        self._asked: str | None = "time_ok"  # what the rule fallback last asked about
        self._llm_dead = False  # after 2 consecutive failures stop paying the timeout each turn
        self._llm_failures = 0
        self._last_used_llm = False

    # -- first line ---------------------------------------------------------------
    def open(self) -> str:
        line = greeting(self.lead, self.gender, self.name)
        self.history = [
            {"role": "user", "content": "(call connected)"},
            {"role": "assistant", "content": line},
        ]
        self.transcript.append({"role": "bot", "text": line})
        return line

    # -- each customer turn ---------------------------------------------------------
    def speculate(self, customer_text: str) -> Speculation | None:
        """Start the LLM on a draft turn without changing any state. See Speculation."""
        if self.llm is None or self._llm_dead:
            return None
        text = customer_text.strip()
        spec = Speculation(text)
        sys_prompt = system_prompt(self.lead, self.slots, self.customer_turns + 1, self.max_turns, self.gender, self.name)
        history = self.history + [{"role": "user", "content": text}]
        spec.task = asyncio.create_task(asyncio.wait_for(self.llm.respond(sys_prompt, history, spec.relay), self.llm_timeout_s))
        return spec

    async def handle(self, customer_text: str, on_say=None, spec: Speculation | None = None) -> Turn:
        """on_say(say, lang, emotion), if given, is called as soon as the LLM's line is ready to speak."""
        text = customer_text.strip()
        self.customer_turns += 1
        self.transcript.append({"role": "customer", "text": text})
        self.history.append({"role": "user", "content": text})

        if spec is not None and spec.text != text:
            spec.cancel()
            spec = None
        turn = await self._ask_llm(text, on_say, spec)
        if turn is None:
            turn = self._ask_rules(text)

        # Safety net: hard signals are honoured even if the LLM missed them.
        if rules.is_dnd(text) and not self.slots.dnd:
            self.slots.dnd, self.slots.wants_car = True, "no"
            turn = Turn(rules._BYE[rules._lang(self.lang)]["dnd"], True, self.lang, turn.used_llm, "apologetic")
        if rules.is_wrong_number(text) and not self.slots.wrong_number:
            self.slots.wrong_number = True
            turn = Turn(rules._BYE[rules._lang(self.lang)]["wrong"], True, self.lang, turn.used_llm, "apologetic")

        if not turn.end_call and self.customer_turns >= self.max_turns:
            bye = rules._BYE[rules._lang(self.lang)]["default"]
            turn = Turn(bye, True, self.lang, turn.used_llm)

        self.history.append({"role": "assistant", "content": turn.say})
        self.transcript.append({"role": "bot", "text": turn.say})
        return turn

    async def _ask_llm(self, text: str, on_say=None, spec: Speculation | None = None) -> Turn | None:
        if self.llm is None:
            self.last_llm_error = "ANTHROPIC_API_KEY is not set"
            return None
        if self._llm_dead:
            return None
        try:
            sys_prompt = system_prompt(self.lead, self.slots, self.customer_turns, self.max_turns, self.gender, self.name)
            relay = None
            if on_say is not None:

                def relay(early: dict) -> None:
                    lang = early.get("lang")
                    lang = lang if lang in SUPPORTED_LANGS else self.lang
                    emo = str(early.get("emotion", "warm")).lower()
                    emo = emo if emo in EMOTIONS else "warm"
                    say = early["say"].strip()[:320]
                    early_said.update(say=say, lang=lang, emotion=emo)
                    on_say(say, lang, emo)

            early_said: dict = {}
            if spec is not None:  # reuse the call that started while they were finishing
                if relay is not None:
                    spec.listener = relay
                    if spec.early is not None:
                        relay(spec.early)
                call = spec.task
            else:
                call = asyncio.wait_for(
                    self.llm.respond(sys_prompt, self.history, relay) if relay else self.llm.respond(sys_prompt, self.history),
                    self.llm_timeout_s,
                )
            try:
                out = await call
            except Exception:
                if early_said:  # the line is already being spoken; keep it, lose only this turn's facts
                    self._llm_failures += 1
                    self.lang = early_said["lang"]
                    self._last_used_llm = True
                    return Turn(early_said["say"], False, self.lang, True, early_said["emotion"])
                raise
            say = str(out.get("say", "")).strip()
            if not say:
                raise ValueError("empty say")
            merge_slots(self.slots, out.get("slots") or {})
            lang = out.get("lang")
            if isinstance(lang, str) and lang in SUPPORTED_LANGS:
                self.lang = lang
            self._llm_failures = 0
            self.last_llm_error = None
            self._last_used_llm = True
            emo = str(out.get("emotion", "warm")).lower()
            if early_said:  # keep exactly what is already playing
                return Turn(early_said["say"], bool(out.get("end_call")), self.lang, True, early_said["emotion"])
            return Turn(say[:320], bool(out.get("end_call")), self.lang, True, emo if emo in EMOTIONS else "warm")
        except Exception as e:  # timeout, API error, bad payload: all handled the same way
            self._llm_failures += 1
            self.last_llm_error = f"{type(e).__name__}: {e}"[:160]
            self._llm_dead = self._llm_failures >= 3
            log.warning("LLM turn failed (%s: %s); using rules", type(e).__name__, e)
            return None

    def _ask_rules(self, text: str) -> Turn:
        self.fallback_turns += 1
        lang = self.lang if self.lang in ("hi-IN", "en-IN") else "hi-IN"
        if self._last_used_llm:
            # The LLM was driving, so our stored "last question" is stale. Rebuild it from the slots.
            self._asked = next((k for k in rules._ORDER if getattr(self.slots, k) is None), "wants_car")
        prev = self._asked
        _, say, end, self._asked = rules.rule_turn(text, self.slots, lang, prev, self._skip)
        if not end and self._asked is not None and self._asked == prev:
            # Same question again: the answer was not understood. Apologise once, then move on for good.
            if prev in self._reasked:
                self._skip.add(prev)
                _, say, end, self._asked = rules.rule_turn(text, self.slots, lang, None, self._skip)
            else:
                self._reasked.add(prev)
                say = ("Sorry, could you say that again? " if lang == "en-IN" else "माफ़ कीजिए, दोबारा बताइए। ") + say
        self._last_used_llm = False
        return Turn(say, end, lang, False)

    # -- when the customer says nothing ---------------------------------------------------
    def reprompt(self) -> str:
        if self.lang == "en-IN":
            return "Hello, can you hear me? Are you still there?"
        return "हेलो, क्या आप मुझे सुन पा रहे हैं?"
