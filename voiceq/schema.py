from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Outcome(str, Enum):
    INTERESTED_HOT = "interested_hot"  # buying within ~a week / ready to visit
    INTERESTED_WARM = "interested_warm"  # wants a car, within ~a month or details thin
    INTERESTED_LATER = "interested_later"  # wants a car, but not for 1+ months
    NOT_INTERESTED = "not_interested"
    CALLBACK = "callback"  # busy; asked to be called later
    WRONG_NUMBER = "wrong_number"
    NO_RESPONSE = "no_response"  # answered but never spoke / dropped
    UNCLEAR = "unclear"  # talked, but could not tell
    NO_AI_RESPONSE = "no_ai_response"  # our side failed; Autoprism uses its own rules


@dataclass
class Slots:
    """Everything the call can learn. All optional: scoring must work on any subset."""

    wants_car: str | None = None  # "yes" | "no" | "unsure"
    model: str | None = None
    timeline_days: int | None = None  # customer's estimate, in days from today
    payment_mode: str | None = None  # "cash" | "loan"
    exchange: bool | None = None  # has an old car to exchange
    budget_lakh: float | None = None
    test_drive: str | None = None  # "yes" | "no"
    visit_when: str | None = None  # free text: "Saturday", "kal"
    callback_when: str | None = None  # free text
    payment_amount: int | None = None  # rupees, only if the customer said one
    payment_kind: str | None = None  # "partial" | "full"
    not_interested_reason: str | None = None
    wrong_number: bool = False
    dnd: bool = False  # asked us to stop calling
    busy: bool = False
    wants_human: bool = False  # asked for a person instead of the AI

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CallResult:
    lead_id: str | None
    call_sid: str | None
    outcome: Outcome
    score: int  # 0-100, higher = warmer
    slots: Slots
    language: str
    summary: str
    transcript: list[dict[str, str]] = field(default_factory=list)
    started_at: float = 0.0
    duration_s: float = 0.0
    customer_turns: int = 0
    fallback_turns: int = 0  # turns answered by rules because the LLM failed/timed out
    ai_complete: bool = True  # False => parts of this call ran without the LLM
    usage: dict[str, float] = field(default_factory=dict)  # tts_chars, stt_seconds, est_cost_inr

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["outcome"] = self.outcome.value
        return d
