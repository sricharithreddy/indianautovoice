"""Deterministic outcome + score from slots.

The LLM only fills slots. It never decides the outcome, so the same slots always give the
same answer, whether they came from the LLM, from the keyword fallback, or from a mix.
"""
from __future__ import annotations

from .schema import Outcome, Slots


def derive_outcome(s: Slots, *, customer_turns: int) -> Outcome:
    if s.wrong_number:
        return Outcome.WRONG_NUMBER
    if s.dnd or s.wants_car == "no":
        return Outcome.NOT_INTERESTED
    if customer_turns == 0:
        return Outcome.NO_RESPONSE
    if s.wants_car == "yes":
        t = s.timeline_days
        if (t is not None and t <= 7) or s.payment_amount or (s.test_drive == "yes" and (t is None or t <= 30)):
            return Outcome.INTERESTED_HOT
        if t is None or t <= 30 or s.test_drive == "yes":
            return Outcome.INTERESTED_WARM
        return Outcome.INTERESTED_LATER
    if s.busy or s.callback_when or s.wants_human:
        return Outcome.CALLBACK
    return Outcome.UNCLEAR


def score(s: Slots, outcome: Outcome) -> int:
    if outcome in (Outcome.NOT_INTERESTED, Outcome.WRONG_NUMBER, Outcome.NO_RESPONSE):
        return 0
    pts = {"yes": 50, "unsure": 25}.get(s.wants_car or "", 10 if outcome == Outcome.CALLBACK else 0)
    t = s.timeline_days
    if t is not None:
        pts += 30 if t <= 7 else 20 if t <= 30 else 8 if t <= 90 else 0
    if s.test_drive == "yes":
        pts += 12
    if s.payment_mode:
        pts += 5
    if s.payment_amount:
        pts += 10
    if s.model:
        pts += 3
    return max(0, min(100, pts))


def summarize(s: Slots, outcome: Outcome) -> str:
    """One English line for the CRM timeline. Built from slots, no extra LLM call."""
    bits: list[str] = []
    if outcome == Outcome.WRONG_NUMBER:
        return "Wrong number / not the enquirer."
    if outcome == Outcome.NO_RESPONSE:
        return "Call connected but the customer did not respond."
    if s.dnd:
        return "Customer asked not to be called again."
    if s.wants_car == "no":
        why = f" ({s.not_interested_reason})" if s.not_interested_reason else ""
        return f"Not interested in buying a car{why}."
    if s.wants_human:
        bits.append("Wants a person to call (not the AI)")
    if s.wants_car == "yes":
        bits.append("Interested in buying")
    elif s.wants_car == "unsure":
        bits.append("Unsure about buying")
    if s.model:
        bits.append(f"model: {s.model}")
    if s.timeline_days is not None:
        bits.append(f"timeline ~{s.timeline_days} days")
    if s.payment_mode:
        bits.append(f"payment: {s.payment_mode}")
    if s.exchange:
        bits.append("has a car to exchange")
    if s.budget_lakh:
        bits.append(f"budget ~{s.budget_lakh:g} lakh")
    if s.test_drive == "yes":
        bits.append("open to test drive" + (f" ({s.visit_when})" if s.visit_when else ""))
    elif s.visit_when:
        bits.append(f"visit: {s.visit_when}")
    if s.payment_amount:
        bits.append(f"mentioned paying Rs {s.payment_amount:,} ({s.payment_kind or 'type unknown'})")
    if outcome == Outcome.CALLBACK:
        bits.append(f"busy, call back: {s.callback_when or 'time not given'}")
    return "; ".join(bits).capitalize() + "." if bits else "Spoke to the customer; could not tell interest."
