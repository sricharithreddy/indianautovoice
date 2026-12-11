import asyncio

import pytest

from tests.conftest import FakeLLM, SlowLLM
from voiceq.brain import Brain, merge_slots
from voiceq.outcome import derive_outcome
from voiceq.script import Lead
from voiceq.schema import Outcome, Slots


def say(text, end=False, **slots):
    return {"say": text, "end_call": end, "slots": slots, "lang": "hi-IN"}


async def test_llm_path_fills_slots_and_ends(lead):
    llm = FakeLLM([
        say("कब तक लेना चाहेंगे?", wants_car="yes"),
        say("धन्यवाद!", end=True, timeline_days=5, test_drive="yes"),
    ])
    b = Brain(lead, llm)
    b.open()
    t1 = await b.handle("haan")
    t2 = await b.handle("is hafte, test drive bhi")
    assert t1.used_llm and not t1.end_call and t2.end_call
    assert derive_outcome(b.slots, customer_turns=b.customer_turns) == Outcome.INTERESTED_HOT
    assert b.fallback_turns == 0


async def test_history_starts_with_user_and_alternates(lead):
    llm = FakeLLM([say("ok", wants_car="yes")])
    b = Brain(lead, llm)
    b.open()
    await b.handle("haan")
    roles = [m["role"] for m in b.history]
    assert roles[0] == "user" and all(a != c for a, c in zip(roles, roles[1:]))


async def test_timeout_falls_back_to_rules(lead):
    b = Brain(lead, SlowLLM(), llm_timeout_s=0.05)
    b.open()
    t = await b.handle("haan boliye")
    assert not t.used_llm and b.fallback_turns == 1
    assert "कार" in t.say  # scripted "are you planning to buy" question


@pytest.mark.parametrize("bad", [RuntimeError("api down"), {"say": "", "end_call": False, "slots": {}}, {"nonsense": 1}])
async def test_bad_llm_output_falls_back(lead, bad):
    b = Brain(lead, FakeLLM([bad]))
    b.open()
    t = await b.handle("haan")
    assert not t.used_llm and t.say


async def test_llm_disabled_after_three_failures(lead):
    llm = FakeLLM([RuntimeError("x"), RuntimeError("x"), RuntimeError("x")])
    b = Brain(lead, llm)
    b.open()
    await b.handle("haan")
    await b.handle("haan lena hai")
    await b.handle("is hafte")
    await b.handle("loan")
    assert llm.calls == 3  # fourth turn did not even try


async def test_mid_call_failure_resumes_from_correct_question(lead):
    llm = FakeLLM([say("कब तक?", wants_car="yes"), RuntimeError("blip")])
    b = Brain(lead, llm)
    b.open()
    await b.handle("haan")
    t = await b.handle("is hafte")  # LLM fails here; rules must pick up the timeline and ask the next thing
    assert b.slots.timeline_days == 5
    assert "test drive" in t.say


async def test_dnd_safety_net_beats_a_distracted_llm(lead):
    llm = FakeLLM([say("आप कौन सी कार लेना चाहेंगे?")])  # LLM ignores the request to stop
    b = Brain(lead, llm)
    b.open()
    t = await b.handle("please mat call karo")
    assert b.slots.dnd and t.end_call
    assert derive_outcome(b.slots, customer_turns=1) == Outcome.NOT_INTERESTED


async def test_max_turns_forces_goodbye(lead):
    llm = FakeLLM([say("और बताइए?", wants_car="yes")] * 3)
    b = Brain(lead, llm, max_turns=3)
    b.open()
    await b.handle("ok")
    await b.handle("ok")
    t = await b.handle("ok")
    assert t.end_call


def test_merge_slots_ignores_garbage():
    s = Slots()
    merge_slots(s, {
        "wants_car": "definitely", "timeline_days": "soon", "payment_amount": -5, "budget_lakh": 9999,
        "dnd": "yes", "test_drive": "yes", "model": "  Creta  ", "payment_mode": "loan",
    })
    assert s.wants_car is None and s.timeline_days is None and s.payment_amount is None
    assert s.budget_lakh is None and not s.dnd
    assert s.test_drive == "yes" and s.model == "Creta" and s.payment_mode == "loan"


def test_merge_slots_flags_never_switch_off():
    s = Slots(dnd=True)
    merge_slots(s, {"dnd": False})
    assert s.dnd


async def test_language_switch_applies_only_to_supported_codes(lead):
    llm = FakeLLM([
        {"say": "ఎప్పుడు?", "end_call": False, "slots": {}, "lang": "te-IN"},
        {"say": "?", "end_call": False, "slots": {}, "lang": "xx-XX"},
    ])
    b = Brain(lead, llm)
    b.open()
    t = await b.handle("telugu lo matladandi")
    assert t.lang == "te-IN"
    t = await b.handle("hmm")
    assert t.lang == "te-IN"  # bogus code ignored, language unchanged


@pytest.mark.asyncio
async def test_rules_fallback_never_asks_same_question_three_times():
    b = Brain(Lead(lead_id="1", name="A", dealer="D", model="Venue", language="hi-IN"), None)
    b.open()
    asked = []
    for _ in range(4):
        t = await b.handle("hmm blah")  # unparseable every time
        asked.append(t.say)
        if t.end_call:
            break
    assert len(set(a.replace("माफ़ कीजिए, दोबारा बताइए। ", "") for a in asked[:3])) >= 2
