import random
from datetime import datetime

from voiceq.schema import Slots
from voiceq.script import IST, Lead, agent_name, dealer_facts, greeting, system_prompt


def test_every_greeting_discloses_ai_and_recording():
    lead = Lead(name="Ravi", dealer="Sri Hyundai", model="Creta", enquiry_source="website")
    seen = set()
    for seed in range(40):
        g = greeting(lead, "f", "Aparna", random.Random(seed))
        seen.add(g)
        assert "AI assistant" in g and "record" in g and "Aparna" in g and "Creta" in g
    assert len(seen) >= 3  # the opening varies between calls
    male = greeting(lead, "m", "Shubh", random.Random(1))
    assert "बोल रही" not in male and "बात कर रही" not in male  # "call record हो रही है" is fine: call is feminine


def test_agent_name_from_voice():
    assert agent_name("aparna_hi_customer") == "Aparna" and agent_name("priya") is None


def test_prompt_knows_time_dealer_and_customer_but_not_placeholders():
    lead = Lead(
        name="Ravi", dealer="Sri Hyundai", model="Creta", enquiry_source="website", current_car="MG Comet",
        history=["said call after Diwali"], dealer_facts=dealer_facts("Sri Hyundai"),
    )
    p = system_prompt(lead, Slots(), 1, 14, "f", "Aparna", now=datetime(2026, 12, 12, 18, 30, tzinfo=IST))
    assert "Saturday 12 December 2026" in p and "शाम" in p
    assert "10 am to 8 pm" in p and "MG Comet" in p and "website" in p and "after Diwali" in p
    assert "PLACEHOLDER" not in p.split("WHAT YOU KNOW")[2]
    assert "Hyderabadi" in p and "Your name is Aparna" in p
