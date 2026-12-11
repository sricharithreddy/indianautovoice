import pytest

from voiceq import rules
from voiceq.outcome import derive_outcome, score, summarize
from voiceq.schema import Outcome, Slots


@pytest.mark.parametrize(
    "text,expected",
    [
        ("haan ji bilkul", "yes"),
        ("हाँ बिल्कुल", "yes"),
        ("yes I am looking", "yes"),
        ("nahi chahiye", "no"),
        ("नहीं चाहिए", "no"),
        ("already le li hai", "no"),
        ("not interested", "no"),
        ("I know", None),  # "no" inside "know" must not count
        ("pata nahi, dekhenge", "unsure"),
        ("kya hai ye", None),
    ],
)
def test_yes_no(text, expected):
    assert rules.yes_no(text) == expected


@pytest.mark.parametrize(
    "text,days",
    [
        ("is hafte lena hai", 5),
        ("abhi chahiye", 1),
        ("next month", 40),
        ("2 mahine mein", 60),
        ("teen hafte", 21),
        ("दो महीने में", 60),
        ("diwali tak", 45),
        ("pata nahi", None),
    ],
)
def test_timeline(text, days):
    assert rules.timeline_days(text) == days


@pytest.mark.parametrize("text", ["please mat call karo", "do not call me again", "कॉल मत करना", "number hata do"])
def test_dnd(text):
    assert rules.is_dnd(text)


@pytest.mark.parametrize("text", ["wrong number", "galat number hai ye", "गलत नंबर"])
def test_wrong_number(text):
    assert rules.is_wrong_number(text)


def test_abhi_nahi_is_not_a_timeline():
    s = Slots()
    rules.rule_turn("abhi nahi", s, "hi-IN", "wants_car")
    assert s.wants_car == "no" and s.timeline_days is None


def test_greeting_yes_does_not_count_as_wants_car():
    s = Slots()
    _, say, end, asked = rules.rule_turn("haan boliye", s, "hi-IN", "time_ok")
    assert s.wants_car is None and asked == "wants_car" and not end


def test_volunteered_timeline_on_greeting_reply():
    s = Slots()
    rules.rule_turn("haan, is hafte lena hai", s, "hi-IN", "time_ok")
    assert s.wants_car == "yes" and s.timeline_days == 5


# ---- outcome ----------------------------------------------------------------------------

def _o(**kw):
    s = Slots(**kw)
    return s, derive_outcome(s, customer_turns=3)


def test_outcomes():
    assert _o(wants_car="yes", timeline_days=5)[1] == Outcome.INTERESTED_HOT
    assert _o(wants_car="yes", timeline_days=20)[1] == Outcome.INTERESTED_WARM
    assert _o(wants_car="yes", timeline_days=20, test_drive="yes")[1] == Outcome.INTERESTED_HOT
    assert _o(wants_car="yes", timeline_days=120)[1] == Outcome.INTERESTED_LATER
    assert _o(wants_car="yes")[1] == Outcome.INTERESTED_WARM
    assert _o(wants_car="yes", payment_amount=50000, payment_kind="partial")[1] == Outcome.INTERESTED_HOT
    assert _o(wants_car="no")[1] == Outcome.NOT_INTERESTED
    assert _o(dnd=True)[1] == Outcome.NOT_INTERESTED
    assert _o(wrong_number=True)[1] == Outcome.WRONG_NUMBER
    assert _o(busy=True, callback_when="kal")[1] == Outcome.CALLBACK
    assert _o(wants_car="unsure")[1] == Outcome.UNCLEAR
    assert derive_outcome(Slots(), customer_turns=0) == Outcome.NO_RESPONSE


def test_busy_but_interested_is_still_interested():
    # Said yes to buying, then "call me tomorrow": interest wins; callback time stays in slots.
    s, o = _o(wants_car="yes", busy=True, callback_when="kal", timeline_days=10)
    assert o == Outcome.INTERESTED_WARM


def test_score_ordering():
    def sc(**kw):
        s, o = _o(**kw)
        return score(s, o)

    hot = sc(wants_car="yes", timeline_days=5, test_drive="yes", payment_mode="loan")
    warm = sc(wants_car="yes", timeline_days=25)
    later = sc(wants_car="yes", timeline_days=120)
    assert 0 == sc(wants_car="no") < later < warm < hot <= 100


def test_summary_mentions_payment():
    s, o = _o(wants_car="yes", timeline_days=3, payment_amount=100000, payment_kind="partial")
    assert "100,000" in summarize(s, o) and "partial" in summarize(s, o)


def test_wants_human_is_a_callback_and_noted():
    from voiceq.outcome import derive_outcome, summarize
    from voiceq.schema import Outcome, Slots

    s = Slots(wants_human=True, callback_when="shaam 6 baje")
    o = derive_outcome(s, customer_turns=2)
    assert o == Outcome.CALLBACK and "person" in summarize(s, o)


def test_merge_accepts_wants_human_and_playful_is_valid():
    from voiceq.brain import EMOTIONS, merge_slots
    from voiceq.schema import Slots

    s = Slots()
    merge_slots(s, {"wants_human": True})
    assert s.wants_human and "playful" in EMOTIONS
