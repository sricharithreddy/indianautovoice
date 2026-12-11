"""Keyword rules for Hindi / Hinglish / English replies.

Two jobs:
  1. Safety net on every turn: catch "stop calling" and "wrong number" even if the LLM misses it.
  2. The whole brain when the LLM is slow or down, so a call never dies mid-way.

Deliberately plain: lowercase substring checks over Devanagari and romanised forms.
"""
from __future__ import annotations

import re

from .schema import Slots

_DND = [
    "do not call", "don't call", "dont call", "stop calling", "mat call", "call mat", "call na karo",
    "phone mat", "band karo", "dnd", "number hata", "remove my number", "disturb mat",
    "कॉल मत", "फोन मत", "कॉल न करें", "कॉल ना करें", "परेशान मत", "नंबर हटा", "बंद करो",
]
_WRONG = [
    "wrong number", "galat number", "रॉन्ग नंबर", "गलत नंबर", "maine kuch nahi poocha", "मैंने कुछ नहीं पूछा",
    "i did not enquire", "i didn't enquire", "kaun bol", "who is this",
]
_BUSY = [
    "busy", "baad mein", "baad me", "later", "call back", "callback", "abhi time nahi", "abhi nahi bol",
    "meeting me", "meeting mein", "driving", "बाद में", "अभी टाइम नहीं", "अभी समय नहीं", "बिज़ी", "बिजी",
    "मीटिंग", "ड्राइव",
]
_NO = [
    "not interested", "no interest", "nahi chahiye", "nahin chahiye", "nahi lena", "nahi leni", "interested nahi",
    "interest nahi", "already le li", "already liya", "le li hai", "kharid li", "bought", "no thanks", "nahi",
    "nahin", "नहीं", "नही", "इंटरेस्टेड नहीं", "नहीं चाहिए", "ले ली", "खरीद ली", "no",
]
_YES = [
    "yes", "yeah", "haan", "han ", "ha ", "ji haan", "ji ha", "bilkul", "zaroor", "sure", "interested",
    "lena hai", "leni hai", "lene ka", "plan hai", "soch raha", "soch rahi", "thik hai", "theek hai", "ok",
    "हाँ", "हां", "जी हाँ", "जी हां", "बिल्कुल", "ज़रूर", "जरूर", "लेना है", "लेनी है", "प्लान है", "ठीक है",
]
_UNSURE = [
    "pata nahi", "not sure", "maybe", "dekhte hai", "dekhenge", "soch rahe", "sochna padega", "पता नहीं",
    "देखते हैं", "देखेंगे", "सोचना पड़ेगा",
]
_SPOKEN_NUM = {
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6, "cheh": 6,
    "saat": 7, "aath": 8, "nau": 9, "das": 10, "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पाँच": 5, "पांच": 5,
    "छह": 6, "सात": 7, "आठ": 8, "नौ": 9, "दस": 10,
}


def _has(text: str, words: list[str]) -> bool:
    t = f" {text.lower()} "
    return any(w in t for w in words)


def is_dnd(text: str) -> bool:
    return _has(text, _DND)


def is_wrong_number(text: str) -> bool:
    return _has(text, _WRONG)


def is_busy(text: str) -> bool:
    return _has(text, _BUSY)


def yes_no(text: str) -> str | None:
    """'yes' | 'no' | 'unsure' | None. 'No' words are checked first: 'nahi' beats a stray 'ok'."""
    t = text.lower()
    if _has(t, _UNSURE):
        return "unsure"
    # Whole-word-ish match for very short tokens ("no", "ok", "ha") to avoid hitting "know", "okay".
    if re.search(r"\b(no|nope)\b", t) or _has(t, [w for w in _NO if len(w) > 3]) or "नहीं" in t or "नही" in t:
        return "no"
    if re.search(r"\b(yes|yeah|ok|okay|ha|han|haan|ji)\b", t) or _has(t, [w for w in _YES if len(w) > 3]):
        return "yes"
    return None


def timeline_days(text: str) -> int | None:
    t = text.lower()
    if _has(t, ["abhi", "aaj", "today", "right now", "immediately", "turant", "अभी", "आज", "तुरंत"]):
        return 1
    if _has(t, ["is hafte", "this week", "isi hafte", "kal", "tomorrow", "इस हफ्ते", "कल"]):
        return 5
    if _has(t, ["next week", "agle hafte", "अगले हफ्ते", "ek hafte", "1 week", "एक हफ्ते"]):
        return 10
    if _has(t, ["is mahine", "this month", "इस महीने", "mahine ke andar", "month end"]):
        return 25
    if _has(t, ["next month", "agle mahine", "अगले महीने"]):
        return 40
    if _has(t, ["diwali", "dussehra", "navratri", "festival", "new year", "दिवाली", "दशहरा", "नवरात्रि"]):
        return 45
    if _has(t, ["saal", "year", "साल"]):
        return 365
    m = re.search(r"(\d+|[a-zऀ-ॿ]+)\s*(din|days?|दिन|hafte|hafta|weeks?|हफ्ते|महीने|mahine|mahina|months?)", t)
    if m:
        raw, unit = m.group(1), m.group(2)
        n = int(raw) if raw.isdigit() else _SPOKEN_NUM.get(raw)
        if n:
            if unit in ("din", "day", "days", "दिन"):
                return n
            if unit in ("hafte", "hafta", "week", "weeks", "हफ्ते"):
                return n * 7
            return n * 30
    return None


def test_drive(text: str) -> str | None:
    t = text.lower()
    if _has(t, ["test drive", "टेस्ट ड्राइव", "showroom", "शोरूम", "visit", "aa jaunga", "aaunga", "aaungi", "आऊंगा"]):
        yn = yes_no(text)
        return yn if yn in ("yes", "no") else "yes"
    return None


def payment_mode(text: str) -> str | None:
    t = text.lower()
    if _has(t, ["loan", "finance", "emi", "लोन", "फाइनेंस", "ईएमआई"]):
        return "loan"
    if _has(t, ["cash", "full payment", "campaign", "कैश", "नकद"]):
        return "cash"
    return None


# --- scripted flow used when the LLM is unavailable ------------------------------------

_Q = {
    "hi-IN": {
        "wants_car": "आप अभी नई कार लेने का plan कर रहे हैं?",
        "timeline_days": "ठीक है। आप कब तक कार लेना चाहेंगे?",
        "test_drive": "क्या आप showroom आकर test drive करना चाहेंगे?",
        "payment_mode": "और payment cash से करेंगे या loan से?",
        "callback_when": "कोई बात नहीं। मैं आपको कब call करूँ?",
    },
    "en-IN": {
        "wants_car": "Are you planning to buy a new car right now?",
        "timeline_days": "Okay. By when are you planning to buy?",
        "test_drive": "Would you like to visit the showroom for a test drive?",
        "payment_mode": "And will you pay by cash or take a loan?",
        "callback_when": "No problem. When should I call you back?",
    },
}
_BYE = {
    "hi-IN": {
        "default": "आपका समय देने के लिए धन्यवाद। हमारा sales executive जल्द ही आपसे संपर्क करेगा। नमस्ते!",
        "no": "कोई बात नहीं, आपका समय देने के लिए धन्यवाद। नमस्ते!",
        "dnd": "माफ़ कीजिए, हम आपको दोबारा call नहीं करेंगे। नमस्ते।",
        "wrong": "माफ़ कीजिए, गलत नंबर लग गया। नमस्ते।",
        "callback": "ठीक है, हम आपको बाद में call करेंगे। धन्यवाद!",
    },
    "en-IN": {
        "default": "Thank you for your time. Our sales executive will get in touch with you soon. Goodbye!",
        "no": "No problem at all, thank you for your time. Goodbye!",
        "dnd": "Sorry for the trouble, we will not call you again. Goodbye.",
        "wrong": "Sorry, we dialled the wrong number. Goodbye.",
        "callback": "Sure, we will call you later. Thank you!",
    },
}
_ORDER = ["wants_car", "timeline_days", "test_drive", "payment_mode"]


def _lang(lang: str) -> str:
    return lang if lang in _Q else "hi-IN"


def rule_turn(
    text: str, slots: Slots, lang: str, asked: str | None, skip: frozenset[str] | set[str] = frozenset()
) -> tuple[Slots, str, bool, str | None]:
    """Update slots from the customer's reply to `asked`; return (slots, say, end_call, next_asked)."""
    lang = _lang(lang)
    if is_dnd(text):
        slots.dnd = True
        slots.wants_car = "no"
        return slots, _BYE[lang]["dnd"], True, None
    if is_wrong_number(text):
        slots.wrong_number = True
        return slots, _BYE[lang]["wrong"], True, None
    if is_busy(text) and slots.wants_car != "yes":
        slots.busy = True
        return slots, _Q[lang]["callback_when"], False, "callback_when"

    if asked == "callback_when":
        slots.callback_when = text.strip()[:60] or "later"
        return slots, _BYE[lang]["callback"], True, None

    yn = yes_no(text)

    if asked == "time_ok":  # the greeting asked "do you have two minutes?"
        if yn == "no":
            slots.busy = True
            return slots, _Q[lang]["callback_when"], False, "callback_when"
        if timeline_days(text) is None:
            return slots, _Q[lang]["wants_car"], False, "wants_car"
        asked = "wants_car"  # they volunteered a timeline; fall through and use it

    # Pick up anything volunteered, whatever we asked. A "no" in the reply blocks the timeline:
    # "abhi nahi" must not be read as "right now".
    if yn != "no" and (tl := timeline_days(text)) is not None:
        slots.timeline_days = tl
        if slots.wants_car is None:
            slots.wants_car = "yes"  # naming a time to buy implies they want a car
    if (pm := payment_mode(text)) and not slots.payment_mode:
        slots.payment_mode = pm
    if (td := test_drive(text)) and not slots.test_drive:
        slots.test_drive = td

    if asked == "wants_car" and slots.wants_car is None and yn:
        slots.wants_car = yn
    elif asked == "test_drive" and slots.test_drive is None and yn in ("yes", "no"):
        slots.test_drive = yn

    if slots.wants_car == "no":
        return slots, _BYE[lang]["no"], True, None

    for key in _ORDER:
        if getattr(slots, key) is None and key not in skip:
            if key == "payment_mode" and slots.timeline_days and slots.timeline_days > 60:
                continue  # don't grind a "someday" customer through the full list
            return slots, _Q[lang][key], False, key
    return slots, _BYE[lang]["default"], True, None


def first_question(lang: str) -> str:
    return _Q[_lang(lang)]["wants_car"]
