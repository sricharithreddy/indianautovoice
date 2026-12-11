import asyncio

from tests.conftest import FakeLLM, FakeSTT, FakeTransport, FakeTTS, MemorySink
from voiceq.schema import Outcome
from voiceq.session import CallSession


def say(text, end=False, **slots):
    return {"say": text, "end_call": end, "slots": slots, "lang": "hi-IN"}


def make(settings, lead, llm, tts=None, stt=None):
    tr, sink = FakeTransport(), MemorySink()
    stt = stt or FakeSTT()
    tts = tts or FakeTTS()
    return CallSession(settings, lead, tr, stt, tts, llm, sink, call_sid="CA1"), tr, stt, tts, sink


async def customer(stt, tts, replies, delay=0.25):
    """Says each reply after the bot finishes speaking its previous line."""
    for r in replies:
        await tts.spoken_q.get()
        await asyncio.sleep(delay)
        stt.push("transcript", r)


async def test_full_call_hot_lead(settings, lead):
    llm = FakeLLM([
        say("कब तक?", wants_car="yes"),
        say("test drive?", timeline_days=5),
        say("धन्यवाद", end=True, test_drive="yes", payment_mode="loan"),
    ])
    s, tr, stt, tts, sink = make(settings, lead, llm)
    cust = asyncio.create_task(customer(stt, tts, ["haan", "is hafte", "haan, loan se"]))
    result = await asyncio.wait_for(s.run(), 15)
    await cust
    assert result.outcome == Outcome.INTERESTED_HOT and result.score >= 90
    assert result.ai_complete and result.fallback_turns == 0
    assert sink.results == [result]
    assert [t["role"] for t in result.transcript] == ["bot", "customer", "bot", "customer", "bot", "customer", "bot"]
    assert tr.sent and result.usage["tts_chars"] > 0 and result.usage["est_cost_inr"] > 0
    assert stt.closed


async def test_call_survives_llm_outage(settings, lead):
    s, tr, stt, tts, sink = make(settings, lead, FakeLLM([RuntimeError("x")] * 2))
    cust = asyncio.create_task(customer(stt, tts, ["haan boliye", "haan lena hai", "is hafte", "haan", "loan"]))
    result = await asyncio.wait_for(s.run(), 15)
    await cust
    assert result.outcome in (Outcome.INTERESTED_HOT, Outcome.INTERESTED_WARM)
    assert result.fallback_turns == result.customer_turns and not result.ai_complete


async def test_not_interested_ends_quickly(settings, lead):
    llm = FakeLLM([say("कोई बात नहीं, धन्यवाद", end=True, wants_car="no", not_interested_reason="bought elsewhere")])
    s, tr, stt, tts, sink = make(settings, lead, llm)
    cust = asyncio.create_task(customer(stt, tts, ["nahi, le li"]))
    result = await asyncio.wait_for(s.run(), 15)
    await cust
    assert result.outcome == Outcome.NOT_INTERESTED and result.score == 0
    assert "bought elsewhere" in result.summary


async def test_silence_twice_is_no_response(settings, lead):
    s, tr, stt, tts, sink = make(settings, lead, FakeLLM([]))
    result = await asyncio.wait_for(s.run(), 15)
    assert result.outcome == Outcome.NO_RESPONSE
    assert len(tts.spoken) == 2  # greeting + one "can you hear me?"


async def test_background_noise_does_not_cut_the_bot_off(settings, lead):
    llm = FakeLLM([])
    tts = FakeTTS(seconds=1.5)
    s, tr, stt, _, sink = make(settings, lead, llm, tts=tts)

    async def noise():
        await tts.spoken_q.get()
        await asyncio.sleep(0.3)
        stt.push("speech_start")  # traffic / fan / cough: sound detected, but no words
        await asyncio.sleep(0.2)
        stt.push("speech_start")

    t = asyncio.create_task(noise())
    await asyncio.wait_for(s.run(), 15)
    await t
    assert tr.clears == 0
    assert sum(len(p) for p in tr.sent) >= 1.5 * 16000 * 0.9  # the whole greeting was played


async def test_short_grunt_does_not_interrupt_but_a_sentence_does(settings, lead):
    s, tr, stt, tts, sink = make(settings, lead, FakeLLM([]), tts=FakeTTS(seconds=1.5))
    assert not s._is_interruption("transcript", "hmm")
    assert s._is_interruption("transcript", "nahi chahiye")
    assert s._is_interruption("transcript", "bilkul")
    assert not s._is_interruption("speech_start", "")


async def test_barge_in_clears_audio_and_keeps_listening(settings, lead):
    llm = FakeLLM([say("धन्यवाद", end=True, wants_car="no")])
    tts = FakeTTS(seconds=3.0)  # long greeting so there is something to interrupt
    s, tr, stt, _, sink = make(settings, lead, llm, tts=tts)

    async def interrupt():
        await tts.spoken_q.get()
        await asyncio.sleep(0.5)
        stt.push("speech_start")
        await asyncio.sleep(0.1)
        stt.push("transcript", "nahi chahiye")

    t = asyncio.create_task(interrupt())
    result = await asyncio.wait_for(s.run(), 15)
    await t
    assert tr.clears == 1
    assert result.outcome == Outcome.NOT_INTERESTED
    # the 3 s greeting was cut short: well under 3 s of audio had been sent when we cleared
    assert tr.sent_at_clear < 3.0 * 16000 * 0.5


async def test_hangup_mid_call_still_reports(settings, lead):
    llm = FakeLLM([say("कब तक?", wants_car="yes", timeline_days=40)])
    s, tr, stt, tts, sink = make(settings, lead, llm)

    async def script():
        await tts.spoken_q.get()
        await asyncio.sleep(0.25)
        stt.push("transcript", "haan")
        await tts.spoken_q.get()
        await asyncio.sleep(0.25)
        tr.hangup()

    t = asyncio.create_task(script())
    result = await asyncio.wait_for(s.run(), 15)
    await t
    assert result.outcome == Outcome.INTERESTED_LATER  # what we learned before they hung up is kept
    assert len(sink.results) == 1


async def test_crash_before_any_data_is_no_ai_response(settings, lead):
    s, tr, stt, tts, sink = make(settings, lead, None, stt=FakeSTT(fail_start=True))
    result = await asyncio.wait_for(s.run(), 15)
    assert result.outcome == Outcome.NO_AI_RESPONSE and result.score == 0 and not result.ai_complete
    assert sink.results == [result]  # Autoprism is told, so it can fall back to its own rules


async def test_sink_failure_does_not_crash_the_call(settings, lead):
    class BrokenSink:
        async def publish(self, r):
            raise RuntimeError("disk full")

    s, tr, stt, tts, _ = make(settings, lead, FakeLLM([]))
    s.sink = BrokenSink()
    result = await asyncio.wait_for(s.run(), 15)
    assert result.outcome == Outcome.NO_RESPONSE


def test_stop_words():
    from voiceq.session import is_stop_word

    for t in ("रुको।", "Wait.", "hold on", "नहीं।", "हेलो?", "एक मिनट"):
        assert is_stop_word(t), t
    for t in ("हाँ।", "ठीक है", "मुझे creta चाहिए"):
        assert not is_stop_word(t), t


async def test_short_stop_word_interrupts_the_bot(settings, lead):
    s, tr, stt, tts, sink = make(settings, lead, FakeLLM([say("धन्यवाद", end=True, wants_car="no")]), tts=FakeTTS(seconds=3.0))

    async def cust():
        await tts.spoken_q.get()
        await asyncio.sleep(0.5)
        stt.push("transcript", "रुको।")

    c = asyncio.create_task(cust())
    await asyncio.wait_for(s.run(), 15)
    await c
    assert tr.clears >= 1


async def test_streamed_line_is_spoken_once(settings, lead):
    llm = FakeLLM([say("कब तक लेना है?", wants_car="yes"), say("धन्यवाद", end=True, wants_car="no")])
    s, tr, stt, tts, sink = make(settings, lead, llm)
    c = asyncio.create_task(customer(stt, tts, ["haan", "nahi lena"]))
    await asyncio.wait_for(s.run(), 15)
    await c
    lines = [t for t, _ in tts.spoken]
    assert lines.count("कब तक लेना है?") == 1


async def test_waits_for_hello_before_greeting(settings, lead):
    settings = settings.__class__(**{**settings.__dict__, "wait_for_hello_s": 2.0})
    s, tr, stt, tts, sink = make(settings, lead, FakeLLM([say("धन्यवाद", end=True, wants_car="no")]))
    loop = asyncio.get_running_loop()
    t0 = loop.time()

    async def cust():
        await asyncio.sleep(0.4)
        stt.push("transcript", "हेलो?")
        await tts.spoken_q.get()
        greeted = loop.time() - t0
        await asyncio.sleep(0.25)
        stt.push("transcript", "nahi chahiye")
        return greeted

    c = asyncio.create_task(cust())
    await asyncio.wait_for(s.run(), 15)
    greeted = await c
    assert 0.35 < greeted < 1.5  # greeted right after the hello, not before it and not after the full wait


def test_strip_leading_ack():
    from voiceq.session import strip_leading_ack

    assert strip_leading_ack("जी, आप कब आएँगे?", "अच्छा,") == "आप कब आएँगे?"
    assert strip_leading_ack("ठीक है। कौन सा model?", "जी,") == "कौन सा model?"
    assert strip_leading_ack("जीप चाहिए?", "जी,") == "जीप चाहिए?"
    assert strip_leading_ack("जी", "जी,") == "जी"


async def test_slow_reply_gets_a_filler_first(settings, lead):
    settings = settings.__class__(**{**settings.__dict__, "filler_chance": 1.0, "filler_after_s": 0.3})

    class Delayed(FakeLLM):
        async def respond(self, system, history, on_say=None):
            await asyncio.sleep(0.8)
            return await super().respond(system, history, on_say)

    llm = Delayed([say("जी, कब तक लेना है?", wants_car="yes"), say("धन्यवाद", end=True, wants_car="no")])
    s, tr, stt, tts, sink = make(settings, lead, llm)

    async def cust():
        await tts.spoken_q.get()
        await asyncio.sleep(0.25)
        stt.push("transcript", "haan")
        filler = await tts.spoken_q.get()
        reply = await tts.spoken_q.get()
        await asyncio.sleep(0.25)
        stt.push("transcript", "nahi lena")
        return filler, reply

    c = asyncio.create_task(cust())
    await asyncio.wait_for(s.run(), 15)
    filler, reply = await c
    assert filler in CallSession.FILLERS["hi-IN"]
    assert reply == "कब तक लेना है?"
    assert [t for t, _ in tts.spoken].count("कब तक लेना है?") == 1


def test_backchannel_and_short_answer():
    from voiceq.session import is_backchannel, is_short_answer

    for t in ("हाँ।", "हाँ जी", "अच्छा अच्छा", "ok", "हम्म"):
        assert is_backchannel(t), t
    for t in ("हाँ, लेकिन अभी नहीं", "नहीं", "मुझे creta चाहिए", "रुको"):
        assert not is_backchannel(t), t
    assert is_short_answer("नहीं।") and is_short_answer("हाँ जी") and not is_short_answer("अगले महीने लूँगा")


async def test_listening_word_mid_line_neither_interrupts_nor_counts_as_answer(settings, lead):
    llm = FakeLLM([say("कब तक?", wants_car="yes"), say("धन्यवाद", end=True, wants_car="no")])
    s, tr, stt, tts, sink = make(settings, lead, llm, tts=FakeTTS(seconds=3.0))

    async def cust():
        await tts.spoken_q.get()  # greeting, 3 s long
        await asyncio.sleep(0.5)
        stt.push("transcript", "हाँ जी")  # listening, early in the line
        await asyncio.sleep(3.0)
        stt.push("transcript", "haan lena hai")
        await tts.spoken_q.get()
        await asyncio.sleep(0.3)
        stt.push("transcript", "nahi")

    c = asyncio.create_task(cust())
    result = await asyncio.wait_for(s.run(), 20)
    await c
    assert tr.clears == 0
    customer_lines = [t["text"] for t in result.transcript if t["role"] == "customer"]
    assert "हाँ जी" not in customer_lines and customer_lines[0] == "haan lena hai"


async def test_claude_starts_before_the_turn_ends_and_is_reused(settings, lead):
    calls = []

    class Counting(FakeLLM):
        async def respond(self, system, history, on_say=None):
            calls.append(history[-1]["content"])
            return await super().respond(system, history, on_say)

    llm = Counting([say("कब तक?", wants_car="yes"), say("धन्यवाद", end=True, wants_car="no")])
    s, tr, stt, tts, sink = make(settings, lead, llm)
    c = asyncio.create_task(customer(stt, tts, ["haan lena hai", "nahi"]))
    await asyncio.wait_for(s.run(), 15)
    await c
    assert calls == ["haan lena hai", "nahi"]  # one call per turn: the early one was used, not repeated


async def test_draft_is_dropped_when_they_keep_talking(settings, lead):
    calls = []

    class Counting(FakeLLM):
        async def respond(self, system, history, on_say=None):
            calls.append(history[-1]["content"])
            await asyncio.sleep(0.05)
            return say("कब तक?", wants_car="yes") if len(calls) < 3 else say("धन्यवाद", end=True, wants_car="no")

    s, tr, stt, tts, sink = make(settings, lead, Counting([]))

    async def cust():
        await tts.spoken_q.get()
        await asyncio.sleep(0.25)
        stt.push("transcript", "haan")
        await asyncio.sleep(0.1)  # quicker than the wait after "haan"? no: short answers wait 0.25 s
        stt.push("speech_start", "")
        stt.push("transcript", "lena hai is mahine")
        await tts.spoken_q.get()
        await asyncio.sleep(0.3)
        stt.push("transcript", "nahi")

    c = asyncio.create_task(cust())
    result = await asyncio.wait_for(s.run(), 15)
    await c
    assert calls[0] == "haan" and calls[1] == "haan lena hai is mahine"
    assert [t["text"] for t in result.transcript if t["role"] == "customer"][0] == "haan lena hai is mahine"


def test_breathing_only_before_some_longer_lines(settings, lead):
    settings = settings.__class__(**{**settings.__dict__, "breath": True})
    s, *_ = make(settings, lead, FakeLLM([]))
    long_line = "Creta में सबसे ज़्यादा आपको क्या पसंद आया, design या features?"
    picks = [s._should_breathe(long_line) for _ in range(200)]
    assert any(picks) and not all(picks)
    assert not any(a and b for a, b in zip(picks, picks[1:]))  # never two lines running
    assert not s._should_breathe("जी, बताइए")  # short lines never
