import math
import random
import struct

from voiceq.audio import PrimarySpeakerGate

RNG = random.Random(1)


def noise(amp, seconds):
    n = int(8000 * seconds)
    return struct.pack(f"<{n}h", *(int(RNG.uniform(-amp, amp)) for _ in range(n)))


def tone(amp, seconds, hz=220):
    n = int(8000 * seconds)
    return struct.pack(f"<{n}h", *(int(amp * math.sin(2 * math.pi * hz * i / 8000)) for i in range(n)))


def mix(a, b):
    n = min(len(a), len(b)) // 2
    x, y = struct.unpack(f"<{n}h", a[: 2 * n]), struct.unpack(f"<{n}h", b[: 2 * n])
    return struct.pack(f"<{n}h", *(max(-32768, min(32767, p + q)) for p, q in zip(x, y)))


def db(pcm):
    return PrimarySpeakerGate.level_db(pcm)


def run(g, pcm):
    out = bytearray()
    for i in range(0, len(pcm), 320):  # feed in 20 ms chunks like the phone line
        out += g.process(pcm[i : i + 320])
    return bytes(out)


def test_tv_much_quieter_than_caller_is_turned_down():
    g = PrimarySpeakerGate(margin_db=12)
    run(g, noise(30, 0.5) + tone(8000, 1.0) + noise(30, 0.5))  # caller speaks: level learned
    assert g.active
    tv = run(g, mix(noise(30, 1.5), tone(600, 1.5, 330)))  # a TV ~22 dB quieter
    assert db(tv[-4000:]) < db(tone(600, 0.5)) - 20  # after the 300 ms hold, the TV is cut by ~30 dB
    caller = run(g, tone(7000, 1.0))
    assert db(caller[2000:]) > -20  # the caller still comes through


def test_nothing_touched_before_the_caller_is_heard():
    g = PrimarySpeakerGate()
    tv = mix(noise(30, 1.0), tone(600, 1.0))
    out = run(g, tv) + g.flush()
    assert out == tv  # with only one voice heard, it is treated as the caller and passed as is


def test_not_filtering_when_caller_is_not_clearly_louder():
    g = PrimarySpeakerGate(margin_db=12)
    loud_room = noise(3000, 1.0)
    run(g, loud_room + mix(noise(3000, 1.0), tone(4000, 1.0)))
    assert not g.active  # caller only a few dB over the room: do nothing rather than risk cutting them


def test_bot_voice_never_sets_the_caller_level():
    g = PrimarySpeakerGate()
    g.bot_speaking = True
    run(g, noise(30, 0.3) + tone(20000, 1.0))  # bot audio leaking into the mic
    assert g.voice_db is None and not g.active


def test_word_start_and_soft_tail_kept():
    g = PrimarySpeakerGate(margin_db=12)
    run(g, noise(30, 0.5) + tone(8000, 1.0) + noise(30, 0.5))
    soft_tail = tone(8000, 0.2) + tone(1500, 0.2)  # a word fading out within the 300 ms hold
    out = run(g, soft_tail) + g.flush()
    assert db(out[-1600:]) > db(tone(1500, 0.1)) - 3


def test_disabled_and_odd_sizes():
    off = PrimarySpeakerGate(enabled=False)
    x = tone(600, 0.3)
    assert off.process(x) == x
    g = PrimarySpeakerGate()
    out = g.process(tone(6000, 0.02)[:-2]) + g.flush()
    assert len(out) == 318


def test_relearns_if_it_learned_a_shout_as_the_caller():
    g = PrimarySpeakerGate(margin_db=12)
    run(g, noise(30, 0.5) + tone(30000, 1.0) + noise(30, 0.5))  # someone shouting next to the phone
    speech = b"".join(tone(2500, 0.3) + noise(30, 0.1) for _ in range(14))  # quieter caller, talking in syllables
    out = run(g, speech)
    assert g.relearned == 1 and db(out[-4800:-1600]) > db(tone(2500, 0.3)) - 4  # after ~4 s they come through


def test_breath_is_short_and_quiet():
    from voiceq.audio import breath

    for rate in (8000, 24000):
        b = breath(rate, random.Random(3))
        secs = len(b) / 2 / rate
        assert 0.3 <= secs <= 0.53
        assert -48 < PrimarySpeakerGate.level_db(b) < -40  # ~20 dB under normal speech
