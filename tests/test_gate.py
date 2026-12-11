import math
import struct

from voiceq.audio import PrimarySpeakerGate


def tone(amp, frames, hz=200):
    n = 160 * frames
    return b"".join(struct.pack("<h", int(amp * math.sin(2 * math.pi * hz * i / 8000))) for i in range(n))


def rms(b):
    s = struct.unpack(f"<{len(b)//2}h", b)
    return (sum(x * x for x in s) / len(s)) ** 0.5


def test_quiet_background_muted_after_caller_level_learned():
    g = PrimarySpeakerGate()
    assert rms(g.process(tone(6000, 10))) > 3000  # caller passes
    bg = g.process(tone(1200, 10, 330))  # a TV ~14 dB quieter
    assert rms(bg) == 0
    assert g.muted_frames >= 8


def test_caller_still_heard_after_background():
    g = PrimarySpeakerGate()
    g.process(tone(6000, 10))
    g.process(tone(1200, 10))
    assert rms(g.process(tone(5000, 10))) > 3000


def test_soft_but_not_too_soft_caller_passes():
    g = PrimarySpeakerGate()
    g.process(tone(6000, 10))
    assert rms(g.process(tone(3500, 10))) > 2000  # ~5 dB quieter: still the caller


def test_silence_and_room_noise_untouched():
    g = PrimarySpeakerGate()
    g.process(tone(6000, 5))
    assert g.process(tone(100, 5)) == tone(100, 5)


def test_word_tail_hangover_and_disable():
    g = PrimarySpeakerGate()
    g.process(tone(6000, 10))
    tail = g.process(tone(2500, 3))  # fade-out of a word, within hangover
    assert rms(tail) > 1000
    off = PrimarySpeakerGate(enabled=False)
    off.process(tone(6000, 5))
    assert off.process(tone(1200, 5)) == tone(1200, 5)


def test_odd_chunk_sizes():
    g = PrimarySpeakerGate()
    out = g.process(tone(6000, 1)[:-2] + b"")
    assert len(out) == 318
