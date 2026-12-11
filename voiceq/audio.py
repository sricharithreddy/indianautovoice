"""Audio helpers. Everything on the phone line is 16-bit little-endian mono PCM at 8 kHz."""
from __future__ import annotations

import math
import struct

FRAME_BYTES = 320  # 20 ms at 8 kHz, 16-bit mono; telephony chunks should be multiples of this


def strip_wav_header(data: bytes) -> bytes:
    """Bulbul may return a WAV container even for linear16; telephony wants raw samples."""
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        pos = 12
        while pos + 8 <= len(data):
            cid = data[pos : pos + 4]
            (size,) = struct.unpack("<I", data[pos + 4 : pos + 8])
            if cid == b"data":
                return data[pos + 8 : pos + 8 + size] if size < len(data) else data[pos + 8 :]
            pos += 8 + size + (size & 1)
        return data[44:]
    return data


def chunk_pcm(pcm: bytes, size: int = FRAME_BYTES * 10):
    """Split into 200 ms chunks, each a whole number of 20 ms frames (odd tail padded with silence)."""
    for i in range(0, len(pcm), size):
        piece = pcm[i : i + size]
        if len(piece) % FRAME_BYTES:
            piece += b"\x00" * (FRAME_BYTES - len(piece) % FRAME_BYTES)
        yield piece


def seconds(pcm_bytes: int, sample_rate: int = 8000) -> float:
    return pcm_bytes / (2 * sample_rate)


class PrimarySpeakerGate:
    """Keep the voice nearest the microphone; turn down quieter voices (TV, people in the room).

    The caller holds the phone to their mouth, so their voice reaches the mic much louder than anyone
    else. Per 20 ms frame we measure the level in dB and track two numbers:

      - background level: the quiet floor of the line (fast to fall, slow to rise);
      - caller level: the peak level of sustained speech, learned only while the bot is silent
        (so the bot's own voice leaking back is never mistaken for the caller).

    A frame passes if it is within `margin_db` of the caller level; quieter frames are turned down by
    30 dB before speech-to-text hears them. Safety rules, because muting the caller is worse than
    letting a TV through:
      - nothing is touched until about half a second of the caller's speech has been heard;
      - if the caller is not clearly louder than the background, nothing is touched;
      - once the caller's voice opens the gate it stays open for 300 ms, and 40 ms of audio before
        the opening frame is let through too, so word starts and ends are not clipped.
    """

    FRAME = 160  # samples: 20 ms at 8 kHz
    LOOKAHEAD = 2  # frames (40 ms) held back so a word's first sound can be released with it
    HANGOVER = 15  # frames (300 ms) the gate stays open after the caller's voice
    CALIBRATE = 25  # frames (0.5 s) of the caller's speech before the gate does anything
    ATTEN = 0.03  # -30 dB for frames that are turned down

    def __init__(self, margin_db: float = 12.0, enabled: bool = True):
        self.margin_db = margin_db
        self.enabled = enabled
        self.bot_speaking = False  # set by the session; we never learn the caller level then
        self.floor_db = -60.0
        self.voice_db: float | None = None
        self._voiced_run = 0
        self._calibration = 0
        self._hang = 0
        self._pending: list[list] = []
        self.total_frames = 0
        self.muted_frames = 0
        self._recent: list[bool] = []  # muted flags for the last ~2 s, for the live display
        self._window: list[float] = []
        self._muted_speech = 0
        self.relearned = 0

    @staticmethod
    def level_db(frame: bytes) -> float:
        n = len(frame) // 2
        if n == 0:
            return -90.0
        samples = struct.unpack(f"<{n}h", frame[: n * 2])
        rms = (sum(x * x for x in samples) / n) ** 0.5
        return 20 * math.log10(max(rms, 1.0) / 32768)

    @property
    def active(self) -> bool:
        """True once the gate knows the caller's level and it is clearly above the background."""
        return (
            self.enabled
            and self.voice_db is not None
            and self._calibration >= self.CALIBRATE
            and self.voice_db - self.floor_db >= self.margin_db + 6
        )

    def process(self, pcm: bytes) -> bytes:
        if not self.enabled or len(pcm) < 2:
            return pcm
        out = bytearray()
        step = self.FRAME * 2
        for i in range(0, len(pcm), step):
            frame = pcm[i : i + step]
            keep = self._decide(frame)
            if keep:
                for item in self._pending:  # release the start of the word too
                    item[1] = True
            self._pending.append([frame, keep])
            while len(self._pending) > self.LOOKAHEAD:
                out += self._emit(*self._pending.pop(0))
        return bytes(out)

    def flush(self) -> bytes:
        out = b"".join(self._emit(f, k) for f, k in self._pending)
        self._pending = []
        return out

    def _emit(self, frame: bytes, keep: bool) -> bytes:
        self.total_frames += 1
        self._recent.append(not keep)
        if len(self._recent) > 100:
            self._recent.pop(0)
        if keep:
            return frame
        self.muted_frames += 1
        n = len(frame) // 2
        samples = struct.unpack(f"<{n}h", frame[: n * 2])
        return struct.pack(f"<{n}h", *(int(x * self.ATTEN) for x in samples))

    def _decide(self, frame: bytes) -> bool:
        db = self.level_db(frame)
        # Background level: the quiet end (10th percentile) of the last 1.5 s. Speech always has small gaps,
        # so this follows the room, a fan or a steady TV, not the caller.
        self._window.append(db)
        if len(self._window) > 75:
            self._window.pop(0)
        self.floor_db = sorted(self._window)[len(self._window) // 10]
        speechy = db > self.floor_db + 6
        self._voiced_run = self._voiced_run + 1 if speechy else 0

        # Caller level: peak of sustained speech (100 ms+), learned only while the bot is silent.
        if not self.bot_speaking and self._voiced_run >= 5:
            if self.voice_db is None or db > self.voice_db:
                self.voice_db = db if self.voice_db is None else self.voice_db + 0.3 * (db - self.voice_db)
            self._calibration += 1
        if self.voice_db is not None:
            self.voice_db = max(self.voice_db - 0.01, self.floor_db + 6)  # ~0.5 dB/s, if they move the phone away

        if not self.active:
            return True  # not sure yet: leave everything alone
        if db >= self.voice_db - self.margin_db:
            self._hang = self.HANGOVER
            self._muted_speech = 0
            return True
        if self._hang > 0:
            self._hang -= 1
            return True
        if speechy and not self.bot_speaking:
            # Safety net: 4 s of speech turned down with nothing let through means our idea of the caller's
            # level is probably wrong (e.g. learned from someone shouting nearby). Re-learn from this voice.
            self._muted_speech += 1
            if self._muted_speech >= 200:
                self.voice_db = db + self.margin_db / 2
                self._muted_speech = 0
                self.relearned += 1
                return True
        return False

    def stats(self) -> dict:
        muted = sum(self._recent)
        return {
            "voice_db": None if self.voice_db is None else round(self.voice_db),
            "background_db": round(self.floor_db),
            "threshold_db": None if self.voice_db is None else round(self.voice_db - self.margin_db),
            "active": self.active,
            "muted_pct": round(100 * muted / len(self._recent)) if self._recent else 0,
        }


def breath(rate: int, rng, level_db: float = -42.0) -> bytes:
    """A soft in-breath, like a person taking air before a sentence: band-passed noise that swells and cuts.

    Kept ~20 dB below speech and short (0.25-0.4 s) so it reads as breathing, not as noise. A short silence
    follows it, as a person's mouth opens to speak."""
    n = int(rate * rng.uniform(0.25, 0.4))
    # RBJ band-pass around the airflow hiss of an inhale.
    fc, q = min(1400.0, rate * 0.35), 0.7
    w0 = 2 * math.pi * fc / rate
    alpha = math.sin(w0) / (2 * q)
    a0 = 1 + alpha
    b0, b2 = alpha / a0, -alpha / a0
    a1, a2 = -2 * math.cos(w0) / a0, (1 - alpha) / a0
    x1 = x2 = y1 = y2 = 0.0
    out = []
    for i in range(n):
        t = i / n
        env = math.sin(math.pi * (t ** 0.6)) ** 1.6  # rises slowly, ends a little quicker
        x = rng.uniform(-1.0, 1.0)
        y = b0 * x + b2 * x2 - a1 * y1 - a2 * y2
        x2, x1, y2, y1 = x1, x, y1, y
        out.append(y * env)
    rms = (sum(v * v for v in out) / max(n, 1)) ** 0.5 or 1.0
    gain = (10 ** (level_db / 20)) * 32767 / rms
    gap = int(rate * rng.uniform(0.06, 0.12))
    samples = [max(-32768, min(32767, int(v * gain))) for v in out] + [0] * gap
    return struct.pack(f"<{len(samples)}h", *samples)
