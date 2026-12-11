"""Audio helpers. Everything on the phone line is 16-bit little-endian mono PCM at 8 kHz."""
from __future__ import annotations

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
    """Free 'main voice only' filter based on loudness.

    The caller holds the phone to their mouth, so their voice is much louder than a TV or a person across
    the room. We learn the caller's usual level and mute speech-like audio that is far quieter than it, so
    the speech-to-text never hears it. Limits: it cannot remove a background voice that is as loud as the
    caller, and the first sounds of a call are used to learn the level, so they always pass.
    """

    FRAME = 160  # 20 ms at 8 kHz
    MIN_SPEECH_RMS = 350.0  # below this it is room noise, not speech; passed through untouched
    HANGOVER_FRAMES = 12  # 240 ms: keep the gate open after the caller's last loud frame (word tails)

    def __init__(self, ratio: float = 0.35, enabled: bool = True):
        self.ratio = ratio
        self.enabled = enabled
        self.level = 0.0  # caller's typical speech RMS; 0 = not learned yet
        self._hang = 0
        self.muted_frames = 0
        self.total_frames = 0

    def process(self, pcm: bytes) -> bytes:
        if not self.enabled or len(pcm) < 2:
            return pcm
        out = bytearray()
        step = self.FRAME * 2
        for i in range(0, len(pcm), step):
            frame = pcm[i : i + step]
            out += frame if self._keep(frame) else b"\x00" * len(frame)
        return bytes(out)

    def _keep(self, frame: bytes) -> bool:
        n = len(frame) // 2
        if n == 0:
            return True
        samples = struct.unpack(f"<{n}h", frame[: n * 2])
        rms = (sum(x * x for x in samples) / n) ** 0.5
        self.total_frames += 1
        if rms < self.MIN_SPEECH_RMS:
            self.level *= 0.9995  # slow drift down so a caller who moves the phone away is not gated out
            return True
        if self.level == 0.0:
            self.level = rms
            self._hang = self.HANGOVER_FRAMES
            return True
        if rms >= self.level * 0.5:  # follows the louder voice only; quiet background never drags it down
            self.level += 0.08 * (rms - self.level)
        self.level = max(self.level * 0.9995, self.MIN_SPEECH_RMS)
        if rms >= self.level * self.ratio:
            self._hang = self.HANGOVER_FRAMES
            return True
        if self._hang > 0 and rms >= self.level * self.ratio * 0.6:
            self._hang -= 1
            return True
        self.muted_frames += 1
        return False
