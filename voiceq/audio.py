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
