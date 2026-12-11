"""Exotel Voicebot-applet WebSocket protocol.

Exotel -> us:  connected | start | media | dtmf | mark | stop      (JSON text frames)
us -> Exotel:  media {payload: base64 PCM} | clear | mark
Audio both ways: base64 of 16-bit little-endian mono PCM, 8 kHz by default (?sample-rate=16000 / 24000 possible).
"""
from __future__ import annotations

import base64
import json
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator
from urllib.parse import parse_qs

log = logging.getLogger("voiceq.exotel")


@dataclass
class StreamInfo:
    stream_sid: str = ""
    call_sid: str = ""
    sample_rate: int = 8000
    custom: dict[str, str] = field(default_factory=dict)


def parse_custom(raw: Any) -> dict[str, str]:
    """custom_parameters arrives either as a dict or as a 'a=1&b=2' string, depending on the account."""
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    if isinstance(raw, str) and raw:
        return {k: v[0] for k, v in parse_qs(raw).items()}
    return {}


class ExotelTransport:
    def __init__(self, ws, query_sample_rate: int = 8000):
        self._ws = ws  # a Starlette/FastAPI WebSocket (or anything with receive_text / send_text)
        self.info = StreamInfo(sample_rate=query_sample_rate)
        self._stopped = False

    async def wait_start(self) -> StreamInfo:
        """Read until the `start` event. Raises if the socket closes first."""
        while True:
            msg = json.loads(await self._ws.receive_text())
            ev = msg.get("event")
            if ev == "start":
                st = msg.get("start", msg)
                self.info.stream_sid = st.get("stream_sid") or msg.get("stream_sid", "")
                self.info.call_sid = st.get("call_sid", "")
                self.info.custom = parse_custom(st.get("custom_parameters"))
                fmt = st.get("media_format") or {}
                if str(fmt.get("sample_rate", "")).isdigit():
                    self.info.sample_rate = int(fmt["sample_rate"])
                return self.info
            if ev == "stop":
                raise ConnectionError("stream stopped before start")

    async def frames(self) -> AsyncIterator[bytes]:
        try:
            while not self._stopped:
                msg = json.loads(await self._ws.receive_text())
                ev = msg.get("event")
                if ev == "media":
                    payload = (msg.get("media") or {}).get("payload")
                    if payload:
                        yield base64.b64decode(payload)
                elif ev == "stop":
                    return
        except Exception as e:  # disconnect = call over; not an error worth a stack trace
            log.info("exotel socket closed: %s", type(e).__name__)

    async def send_audio(self, pcm: bytes) -> None:
        await self._ws.send_text(
            json.dumps(
                {
                    "event": "media",
                    "stream_sid": self.info.stream_sid,
                    "media": {"payload": base64.b64encode(pcm).decode()},
                }
            )
        )

    async def clear(self) -> None:
        await self._ws.send_text(json.dumps({"event": "clear", "stream_sid": self.info.stream_sid}))
