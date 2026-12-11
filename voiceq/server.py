"""FastAPI app: the endpoint Exotel's Voicebot applet connects to.

Run:  uvicorn voiceq.server:app --host 0.0.0.0 --port 8000
Exotel applet URL:  wss://<your-host>/exotel/ws?sample-rate=8000   (custom parameter: lead=<lead_id>)
"""

from __future__ import annotations

import asyncio

import base64
import logging
import os
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from .config import Settings
from .exotel import ExotelTransport
from .leads import load_lead
from .llm import AnthropicLLM
from .session import CallSession
from .sink import FileAndWebhookSink
from .speech import CachedTTS, SarvamSTT, SarvamTTS

logging.basicConfig(level=os.getenv("VOICEQ_LOG", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("voiceq.server")

SETTINGS = Settings.from_env()
_ACTIVE = 0


def make_tts(speaker: str | None = None) -> CachedTTS:
    """A fresh TTS per call: it owns one long-lived Sarvam socket, so it must not be shared."""
    speaker = speaker or SETTINGS.tts_speaker
    return CachedTTS(
        SarvamTTS(
            SETTINGS.sarvam_api_key,
            SETTINGS.tts_model,
            speaker,
            SETTINGS.sample_rate,
            SETTINGS.tts_pace,
            pace_jitter=SETTINGS.tts_pace_jitter,
        ),
        SETTINGS.cache_dir,
        speaker,
        SETTINGS.tts_model,
        SETTINGS.sample_rate,
        SETTINGS.tts_pace,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not SETTINGS.sarvam_api_key:
        raise RuntimeError("SARVAM_API_KEY is not set")
    app.state.make_tts = make_tts
    app.state.sink = FileAndWebhookSink(SETTINGS.results_dir, SETTINGS.webhook_url, SETTINGS.webhook_token)
    app.state.llm = AnthropicLLM(SETTINGS.llm_model) if SETTINGS.anthropic_key_present else None
    if app.state.llm is None:
        log.warning("ANTHROPIC_API_KEY not set: calls will run on the keyword fallback only")
    yield


app = FastAPI(title="voiceq", lifespan=lifespan)

from .webtalk import router as _web_router  # noqa: E402  (after `app`, avoids a circular import)

app.include_router(_web_router)


@app.get("/health")
async def health():
    return {"ok": True, "active_calls": _ACTIVE, "llm": app.state.llm is not None}


def _authorised(ws: WebSocket) -> bool:
    """Exotel sends `Authorization: Basic base64(key:token)` on the socket. Check it if configured."""
    user, pw = os.getenv("EXOTEL_WS_USER"), os.getenv("EXOTEL_WS_PASS")
    if not (user and pw):
        return True
    got = ws.headers.get("authorization", "")
    want = "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()
    return secrets.compare_digest(got, want)


@app.websocket("/exotel/ws")
async def exotel_ws(ws: WebSocket):
    global _ACTIVE
    if not _authorised(ws):
        await ws.close(code=1008)
        return
    await ws.accept()
    rate = int(ws.query_params.get("sample-rate", SETTINGS.sample_rate))
    transport = ExotelTransport(_Adapter(ws), query_sample_rate=rate)
    _ACTIVE += 1
    tts = None
    try:
        info = await transport.wait_start()
        lead = await load_lead(SETTINGS, info.custom.get("lead") or info.custom.get("lead_id"))
        stt = SarvamSTT(SETTINGS.sarvam_api_key, SETTINGS.stt_model, info.sample_rate)
        if info.sample_rate != SETTINGS.sample_rate:
            # TTS is synthesised at SETTINGS.sample_rate; a mismatch would play as chipmunk audio.
            log.error("Exotel stream is %s Hz but VOICEQ_SAMPLE_RATE=%s; rejecting", info.sample_rate, SETTINGS.sample_rate)
            return
        tts = make_tts()
        asyncio.create_task(tts.prewarm(lead.language))  # open the TTS socket while the greeting is prepared
        session = CallSession(SETTINGS, lead, transport, stt, tts, app.state.llm, app.state.sink, call_sid=info.call_sid)
        result = await session.run()
        log.info(
            "call %s lead=%s outcome=%s score=%s turns=%s fallback=%s cost~Rs%.2f",
            info.call_sid, lead.lead_id, result.outcome.value, result.score, result.customer_turns,
            result.fallback_turns, result.usage.get("est_cost_inr", 0),
        )
    except (WebSocketDisconnect, ConnectionError):
        log.info("socket closed before the call started")
    finally:
        _ACTIVE -= 1
        if tts is not None:
            await tts.close()
        try:
            await ws.close()
        except Exception:
            pass


class _Adapter:
    """Gives Starlette's WebSocket the receive_text/send_text shape ExotelTransport expects."""

    def __init__(self, ws: WebSocket):
        self._ws = ws

    async def receive_text(self) -> str:
        return await self._ws.receive_text()

    async def send_text(self, s: str) -> None:
        await self._ws.send_text(s)
