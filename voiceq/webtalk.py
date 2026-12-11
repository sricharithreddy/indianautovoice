"""Talk to the agent from a phone browser: no Exotel, no laptop. Open /talk?key=... and tap Start.

Audio over the socket: binary 16-bit little-endian mono PCM. Browser -> server 8 kHz; server -> browser VOICEQ_WEB_RATE (24 kHz).
Server -> page also sends the text frame {"event":"clear"} to cut playback on barge-in.
The page is for testing voice quality and conversation flow; real calls use the Exotel endpoint.
"""

from __future__ import annotations

import asyncio
import dataclasses
import html

import json
import logging
import os
import secrets
import time
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, Request, WebSocket
from fastapi.responses import HTMLResponse, PlainTextResponse
from starlette.websockets import WebSocketDisconnect

log = logging.getLogger("voiceq.webtalk")
router = APIRouter()


def _key_ok(given: str | None) -> bool:
    """Every call here spends Sarvam and Claude credits, so the link is useless without the key."""
    want = os.getenv("VOICEQ_TALK_KEY", "")
    return bool(want) and secrets.compare_digest(given or "", want)


def web_rate() -> int:
    """Default audio rate for the browser test: 8 kHz, what a real phone call carries.
    The page can pick 16/22/24 kHz per call to compare."""
    return int(os.getenv("VOICEQ_WEB_RATE", "8000"))


RATES = (8000, 16000, 22050, 24000)  # what Bulbul's streaming API accepts


class WebTransport:
    def __init__(self, ws: WebSocket, out_rate: int | None = None):
        self._ws = ws
        self.out_rate = out_rate or web_rate()  # server -> browser; browser -> server stays 8 kHz

    async def frames(self) -> AsyncIterator[bytes]:
        try:
            while True:
                msg = await self._ws.receive()
                if msg["type"] == "websocket.disconnect":
                    return
                if msg.get("bytes"):
                    yield msg["bytes"]
                elif msg.get("text") == "stop":
                    return
        except (WebSocketDisconnect, RuntimeError):
            return

    async def send_audio(self, pcm: bytes) -> None:
        await self._ws.send_bytes(pcm)

    async def clear(self) -> None:
        await self._ws.send_text(json.dumps({"event": "clear"}))

    async def notify(self, who: str, text: str) -> None:
        """Show what was heard / said on the test page, so you can tell whether your voice was caught."""
        await self._ws.send_text(json.dumps({"event": "log", "who": who, "text": text}))


def _num(q, key: str, lo: float, hi: float) -> float | None:
    try:
        v = float(q.get(key, ""))
    except ValueError:
        return None
    return v if lo <= v <= hi else None


def _test_overrides(q, st) -> dict:
    """Settings the test page may change for one call. Everything is range-checked; unknown values are ignored."""
    out: dict = {}
    if (v := _num(q, "pace", 0.8, 1.3)) is not None:
        out["tts_pace"] = v
    if q.get("vary") in ("on", "off"):
        out["tts_pace_jitter"] = st.tts_pace_jitter or 0.03 if q.get("vary") == "on" else 0.0
    if q.get("fillers") in ("on", "off"):
        out["filler_after_s"] = (st.filler_after_s or 0.8) if q.get("fillers") == "on" else 0.0
    if q.get("breath") in ("on", "off"):
        out["breath"] = q.get("breath") == "on"
    if q.get("emotion") in ("on", "off"):
        out["emotion_on"] = q.get("emotion") == "on"
    if q.get("isolate") in ("off", "gentle", "strong"):
        out["primary_gate"] = q.get("isolate") != "off"
        if q.get("isolate") != "off":
            out["gate_margin_db"] = 14.0 if q.get("isolate") == "gentle" else 9.0
    if (v := _num(q, "wait", 0.0, 1.0)) is not None:  # extra wait before replying, on top of the learned one
        out["endpoint_min_s"] = max(st.endpoint_min_s, v)
        out["endpoint_start_s"] = max(st.endpoint_start_s, v)
    return out


@router.get("/llmcheck")
async def llmcheck(request: Request, key: str = ""):
    """Makes one tiny Claude call and shows the exact error, so a failing key/model/credit is visible from a phone."""
    if not _key_ok(key):
        raise HTTPException(404)
    from . import server as srv

    llm = request.app.state.llm
    if llm is None:
        return {"ok": False, "error": "ANTHROPIC_API_KEY is not set on the server"}
    t0 = time.monotonic()
    try:
        out = await llm.respond(
            "You are a test. Call the respond tool with say='ok', end_call=false, slots={}.",
            [{"role": "user", "content": "test"}],
        )
        return {"ok": True, "model": srv.SETTINGS.llm_model, "latency_ms": int((time.monotonic() - t0) * 1000), "say": out.get("say")}
    except Exception as e:
        return {"ok": False, "model": srv.SETTINGS.llm_model, "latency_ms": int((time.monotonic() - t0) * 1000),
                "error": f"{type(e).__name__}: {e}"[:400]}


@router.get("/talk")
async def talk(key: str = ""):
    if not _key_ok(key):
        return PlainTextResponse("Not found", status_code=404)
    from . import server as srv
    from .speech import VOICES

    default = srv.SETTINGS.tts_speaker
    opts = "".join(
        f'<option value="{html.escape(v)}"{" selected" if v == default else ""}>{html.escape(label)}</option>'
        for v, (label, _) in VOICES.items()
    )
    if default not in VOICES:
        opts = f'<option value="" selected>{html.escape(default)} (server setting)</option>' + opts
    return HTMLResponse(PAGE.replace("__KEY__", key).replace("__RATE__", str(web_rate())).replace("__VOICES__", opts))


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>voiceq test call</title>
<style>
body{font:16px system-ui;margin:0;padding:20px;max-width:520px;margin:auto;color:#111}
label{display:block;margin:10px 0 2px;font-size:13px;color:#555}
input,select{width:100%;padding:10px;font-size:16px;border:1px solid #ccc;border-radius:8px;box-sizing:border-box}
button{width:100%;padding:16px;margin-top:16px;font-size:18px;border:0;border-radius:10px;background:#111;color:#fff}
button.stop{background:#b3261e}
#log{margin-top:16px;font-size:15px;line-height:1.5;white-space:pre-wrap}
.note{font-size:13px;color:#555;margin-top:8px}
</style></head><body>
<h2>voiceq test call</h2>
<label>Customer name</label><input id="name" value="Ravi">
<label>Car they enquired about</label><input id="model" value="Creta">
<label>Dealership</label><input id="dealer" value="Sri Hyundai">
<label>Where they enquired</label><select id="src"><option value="website">Website</option><option value="walk-in">Showroom walk-in</option><option value="Instagram">Instagram</option><option value="phone">Phone call</option><option value="">Not known</option></select>
<label>Car they drive now (optional)</label><input id="cur" value="MG Comet">
<label>Language</label>
<select id="lang"><option value="hi-IN">Hindi / Hinglish</option><option value="en-IN">English</option>
<option value="te-IN">Telugu</option><option value="ta-IN">Tamil</option><option value="kn-IN">Kannada</option></select>
<label>Voice</label><select id="voice">__VOICES__</select>
<details open><summary style="margin-top:12px;font-weight:600">Test settings</summary>
<label>Audio quality</label><select id="rate"><option value="8000" selected>8 kHz (normal phone call)</option><option value="16000">16 kHz (HD phone call)</option><option value="22050">22 kHz</option><option value="24000">24 kHz (full quality)</option></select>
<label>Phone-line filter</label><select id="sound"><option value="phone">On</option><option value="clear">Off</option></select>
<label>Speed</label><select id="pace"><option value="0.9">0.90 (slow)</option><option value="0.95">0.95</option><option value="1.0">1.00</option><option value="1.05" selected>1.05 (default)</option><option value="1.1">1.10</option><option value="1.15">1.15 (fast)</option></select>
<label>Speed varies line to line</label><select id="vary"><option value="on">On</option><option value="off">Off</option></select>
<label>Fillers when slow ("जी,", "हम्म,")</label><select id="fillers"><option value="on">On</option><option value="off">Off</option></select>
<label>Soft breathing before longer lines</label><select id="breath"><option value="on">On (very subtle)</option><option value="off">Off</option></select>
<label>Mood changes voice</label><select id="emotion"><option value="on">On</option><option value="off">Off</option></select>
<label>Ignore background voices (by mic level)</label><select id="isolate"><option value="gentle" selected>On, gentle (turn down voices 14 dB+ quieter than you)</option><option value="strong">On, strong (9 dB+ quieter)</option><option value="off">Off</option></select>
<label>Extra wait before replying</label><select id="wait"><option value="0" selected>None (learned)</option><option value="0.3">At least 0.3 s</option><option value="0.6">At least 0.6 s</option><option value="1.0">At least 1.0 s</option></select>
</details>
<button id="go">Start call</button>
<div class="note">Use earphones, otherwise the bot hears itself. Reply as a real customer would: busy, interested, not interested, or ask "are you a robot?"</div>
<div id="meter" style="font:12px monospace;margin:6px 0">mic level: —</div>
<div id="levels" style="font:12px monospace;margin:6px 0;color:#555"></div>
<div id="log"></div>
<script>
const $=id=>document.getElementById(id);
let ws,ctx,stream,proc,playAt=0,sources=[],running=false;
function log(t){$("log").textContent+=t+"\n"}
function down(buf,from,to){ // average-downsample float32 -> int16 at 8 kHz
  const r=from/to,n=Math.floor(buf.length/r),out=new Int16Array(n);
  for(let i=0;i<n;i++){let s=0,c=0;for(let j=Math.floor(i*r);j<Math.floor((i+1)*r)&&j<buf.length;j++){s+=buf[j];c++}
    const v=Math.max(-1,Math.min(1,s/(c||1)));out[i]=v<0?v*32768:v*32767}
  return out}
let fx=null,usePhone=true,outRate=__RATE__;
function phoneIn(){
  if(fx)return fx;
  // Make the bot sound like it is on a phone line: 300-3400 Hz band, slight mid boost, compression. No added noise: fake static sounds artificial.
  const hp=ctx.createBiquadFilter();hp.type="highpass";hp.frequency.value=320;
  const lp=ctx.createBiquadFilter();lp.type="lowpass";lp.frequency.value=3200;lp.Q.value=0.9;
  const mid=ctx.createBiquadFilter();mid.type="peaking";mid.frequency.value=1700;mid.gain.value=4;mid.Q.value=0.8;
  const comp=ctx.createDynamicsCompressor();comp.threshold.value=-30;comp.ratio.value=6;comp.attack.value=0.003;comp.release.value=0.15;
  const g=ctx.createGain();g.gain.value=1.15;
  hp.connect(lp);lp.connect(mid);mid.connect(comp);comp.connect(g);g.connect(ctx.destination);
  fx=hp;return fx}
function play(pcm){
  const i16=new Int16Array(pcm.buffer,pcm.byteOffset,pcm.byteLength>>1);
  const b=ctx.createBuffer(1,i16.length,outRate),d=b.getChannelData(0);
  for(let i=0;i<i16.length;i++)d[i]=i16[i]/32768;
  const s=ctx.createBufferSource();s.buffer=b;s.connect(usePhone?phoneIn():ctx.destination);
  playAt=Math.max(playAt,ctx.currentTime+0.05);s.start(playAt);playAt+=b.duration;
  sources.push(s);s.onended=()=>{sources=sources.filter(x=>x!==s)}}
function clearPlayback(){sources.forEach(s=>{try{s.stop()}catch(e){}});sources=[];playAt=0}
async function start(){
  ctx=new (window.AudioContext||window.webkitAudioContext)();await ctx.resume();
  stream=await navigator.mediaDevices.getUserMedia({audio:{echoCancellation:true,noiseSuppression:true,autoGainControl:true,channelCount:1}});
  const q=new URLSearchParams({key:"__KEY__",name:$("name").value,model:$("model").value,dealer:$("dealer").value,lang:$("lang").value,src:$("src").value,cur:$("cur").value,voice:$("voice").value,sound:$("sound").value,rate:$("rate").value,pace:$("pace").value,vary:$("vary").value,fillers:$("fillers").value,emotion:$("emotion").value,breath:$("breath").value,wait:$("wait").value,isolate:$("isolate").value});usePhone=$("sound").value!=="clear";outRate=+$("rate").value;
  ws=new WebSocket((location.protocol==="https:"?"wss://":"ws://")+location.host+"/web/ws?"+q);
  ws.binaryType="arraybuffer";
  ws.onmessage=e=>{if(typeof e.data==="string"){const m=JSON.parse(e.data);if(m.event==="clear")clearPlayback();else if(m.event==="log"&&m.who==="levels"){const L=JSON.parse(m.text);$("levels").textContent=L.voice_db===null?"background filter: learning your voice... (background "+L.background_db+" dB)":"your voice "+L.voice_db+" dB · background "+L.background_db+" dB · cut below "+L.threshold_db+" dB · "+(L.active?"filtering, "+L.muted_pct+"% turned down":"not filtering yet (you are not clearly louder)")}else if(m.event==="log")log((m.who==="you"?"YOU HEARD AS: ":m.who==="bot"?"BOT: ":"")+m.text)}else play(new Uint8Array(e.data))};
  ws.onclose=()=>{log("— call ended —");stop(true)};
  ws.onopen=()=>{
    const src=ctx.createMediaStreamSource(stream);proc=ctx.createScriptProcessor(4096,1,1);
    proc.onaudioprocess=e=>{{const d=e.inputBuffer.getChannelData(0);let pk=0;for(let i=0;i<d.length;i++){const a=Math.abs(d[i]);if(a>pk)pk=a}$("meter").textContent="mic level: "+"█".repeat(Math.min(20,Math.round(pk*40)))+" "+pk.toFixed(2)}if(ws.readyState===1)ws.send(down(e.inputBuffer.getChannelData(0),ctx.sampleRate,8000).buffer)};
    src.connect(proc);proc.connect(ctx.destination);log("— connected, wait for the greeting —")};
  running=true;$("go").textContent="End call";$("go").className="stop"}
function stop(fromClose){
  if(proc)proc.disconnect();if(stream)stream.getTracks().forEach(t=>t.stop());
  if(ws&&!fromClose&&ws.readyState===1)ws.close();clearPlayback();
  running=false;$("go").textContent="Start call";$("go").className=""}
$("go").onclick=()=>running?stop(false):start().catch(e=>log("Error: "+e.message));
</script></body></html>"""


@router.websocket("/web/ws")
async def web_ws(ws: WebSocket):
    # Imported here to avoid a circular import with server.py
    from . import server as srv
    from .script import SUPPORTED_LANGS, Lead
    from .session import CallSession
    from .speech import VOICES, SarvamSTT

    q = ws.query_params
    if not _key_ok(q.get("key")):
        await ws.close(code=1008)
        return
    await ws.accept()
    lang = q.get("lang") if q.get("lang") in SUPPORTED_LANGS else srv.SETTINGS.default_language
    lead = Lead(
        lead_id="web-test",
        name=(q.get("name") or "")[:40] or None,
        dealer=(q.get("dealer") or srv.SETTINGS.default_dealer)[:60],
        model=(q.get("model") or "")[:40] or None,
        language=lang,
        enquiry_source=(q.get("src") or "")[:30] or None,
        current_car=(q.get("cur") or "")[:40] or None,
    )
    settings = srv.SETTINGS
    voice = q.get("voice")
    if voice in VOICES and settings.tts_model == "bulbul:v4-flash":  # persona ids only exist on v4-flash
        settings = dataclasses.replace(settings, tts_speaker=voice, agent_gender=VOICES[voice][1])
    settings = dataclasses.replace(settings, **_test_overrides(q, settings))
    rate = int(q.get("rate")) if q.get("rate", "").isdigit() and int(q.get("rate")) in RATES else web_rate()
    stt = SarvamSTT(settings.sarvam_api_key, settings.stt_model, settings.sample_rate)
    tts = ws.app.state.make_tts(settings)
    asyncio.create_task(tts.prewarm(lead.language, rate))
    session = CallSession(
        settings, lead, WebTransport(ws, rate), stt, tts, ws.app.state.llm, ws.app.state.sink,
        call_sid=f"web-{secrets.token_hex(4)}",
    )
    srv._ACTIVE += 1
    try:
        result = await session.run()
        log.info("web test call: %s score=%s fallback=%s", result.outcome.value, result.score, result.fallback_turns)
    finally:
        srv._ACTIVE -= 1
        await tts.close()
        try:
            await ws.close()
        except Exception:
            pass
