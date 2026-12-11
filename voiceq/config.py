from __future__ import annotations

import os
from dataclasses import dataclass


def _opt(name: str) -> str | None:
    v = os.getenv(name, "").strip()
    return v or None


@dataclass(frozen=True)
class Settings:
    # --- credentials -------------------------------------------------------
    sarvam_api_key: str | None = None
    # The Anthropic SDK reads ANTHROPIC_API_KEY itself; we only check presence.
    anthropic_key_present: bool = False

    # --- models ------------------------------------------------------------
    llm_model: str = "claude-haiku-5-5"
    llm_timeout_s: float = 8.0  # past this, the rule-based fallback answers
    stt_model: str = "saaras:v4"
    tts_model: str = "bulbul:v4-flash"
    tts_speaker: str = "aparna_hi_customer"  # v4-flash persona id (v3 names like "priya" fail on v4-flash)
    breath: bool = True  # a very soft in-breath before some longer lines
    emotion_on: bool = True  # let the customer's mood change the voice's pace/pitch
    tts_pace_jitter: float = 0.03  # vary each line's speed by up to ±3%, like a person
    tts_pace: float = 1.05  # 1.0 = default; Sarvam: start at 1.0 for conversation, intelligibility drops above ~1.15
    agent_named: bool = True  # introduce the AI assistant by its voice's name ("Aparna, ... की AI assistant")
    agent_gender: str = "f"  # drives Hindi verb forms in the script ("rahi"/"raha")

    # --- call behaviour ----------------------------------------------------
    default_language: str = "hi-IN"
    sample_rate: int = 8000  # Exotel default: 16-bit PCM, 8 kHz, mono
    primary_gate: bool = False  # mute speech far quieter than the caller (TV, people nearby)
    gate_margin_db: float = 12.0  # voices more than this far below the caller's are turned down; lower = stricter
    filler_after_s: float = 0.8  # if the line is not ready after this, say a short 'जी,' / 'हम्म,' first; 0 = off
    filler_chance: float = 0.75  # not every slow turn, so there is no fixed pattern
    preemptive: bool = True  # start Claude on what they said so far, while waiting to see if they go on
    endpoint_start_s: float = 0.5  # first guess at this caller's mid-sentence pause
    endpoint_min_s: float = 0.25  # wait after a short answer like "हाँ"
    endpoint_max_s: float = 1.5  # never wait longer than this after a transcript
    endpoint_alpha: float = 0.7  # how much weight the running average keeps (higher = slower to learn)
    stream_reply: bool = True  # start speaking Claude's line before the rest of its answer arrives
    wait_for_hello_s: float = 2.5  # wait this long for the customer's "hello" before greeting; 0 = greet at once
    max_turns: int = 14  # customer turns before we wrap up politely
    silence_timeout_s: float = 9.0
    max_call_s: int = 300  # hard cap: a sales call runs ~3-4 min
    # What may interrupt the bot while it speaks:
    #   "transcript": only recognised words (ignores traffic, fans, coughs). Default.
    #   "vad": any detected sound (fastest cut-off, but noisy rooms keep cutting the bot off)
    #   "off": never; the bot always finishes its sentence
    barge_in: str = "transcript"
    default_dealer: str = "Autoprism dealership"

    # --- Autoprism integration --------------------------------------------
    # POST the finished CallResult here. If unset, results only go to disk.
    webhook_url: str | None = None
    webhook_token: str | None = None
    # GET returns lead JSON, e.g. https://api.example.in/ai-calls/leads/{lead_id}
    lead_url_template: str | None = None

    # --- storage -----------------------------------------------------------
    results_dir: str = "./results"
    cache_dir: str = "./audio_cache"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            sarvam_api_key=_opt("SARVAM_API_KEY"),
            anthropic_key_present=bool(_opt("ANTHROPIC_API_KEY")),
            llm_model=os.getenv("VOICEQ_LLM_MODEL", cls.llm_model),
            llm_timeout_s=float(os.getenv("VOICEQ_LLM_TIMEOUT_S", cls.llm_timeout_s)),
            stt_model=os.getenv("VOICEQ_STT_MODEL", cls.stt_model),
            tts_model=os.getenv("VOICEQ_TTS_MODEL", cls.tts_model),
            tts_speaker=os.getenv("VOICEQ_TTS_SPEAKER", cls.tts_speaker),
            primary_gate=os.getenv("VOICEQ_PRIMARY_GATE", "off").lower() in ("on", "1", "true"),
            gate_margin_db=float(os.getenv("VOICEQ_GATE_MARGIN_DB", cls.gate_margin_db)),
            breath=os.getenv("VOICEQ_BREATH", "on").lower() not in ("off", "0", "false"),
            emotion_on=os.getenv("VOICEQ_EMOTION", "on").lower() not in ("off", "0", "false"),
            tts_pace_jitter=float(os.getenv("VOICEQ_TTS_PACE_JITTER", cls.tts_pace_jitter)),
            tts_pace=float(os.getenv("VOICEQ_TTS_PACE", cls.tts_pace)),
            agent_named=os.getenv("VOICEQ_AGENT_NAMED", "on").lower() not in ("off", "0", "false"),
            agent_gender=os.getenv("VOICEQ_AGENT_GENDER", cls.agent_gender),
            default_language=os.getenv("VOICEQ_DEFAULT_LANGUAGE", cls.default_language),
            sample_rate=int(os.getenv("VOICEQ_SAMPLE_RATE", cls.sample_rate)),
            filler_after_s=float(os.getenv("VOICEQ_FILLER_AFTER_S", cls.filler_after_s)),
            filler_chance=float(os.getenv("VOICEQ_FILLER_CHANCE", cls.filler_chance)),
            preemptive=os.getenv("VOICEQ_PREEMPTIVE", "on").lower() not in ("off", "0", "false"),
            endpoint_start_s=float(os.getenv("VOICEQ_ENDPOINT_START_S", cls.endpoint_start_s)),
            endpoint_min_s=float(os.getenv("VOICEQ_ENDPOINT_MIN_S", cls.endpoint_min_s)),
            endpoint_max_s=float(os.getenv("VOICEQ_ENDPOINT_MAX_S", cls.endpoint_max_s)),
            endpoint_alpha=float(os.getenv("VOICEQ_ENDPOINT_ALPHA", cls.endpoint_alpha)),
            stream_reply=os.getenv("VOICEQ_STREAM_REPLY", "on").lower() not in ("off", "0", "false"),
            wait_for_hello_s=float(os.getenv("VOICEQ_WAIT_FOR_HELLO_S", cls.wait_for_hello_s)),
            max_turns=int(os.getenv("VOICEQ_MAX_TURNS", cls.max_turns)),
            silence_timeout_s=float(os.getenv("VOICEQ_SILENCE_TIMEOUT_S", cls.silence_timeout_s)),
            max_call_s=int(os.getenv("VOICEQ_MAX_CALL_S", cls.max_call_s)),
            barge_in=os.getenv("VOICEQ_BARGE_IN", cls.barge_in).lower(),
            default_dealer=os.getenv("VOICEQ_DEFAULT_DEALER", cls.default_dealer),
            webhook_url=_opt("AUTOPRISM_WEBHOOK_URL"),
            webhook_token=_opt("AUTOPRISM_WEBHOOK_TOKEN"),
            lead_url_template=_opt("AUTOPRISM_LEAD_URL"),
            results_dir=os.getenv("VOICEQ_RESULTS_DIR", cls.results_dir),
            cache_dir=os.getenv("VOICEQ_CACHE_DIR", cls.cache_dir),
        )
