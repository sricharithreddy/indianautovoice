# voiceq: a lead-qualifying voice agent for Autoprism

One question matters: **is this lead interested in buying a car, and how soon?** The agent phones the lead
(Hindi / Hinglish / English, other Indian languages if the customer switches), asks 2-4 short questions, and
sends Autoprism one structured result.

```
Exotel call ──8 kHz PCM──▶ Sarvam Saaras (STT) ──text──▶ Claude Haiku (1 call/turn) ──text──▶ Sarvam Bulbul (TTS) ──▶ Exotel
                                                              │ fails or >4 s?
                                                              ▼
                                                     keyword rules (rules.py)
Result ──▶ ./results/*.json  +  POST AUTOPRISM_WEBHOOK_URL
```

## Design decisions

| Decision | Why |
|---|---|
| **The LLM fills slots; code decides the outcome** (`outcome.py`) | Same slots always give the same outcome and score, whoever filled them. Easy to audit, easy to tune. |
| **Keyword fallback inside the call** (`rules.py`) | If the LLM times out (4 s) or errors, the call continues on a scripted question flow. Two failures in a row and the LLM is skipped for the rest of the call. Matches your requirement that scoring must work with no AI response. |
| **`no_ai_response` outcome** | If our side breaks before learning anything, the result says so; Autoprism then uses its own call-log and CRM-action scoring. Salespeople are never asked to review AI calls. |
| **Fixed lines are cached as audio** (`CachedTTS`) | Goodbyes and re-prompts are synthesised once, then replayed for free. |
| **One LLM call per customer turn, short prompt, forced tool call** | Structured output, no parsing, about 600 input tokens per turn. |
| **Barge-in** | Sarvam's VAD `START_SPEECH` while the bot talks cancels playback and sends Exotel a `clear`. |
| **It says it is an AI and that the call is recorded** | In the greeting, and if asked. The prompt forbids claiming to be human. |

## What it extracts

`wants_car` (yes/no/unsure) · `timeline_days` · `model` · `test_drive` / `visit_when` · `payment_mode` ·
`exchange` · `budget_lakh` · `payment_amount` + `payment_kind` (partial/full, only if the customer says a number) ·
`callback_when` · `not_interested_reason` · flags `dnd`, `wrong_number`, `busy`.

Outcomes: `interested_hot` · `interested_warm` · `interested_later` · `not_interested` · `callback` ·
`wrong_number` · `no_response` · `unclear` · `no_ai_response`, plus a 0-100 `score` and a one-line English `summary`.

## Try it now (no phone, no audio, no Sarvam key)

```bash
pip install -r requirements.txt
python -m voiceq.sim --no-llm                      # keyword rules only: type the customer's replies
ANTHROPIC_API_KEY=... python -m voiceq.sim         # same, with Claude driving
pytest                                             # 62 tests
```

## Go live

1. `export SARVAM_API_KEY=... ANTHROPIC_API_KEY=...` (see `.env.example` for everything else).
2. `uvicorn voiceq.server:app --host 0.0.0.0 --port 8000` behind HTTPS/WSS. Host it in Mumbai, near Sarvam and Exotel, to keep latency down.
3. In Exotel, put a **Voicebot applet** in the call flow pointing at `wss://<host>/exotel/ws?sample-rate=8000` and pass the lead id as a custom parameter named `lead`.
4. Optional: set `EXOTEL_WS_USER` / `EXOTEL_WS_PASS` to the API key/token Exotel sends as Basic auth on the socket.
5. Autoprism side, two small endpoints (proposed contract, adjust freely):
   - `GET {AUTOPRISM_LEAD_URL}` with `{lead_id}` returns `{"name","dealer","model","language"}`.
   - `POST {AUTOPRISM_WEBHOOK_URL}` receives the result JSON (`Authorization: Bearer AUTOPRISM_WEBHOOK_TOKEN`), 3 retries; the file in `./results/` is always written first.

## Cost per call (Sarvam list prices, my estimate)

| Call | Bot speech | TTS | STT | LLM |
|---|---|---|---|---|
| Interested, 4 turns | ~360 chars | ~Rs 1.1 | ~Rs 0.25 | a few paise on Haiku |
| Not interested, 2 turns | ~250 chars | ~Rs 0.7 | ~Rs 0.15 | a few paise |

Each result carries its own `usage.est_cost_inr`. `bulbul:v4-flash` is cheaper per character but uses persona-style
speaker ids: set `VOICEQ_TTS_MODEL` and `VOICEQ_TTS_SPEAKER` together and listen before switching.

## What has and has not been verified

Verified here: the decision logic, fallback, barge-in, hang-up, crash and webhook paths (62 tests with fake audio),
the Exotel message handling against its documented format, and that every argument passed to the Sarvam SDK matches
its real signatures. A simulated call through the actual server code degrades to `no_ai_response` cleanly.

**Not verified: any real audio.** This sandbox has no route to Sarvam, Exotel or a phone. These need a first live test call:
- Does Bulbul `linear16` at 8 kHz arrive as raw PCM or inside a WAV header (code handles both)?
- Exotel specifics: the custom-parameter name, whether `clear` flushes playback on your account, 8 kHz vs 16 kHz.
- How the Hindi script reads aloud, and turn-taking delay on real telephony.
- Keyword rules are tuned on Hinglish I wrote myself. Replay 50 real recorded calls through `rules.py` before trusting it as a fallback.

## Known limits

- No voicemail / IVR detection yet: a machine that answers is treated as a very quiet customer.
- Outbound dialling and DND/TRAI scrubbing are not here; call only leads who enquired, through your existing dialler.
- Cached audio is keyed by model, voice, rate, language and text. Change any of them and it re-synthesises.
