"""Talk to the agent in a terminal: no phone, no audio, no Sarvam key needed.

  python -m voiceq.sim                    # uses Claude if ANTHROPIC_API_KEY is set, else keyword rules
  python -m voiceq.sim --no-llm           # force the keyword fallback (what runs if the LLM is down)
  python -m voiceq.sim --name Ravi --model Creta --dealer "Sri Hyundai" --lang hi-IN

You type what the customer says. Ctrl-D or an empty line ends the call.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os

from .brain import Brain
from .config import Settings
from .llm import AnthropicLLM
from .outcome import derive_outcome, score, summarize
from .script import Lead


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Ravi")
    ap.add_argument("--model", default="Creta")
    ap.add_argument("--dealer", default="Sri Hyundai")
    ap.add_argument("--lang", default="hi-IN")
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()

    s = Settings.from_env()
    llm = None if a.no_llm or not os.getenv("ANTHROPIC_API_KEY") else AnthropicLLM(s.llm_model)
    print(f"[brain: {'Claude ' + s.llm_model if llm else 'keyword rules only'}]\n")
    b = Brain(
        Lead(lead_id="sim", name=a.name, dealer=a.dealer, model=a.model, language=a.lang),
        llm,
        gender=s.agent_gender,
        max_turns=s.max_turns,
        llm_timeout_s=s.llm_timeout_s,
    )
    print("BOT :", b.open())
    while True:
        try:
            text = input("YOU : ").strip()
        except EOFError:
            break
        if not text:
            break
        t = await b.handle(text)
        print("BOT :", t.say, "" if t.used_llm else "  [rules]")
        if t.end_call:
            break
    o = derive_outcome(b.slots, customer_turns=b.customer_turns)
    print("\n--- result ---")
    print(json.dumps({"outcome": o.value, "score": score(b.slots, o), "summary": summarize(b.slots, o),
                      "slots": b.slots.as_dict(), "fallback_turns": b.fallback_turns}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
