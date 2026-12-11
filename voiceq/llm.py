"""The one LLM call per customer turn."""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Protocol

from .script import RESPOND_TOOL

OnSay = Callable[[dict[str, str]], None]


class LLM(Protocol):
    async def respond(self, system: str, history: list[dict[str, str]], on_say: OnSay | None = None) -> dict[str, Any]: ...


_SAY = re.compile(r'"say"\s*:\s*"')


def early_fields(partial: str) -> dict[str, str] | None:
    """From the half-written tool JSON, return {say, emotion, lang} once `say` is complete, else None."""
    m = _SAY.search(partial)
    if not m:
        return None
    i, esc = m.end(), False
    while i < len(partial):
        c = partial[i]
        if esc:
            esc = False
        elif c == "\\":
            esc = True
        elif c == '"':
            try:
                say = json.loads('"' + partial[m.end() : i] + '"')
            except ValueError:
                return None
            out = {"say": say}
            for key in ("emotion", "lang"):
                km = re.search(r'"%s"\s*:\s*"([^"\\]*)"' % key, partial[: m.start()])
                if km:
                    out[key] = km.group(1)
            return out
        i += 1
    return None


class AnthropicLLM:
    """Forced tool call, so the reply is always structured JSON, never prose to parse.

    With on_say, the call is streamed and on_say fires as soon as the spoken line is complete, so the voice
    can start while the model is still writing the extracted facts."""

    def __init__(self, model: str, max_tokens: int = 350):
        from anthropic import AsyncAnthropic  # imported lazily: tests and sim run without it

        self._client = AsyncAnthropic()
        self._model = model
        self._max_tokens = max_tokens

    async def respond(self, system: str, history: list[dict[str, str]], on_say: OnSay | None = None) -> dict[str, Any]:
        kw = dict(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system,
            messages=history,
            tools=[RESPOND_TOOL],
            tool_choice={"type": "tool", "name": "respond"},
        )
        if on_say is None:
            msg = await self._client.messages.create(**kw)
        else:
            buf, fired = "", False
            async with self._client.messages.stream(**kw) as stream:
                async for ev in stream:
                    if fired or ev.type != "content_block_delta":
                        continue
                    if getattr(ev.delta, "type", "") == "input_json_delta":
                        buf += ev.delta.partial_json
                        early = early_fields(buf)
                        if early and early["say"].strip():
                            fired = True
                            on_say(early)
                msg = await stream.get_final_message()
        for block in msg.content:
            if block.type == "tool_use" and block.name == "respond":
                return dict(block.input)
        raise RuntimeError("LLM returned no respond tool call")
