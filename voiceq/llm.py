"""The one LLM call per customer turn."""
from __future__ import annotations

from typing import Any, Protocol

from .script import RESPOND_TOOL


class LLM(Protocol):
    async def respond(self, system: str, history: list[dict[str, str]]) -> dict[str, Any]: ...


class AnthropicLLM:
    """Forced tool call, so the reply is always structured JSON, never prose to parse."""

    def __init__(self, model: str, max_tokens: int = 350):
        from anthropic import AsyncAnthropic  # imported lazily: tests and sim run without it

        self._client = AsyncAnthropic()
        self._model = model
        self._max_tokens = max_tokens

    async def respond(self, system: str, history: list[dict[str, str]]) -> dict[str, Any]:
        msg = await self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system,
            messages=history,
            tools=[RESPOND_TOOL],
            tool_choice={"type": "tool", "name": "respond"},
        )
        for block in msg.content:
            if block.type == "tool_use" and block.name == "respond":
                return dict(block.input)
        raise RuntimeError("LLM returned no respond tool call")
