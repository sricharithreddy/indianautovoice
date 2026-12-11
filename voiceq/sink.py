"""Where finished call results go: disk always, Autoprism webhook if configured."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path

import httpx

from .schema import CallResult

log = logging.getLogger("voiceq.sink")


class FileAndWebhookSink:
    def __init__(self, results_dir: str, webhook_url: str | None = None, token: str | None = None):
        self._dir = Path(results_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._url = webhook_url
        self._token = token

    async def publish(self, result: CallResult) -> None:
        payload = result.as_dict()
        # Disk first: if the webhook is down, nothing is lost and a replay job can resend it.
        name = f"{int(result.started_at)}_{result.call_sid or result.lead_id or 'call'}.json"
        (self._dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        if not self._url:
            return
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else {}
        async with httpx.AsyncClient(timeout=5.0) as client:
            for attempt in range(3):
                try:
                    r = await client.post(self._url, json=payload, headers=headers)
                    if r.status_code < 300:
                        return
                    log.warning("webhook %s -> HTTP %s", self._url, r.status_code)
                except httpx.HTTPError as e:
                    log.warning("webhook attempt %d failed: %s", attempt + 1, e)
                await asyncio.sleep(1.5 * (attempt + 1))
        log.error("webhook gave up for call %s; result kept on disk (%s)", result.call_sid, name)
