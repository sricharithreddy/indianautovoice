"""Fetch lead context (name, dealer, enquired model, language) for a call."""
from __future__ import annotations

import logging

import httpx

from .config import Settings
from .script import SUPPORTED_LANGS, Lead

log = logging.getLogger("voiceq.leads")


async def load_lead(settings: Settings, lead_id: str | None) -> Lead:
    """Never raises: a call with no lead context still runs, with generic wording."""
    lead = Lead(lead_id=lead_id, dealer=settings.default_dealer, language=settings.default_language)
    if not (lead_id and settings.lead_url_template):
        return lead
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            r = await client.get(settings.lead_url_template.format(lead_id=lead_id))
            r.raise_for_status()
            d = r.json()
        lead.name = (d.get("name") or "").strip().split(" ")[0] or None  # first name only: sounds natural
        lead.dealer = d.get("dealer") or lead.dealer
        lead.model = d.get("model") or d.get("model_enquired")
        lang = d.get("language")
        if lang in SUPPORTED_LANGS:
            lead.language = lang
    except Exception as e:
        log.warning("lead lookup failed for %s: %s", lead_id, e)
    return lead
