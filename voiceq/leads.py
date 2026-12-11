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
        # Optional context that makes the call sound informed. Short strings only; anything odd is ignored.
        for key in ("variant", "enquiry_source", "enquiry_when", "current_car"):
            v = d.get(key)
            if isinstance(v, str) and v.strip():
                setattr(lead, key, v.strip()[:60])
        hist = d.get("previous_calls") or d.get("history")
        if isinstance(hist, list):
            lead.history = [str(h)[:200] for h in hist if str(h).strip()][-3:]
        facts = d.get("dealer_facts")
        if isinstance(facts, dict):
            lead.dealer_facts = {k: str(v)[:200] for k, v in facts.items() if isinstance(k, str) and v}
    except Exception as e:
        log.warning("lead lookup failed for %s: %s", lead_id, e)
    return lead
