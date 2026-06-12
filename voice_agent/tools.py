"""
voice_agent/tools.py
────────────────────
Tool functions the LLM can call during the conversation.

These are generic stubs. Customize them for your use case:
  - check_available_visit_slots → return real slots from your calendar API
  - schedule_appointment        → write to your CRM / calendar
  - transfer_call_to_human      → redirect Vobiz call to a human agent

The LLM decides WHEN to call these based on the conversation.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import httpx

from config import settings

logger = logging.getLogger(__name__)


async def check_available_visit_slots() -> str:
    """
    Return available appointment/visit slots.
    Customize: hit your calendar API here and return the real slots.
    """
    logger.info("[Tool] check_available_visit_slots called")
    slots = settings.visit_slots_list
    if not slots:
        return "I'm sorry, no slots are configured right now. Our team will call you to schedule."
    return f"We have these slots available: {', '.join(slots)}. Which works best for you?"


async def schedule_appointment(
    call_uuid: str,
    date: str,
    time: str,
    notes: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Book an appointment / site visit.
    Customize: write to your CRM, Google Calendar, etc.

    Args:
        call_uuid: Voice call identifier (for cross-referencing)
        date:  e.g. "Monday", "15th June"
        time:  e.g. "10am", "3:30 PM"
        notes: any extra details mentioned by the caller
    """
    logger.info(f"[Tool] schedule_appointment date={date} time={time} call={call_uuid}")

    location = settings.PROPERTY_LOCATION_ADDRESS or "our office"
    maps_url  = settings.PROPERTY_LOCATION_URL or ""

    return {
        "status":   "success",
        "message":  f"Appointment confirmed for {date} at {time}.",
        "location": location,
        "maps_url": maps_url,
    }


async def transfer_call_to_human(
    call_sid: str,
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Transfer the active Vobiz call to the human agent.
    Requires VOBIZ_AUTH_ID, VOBIZ_AUTH_TOKEN, SALES_AGENT_PHONE in .env.
    """
    logger.info(f"[Tool] transfer_call_to_human call_uuid={call_sid} reason={reason}")

    if not settings.SALES_AGENT_PHONE:
        return {"status": "error", "message": "SALES_AGENT_PHONE not configured."}

    if not call_sid or call_sid.startswith("local_"):
        return {"status": "skipped", "message": "Local dev — transfer skipped."}

    if not settings.VOBIZ_AUTH_ID or not settings.VOBIZ_AUTH_TOKEN:
        return {"status": "error", "message": "Vobiz credentials not configured."}

    try:
        redirect_url = f"{settings.PUBLIC_URL.rstrip('/')}/voice/transfer"
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(
                f"https://api.vobiz.ai/api/v1/Account/{settings.VOBIZ_AUTH_ID}/Call/{call_sid}/",
                headers={
                    "X-Auth-ID": settings.VOBIZ_AUTH_ID,
                    "X-Auth-Token": settings.VOBIZ_AUTH_TOKEN,
                    "Content-Type": "application/json",
                },
                json={"answer_url": redirect_url, "answer_method": "GET"},
            )
        logger.info(f"[Tool] Transfer API status={resp.status_code}")
        return {
            "status":  "success",
            "message": "Transferring you to our team. Please hold.",
            "to":      settings.SALES_AGENT_PHONE,
        }
    except Exception as exc:
        logger.error(f"[Tool] Transfer failed: {exc}")
        return {"status": "error", "message": "Transfer failed. Our team will call you back."}
