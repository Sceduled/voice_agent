"""
voice_handler.py
────────────────
FastAPI router: Vobiz webhooks + Pipecat WebSocket bridge + call trigger API.

HOW CALLS WORK
──────────────
Outbound (you call the lead):
  POST /api/call  →  this server calls Vobiz outbound API  →  Vobiz dials lead
  →  lead answers  →  Vobiz POSTs /voice/incoming (answer_url)
  →  we return XML with WebSocket URL
  →  Vobiz opens ws://.../voice/ws/{call_uuid}
  →  Pipecat pipeline runs

Inbound (lead calls your Vobiz number):
  Lead dials  →  Vobiz POSTs /voice/incoming
  →  same XML + WebSocket flow

In BOTH cases, set your Vobiz number's Answer URL to:
    https://your-domain.com/voice/incoming
"""
from __future__ import annotations

import asyncio
import json
import logging
import traceback
from typing import Optional

import httpx
from fastapi import APIRouter, Request, WebSocket
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from config import settings
from voice_agent.bot import run_voice_agent
from voice_agent.vobiz_audio_player import VobizAudioPlayer

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/voice", tags=["Voice Agent"])

# ── Pending call registry ──────────────────────────────────────────────────────
# Stores context for outbound calls while Vobiz is dialling.
# Key: phone number (normalised, no +)
# Value: dict with lead_name, context, call_uuid, direction
_pending_calls: dict[str, dict] = {}

# Greeting WAV tasks started at webhook time, keyed by call_uuid
_pending_greetings: dict[str, asyncio.Task] = {}


# ── Trigger API ────────────────────────────────────────────────────────────────

class CallRequest(BaseModel):
    phone: str                          # E.164 without +, e.g. "919876543210"
    lead_name: str = "there"
    context: dict = {}                  # any key-value pairs; injected into system prompt
    direction: str = "outbound"


@router.post("/api/call")
async def trigger_call(req: CallRequest, request: Request):
    """
    Trigger an outbound AI voice call.

    Example:
        POST /voice/api/call
        {
          "phone": "919876543210",
          "lead_name": "Ravi Kumar",
          "context": {"enquiry": "3BHK in Whitefield", "budget": "1.5 crore"},
          "direction": "outbound"
        }
    """
    if not settings.VOBIZ_AUTH_ID or not settings.VOBIZ_AUTH_TOKEN:
        return {"error": "VOBIZ_AUTH_ID and VOBIZ_AUTH_TOKEN must be set in .env"}

    phone = req.phone.lstrip("+")
    host = request.headers.get("host", "localhost:8000")
    protocol = "http" if ("localhost" in host or "127.0.0.1" in host) else "https"
    public_url = settings.PUBLIC_URL or f"{protocol}://{host}"

    # Store context so incoming_call webhook can look it up by phone
    _pending_calls[phone] = {
        "lead_name": req.lead_name,
        "context": req.context,
        "direction": req.direction,
    }

    # Call Vobiz outbound API
    answer_url = f"{public_url}/voice/incoming"
    hangup_url = f"{public_url}/voice/hangup/{phone}"

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"https://api.vobiz.ai/api/v1/Account/{settings.VOBIZ_AUTH_ID}/Call/Outbound/",
                headers={
                    "X-Auth-ID": settings.VOBIZ_AUTH_ID,
                    "X-Auth-Token": settings.VOBIZ_AUTH_TOKEN,
                    "Content-Type": "application/json",
                },
                json={
                    "from": settings.VOBIZ_PHONE_NUMBER,
                    "to": f"+{phone}",
                    "answer_url": answer_url,
                    "hangup_url": hangup_url,
                    "answer_method": "POST",
                },
            )
        data = resp.json()
        call_uuid = data.get("call_uuid", "") or data.get("RequestUUID", "")
        logger.info(f"[Trigger] Outbound call placed to +{phone}, call_uuid={call_uuid}")
        return {"status": "dialling", "phone": phone, "call_uuid": call_uuid}
    except Exception as exc:
        logger.error(f"[Trigger] Vobiz outbound call failed: {exc}")
        _pending_calls.pop(phone, None)
        return {"error": str(exc)}


# ── Incoming webhook ───────────────────────────────────────────────────────────

@router.post("/incoming", response_class=HTMLResponse)
async def incoming_call(request: Request):
    """
    Vobiz answer_url webhook — called on every call (inbound and outbound).
    Returns Vobiz XML telling Vobiz to open a bidirectional WebSocket stream.
    """
    form_data    = await request.form()
    call_uuid    = form_data.get("CallUUID", "")
    from_phone   = form_data.get("From", "").lstrip("+")
    to_phone     = form_data.get("To", "").lstrip("+")
    vobiz_number = settings.VOBIZ_PHONE_NUMBER.lstrip("+")

    # Outbound: Vobiz is the caller (From = our Vobiz number), To = lead
    is_outbound = (from_phone == vobiz_number)
    caller_phone = to_phone if is_outbound else from_phone
    direction = "outbound" if is_outbound else "inbound"

    logger.info(f"[Incoming] call_uuid={call_uuid} phone={caller_phone} direction={direction}")

    # Look up pending call context (set by /api/call trigger)
    call_info = _pending_calls.get(caller_phone, {})
    lead_name = call_info.get("lead_name", "there")

    # Pre-generate greeting WAV now, before Vobiz connects the WebSocket (~saves 1-2s)
    _start_greeting_task(call_uuid, lead_name, is_outbound)

    # Build WebSocket URL for Vobiz
    host = request.headers.get("host", "localhost:8000")
    proto = "ws" if ("localhost" in host or "127.0.0.1" in host) else "wss"
    ws_url = (
        f"{proto}://{host}/voice/ws/{call_uuid}"
        f"?caller={caller_phone}&direction={direction}"
    )
    ws_url_xml = ws_url.replace("&", "&amp;")
    xml = (
        "<Response>"
        '<Stream bidirectional="true" track="inbound" contentType="audio/x-mulaw;rate=8000" keepCallAlive="true">'
        f"{ws_url_xml}"
        "</Stream>"
        "</Response>"
    )
    return HTMLResponse(content=xml, media_type="application/xml")


def _start_greeting_task(call_uuid: str, lead_name: str, is_outbound: bool):
    """Fire TTS greeting synthesis in background so the WAV is ready before WebSocket connects."""
    try:
        import json as _json
        with open("client_config.json") as _f:
            _cfg = _json.load(_f)
        _tts = (
            _cfg.get("voice", {})
            .get("language_configs", {})
            .get("en-IN", {})
            .get("tts", {})
        )
        agent_name = _cfg.get("agent_name", "Alex")
        brand_name = _cfg.get("brand_name", "Our Company")
        first = lead_name.split()[0] if lead_name and lead_name != "there" else ""
        name_part = f" {first}!" if first else "!"

        if is_outbound:
            text = f"Hey{name_part} This is {agent_name} calling from {brand_name} — how are you doing today?"
        else:
            text = f"Hey{name_part} This is {agent_name} from {brand_name} — how are you doing today?"

        provider = _tts.get("provider", "").lower()
        if provider == "elevenlabs" and settings.ELEVENLABS_API_KEY:
            _pending_greetings[call_uuid] = asyncio.create_task(
                VobizAudioPlayer.generate_greeting_wav(
                    text=text, voice_id=_tts["voice_id"],
                    api_key=settings.ELEVENLABS_API_KEY,
                    model=_tts.get("model", "eleven_flash_v2_5"),
                    audio_dir="static/voice_audio", base_url=settings.PUBLIC_URL,
                )
            )
        elif provider == "sarvam" and settings.SARVAM_API_KEY:
            _pending_greetings[call_uuid] = asyncio.create_task(
                VobizAudioPlayer.generate_greeting_wav_sarvam(
                    text=text, voice_id=_tts.get("voice_id", "shubh"),
                    api_key=settings.SARVAM_API_KEY,
                    model=_tts.get("model", "bulbul:v3"),
                    language=_tts.get("language", "en-IN"),
                    audio_dir="static/voice_audio", base_url=settings.PUBLIC_URL,
                )
            )
    except Exception as exc:
        logger.warning(f"[Greeting] Pre-generation failed: {exc}")


# ── WebSocket endpoint ─────────────────────────────────────────────────────────

@router.websocket("/ws/{call_uuid}")
async def vobiz_voice_websocket(
    websocket: WebSocket,
    call_uuid: str,
    caller: str = "",
    direction: str = "inbound",
    lang: str = "en-IN",
):
    """Vobiz streams μ-law audio here. We forward it into the Pipecat pipeline."""
    await websocket.accept()
    logger.info(f"[WS] Connected call_uuid={call_uuid} caller={caller}")

    # Extract stream_sid from Vobiz 'start' event (needed by TwilioFrameSerializer)
    stream_sid = call_uuid
    try:
        for _ in range(5):
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=3.0)
            msg = json.loads(raw)
            event = msg.get("event", "")
            if event == "start":
                start_data = msg.get("start") or {}
                stream_sid = start_data.get("streamId") or start_data.get("streamSid") or call_uuid
                logger.info(f"[WS] stream_sid={stream_sid}")
                break
            elif event == "media":
                break
    except asyncio.TimeoutError:
        logger.warning("[WS] No start event within timeout")
    except Exception as exc:
        logger.warning(f"[WS] start event error: {exc}")

    # Retrieve call context stored by /api/call trigger
    caller_phone = caller.lstrip("+")
    call_info = _pending_calls.pop(caller_phone, {})
    lead_name  = call_info.get("lead_name", "there")
    context    = call_info.get("context", {})

    pre_greeting = _pending_greetings.pop(call_uuid, None)

    try:
        await run_voice_agent(
            websocket_client_ws=websocket,
            call_uuid=call_uuid,
            caller_phone=caller_phone,
            stream_sid=stream_sid,
            call_direction=direction,
            lang=lang,
            lead_name=lead_name,
            call_context=context,
            pre_greeting_task=pre_greeting,
        )
    except Exception as exc:
        logger.error(f"[WS] Pipeline error: {exc}\n{traceback.format_exc()}")
    finally:
        logger.info(f"[WS] Closed call_uuid={call_uuid}")


# ── Hangup webhook ─────────────────────────────────────────────────────────────

@router.post("/hangup/{phone}")
async def call_hangup_webhook(phone: str):
    """Vobiz hangup_url — called when outbound call gets no answer or busy."""
    _pending_calls.pop(phone.lstrip("+"), None)
    logger.info(f"[Hangup] No answer for {phone}")
    return {"status": "ok"}


# ── Call transfer XML endpoint ─────────────────────────────────────────────────

@router.get("/transfer", response_class=HTMLResponse)
async def call_transfer():
    """Returns Vobiz XML to dial the human sales agent."""
    agent_phone = settings.SALES_AGENT_PHONE
    if not agent_phone:
        return HTMLResponse("<Response><Speak>Transfer is not configured.</Speak></Response>",
                            media_type="application/xml")
    xml = f"<Response><Dial callerId='{settings.VOBIZ_PHONE_NUMBER}'>{agent_phone}</Dial></Response>"
    return HTMLResponse(content=xml, media_type="application/xml")
