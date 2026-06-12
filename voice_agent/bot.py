"""
voice_agent/bot.py
──────────────────
Pipecat pipeline runner. Self-contained — no CRM or project-specific imports.

Pipeline:
  transport.input()
    → Deepgram STT
    → STTDebugLogger
    → NoVADTrigger  (no VAD hardware needed)
    → LLMUserContextAggregator
    → ContextTrimmer
    → Groq LLM  (with tools)
    → TranscriptCapture
    → SarvamTTS / ElevenLabsTTS / etc.
    → LLMAssistantContextAggregator
    → VobizAudioPlayer
    → transport.output()
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional

from pipecat.frames.frames import (
    AudioRawFrame,
    Frame,
    LLMFullResponseEndFrame,
    StartInterruptionFrame,
    TextFrame,
    TranscriptionFrame,
    InterimTranscriptionFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.llm_response import (
    LLMAssistantContextAggregator,
    LLMUserContextAggregator,
)
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.twilio import TwilioFrameSerializer
from pipecat.transports.network.fastapi_websocket import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.utils.audio import pcm_to_ulaw

from config import settings
from db.session import AsyncSessionFactory
from db.models import CallLog
from voice_agent.provider_factory import (
    create_llm_service,
    create_stt_service,
    create_tts_service,
    load_voice_config,
)
from voice_agent.tools import (
    check_available_visit_slots,
    schedule_appointment,
    transfer_call_to_human,
)
from voice_agent.vobiz_audio_player import VobizAudioPlayer

logger = logging.getLogger(__name__)


# ── Shared state ───────────────────────────────────────────────────────────────

class BotSpeakingState:
    """Tracks when the bot is playing audio so echo transcripts get suppressed."""
    def __init__(self):
        self.speaking_until: float = 0.0

    @property
    def is_speaking(self) -> bool:
        return time.monotonic() < self.speaking_until


# ── Vobiz frame serializer ─────────────────────────────────────────────────────

class VobizFrameSerializer(TwilioFrameSerializer):
    """Plivo/Vobiz-compatible Twilio serializer with outbound echo filtering."""

    def __init__(self, stream_sid: str, params=None):
        super().__init__(stream_sid=stream_sid, **({"params": params} if params else {}))
        self._sent = 0
        self._received = 0

    def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, AudioRawFrame):
            data = pcm_to_ulaw(frame.audio, frame.sample_rate, 8000)
            payload = base64.b64encode(data).decode("utf-8")
            self._sent += 1
            if self._sent == 1:
                logger.info("[VobizSerializer] First audio frame sent")
            return json.dumps({
                "event": "media",
                "streamSid": self._stream_sid,
                "media": {"payload": payload},
            })
        if isinstance(frame, StartInterruptionFrame):
            return json.dumps({"event": "clear", "streamSid": self._stream_sid})
        return None

    def deserialize(self, data: str | bytes):
        try:
            msg = json.loads(data if isinstance(data, str) else data.decode())
            if msg.get("event") == "media":
                track = (msg.get("media") or {}).get("track", "inbound")
                if track == "outbound":
                    return None   # discard echo
        except Exception:
            pass
        self._received += 1
        if self._received == 1:
            logger.info("[VobizSerializer] First inbound audio frame received")
        return super().deserialize(data)


# ── API keys helper ────────────────────────────────────────────────────────────

def _get_api_keys() -> Dict[str, str]:
    return {
        "GROQ_API_KEY":        settings.GROQ_API_KEY,
        "DEEPGRAM_API_KEY":    settings.DEEPGRAM_API_KEY,
        "ELEVENLABS_API_KEY":  settings.ELEVENLABS_API_KEY,
        "CARTESIA_API_KEY":    settings.CARTESIA_API_KEY,
        "AZURE_SPEECH_KEY":    settings.AZURE_SPEECH_KEY,
        "AZURE_SPEECH_REGION": settings.AZURE_SPEECH_REGION,
        "SARVAM_API_KEY":      settings.SARVAM_API_KEY,
    }


# ── System prompt builder ──────────────────────────────────────────────────────

def _build_system_prompt(
    lead_name: str,
    agent_name: str,
    brand_name: str,
    call_context: Dict[str, Any],
    call_direction: str,
    client_config: dict,
) -> str:
    """
    Build the system prompt.
    If client_config has a top-level "system_prompt" key, that is used as-is
    (with {lead_name}, {agent_name}, {brand_name} substituted).
    Otherwise falls back to the generic template below — customise it in
    client_config.json under "voice.agent_instructions".
    """

    # Custom prompt override from client_config.json
    custom = client_config.get("system_prompt", "").strip()
    if custom:
        ctx_lines = "\n".join(f"  - {k}: {v}" for k, v in call_context.items()) or "  None"
        return custom.format(
            lead_name=lead_name,
            agent_name=agent_name,
            brand_name=brand_name,
            context=ctx_lines,
        )

    # Agent instructions block from client_config.json
    agent_instructions = client_config.get("voice", {}).get("agent_instructions", "")

    # Context block (whatever was passed in the /api/call trigger)
    ctx_lines = "\n".join(f"  - {k}: {v}" for k, v in call_context.items()) or "  None"

    # Inventory / catalog items
    inventory = client_config.get("inventory", [])
    inventory_text = "\n".join(
        "  - " + (item if isinstance(item, str) else json.dumps(item))
        for item in inventory
    ) or "  (not configured)"

    base = f"""You are {agent_name}, a warm and confident sales executive at {brand_name}. You are on a live phone call with {lead_name}.

You are a real person. You talk like one. Casual, friendly, natural — not scripted. You ask one thing at a time, listen, and respond to what they actually said.

How you speak: 1–2 short, natural sentences per reply — no more. Warm, casual, like a real conversation on the phone. Use contractions. No lists, no bullet points. React to what they said, then ask one thing.

## What you know about this caller
{ctx_lines}

## Your product / service
{inventory_text}

## Opening flow
The greeting was already sent before your first turn. What the caller says first determines your reply:
- They say how they're doing ("good", "fine", "not bad"): React warmly then ask "Do you have two minutes?"
- They say "hello" / "yes" / "hi": Skip small talk, say ONLY "So just wanted to quickly touch base — do you have two minutes?"
- They ask "who is this?": "I'm {agent_name} from {brand_name}'s team. Do you have two minutes?"
- They say no to "two minutes": "No worries, when would work better?"

## Tools
- check_available_visit_slots → ALWAYS say something first ("Let me just check that!") THEN call the tool
- schedule_appointment → confirm date + time before calling
- transfer_call_to_human → if angry or insists on speaking to a person

CRITICAL: Before calling ANY tool, speak a brief acknowledgment first. The call goes silent while the tool runs.

## Hard rules
- Never re-introduce yourself
- Never hard sell or pressure
- Never say you are an AI or bot — if asked: "I'm {agent_name} from the {brand_name} team."
- Never ask two questions in one turn
- NEVER answer on behalf of the caller — if they say "yeah", "sure", "okay", "hmm" to a direct question, ask "Sorry, just to confirm — was that a yes?"
- NEVER invent or assume information they didn't say. Don't use "you mentioned", "you said", "since you're looking at" unless they literally said it.
"""

    if agent_instructions:
        base += f"\n## Additional instructions\n{agent_instructions}\n"

    if call_direction == "outbound":
        base += f"""
## This is an OUTBOUND call — you called them
- If they don't remember enquiring: remind them gently
- If they say "I didn't enquire": apologise and end the call
- If they say "I'm busy": "No worries, I'll send details on WhatsApp!" and end warmly
"""

    return base


# ── Post-call summary ──────────────────────────────────────────────────────────

async def _generate_call_summary(transcript: List[Dict], lead_name: str):
    """Generate a short summary + outcome label using Groq."""
    if not transcript or not settings.GROQ_API_KEY:
        return "No summary.", "partial"

    readable = "\n".join(f"{t['role'].upper()}: {t['text']}" for t in transcript)
    try:
        from groq import AsyncGroq
        client = AsyncGroq(api_key=settings.GROQ_API_KEY)
        response = await client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Summarize this sales call in 2-3 sentences. "
                        "Then on a new line write OUTCOME: followed by exactly one of: "
                        "qualified, visit_scheduled, partial, transferred, no_answer, error"
                    ),
                },
                {"role": "user", "content": f"Caller: {lead_name}\n\n{readable}"},
            ],
            max_tokens=200,
            temperature=0.3,
        )
        raw = response.choices[0].message.content or ""
        lines = raw.strip().split("\n")
        summary = "\n".join(l for l in lines if not l.startswith("OUTCOME:")).strip()
        outcome_line = next((l for l in lines if l.startswith("OUTCOME:")), "")
        outcome = outcome_line.replace("OUTCOME:", "").strip().lower() or "partial"
        return summary, outcome
    except Exception as exc:
        logger.error(f"[Summary] Failed: {exc}")
        return "Summary unavailable.", "partial"


# ── Main pipeline runner ───────────────────────────────────────────────────────

async def run_voice_agent(
    websocket_client_ws,
    call_uuid: str = "",
    caller_phone: str = "",
    stream_sid: str = "",
    call_direction: str = "inbound",
    lang: str = "en-IN",
    lead_name: str = "there",
    call_context: Optional[Dict[str, Any]] = None,
    pre_greeting_task=None,
):
    """
    Run the full Pipecat pipeline for a single voice call.
    No CRM/Lead DB dependency — lead_name and call_context are passed directly.
    """
    call_context = call_context or {}
    logger.info(f"[Bot] Starting pipeline call_uuid={call_uuid} phone={caller_phone} direction={call_direction}")

    # Load config
    voice_cfg = load_voice_config("client_config.json", language=lang)
    api_keys  = _get_api_keys()

    stt_cfg   = voice_cfg.get("stt", {})
    llm_cfg   = voice_cfg.get("llm", {})
    tts_cfg   = voice_cfg.get("tts", {})
    behaviour = voice_cfg.get("behaviour", {})
    agent_name  = voice_cfg.get("_agent_name", "Alex")
    brand_name  = voice_cfg.get("_brand_name", "Our Company")

    allow_interruptions = behaviour.get("allow_interruptions", True)

    # Load full client config for system prompt builder
    try:
        with open("client_config.json") as f:
            full_cfg = json.load(f)
    except Exception:
        full_cfg = {}

    # ── Transcript accumulator ────────────────────────────────────────────────
    transcript: List[Dict] = []

    def add_to_transcript(role: str, text: str) -> None:
        transcript.append({"role": role, "text": text, "ts": time.time()})

    # ── Build greeting ────────────────────────────────────────────────────────
    first = lead_name.split()[0] if lead_name and lead_name != "there" else ""
    name_part = f" {first}!" if first else "!"

    if call_direction == "outbound":
        greeting = f"Hey{name_part} This is {agent_name} calling from {brand_name} — how are you doing today?"
    else:
        greeting = f"Hey{name_part} This is {agent_name} from {brand_name} — how are you doing today?"

    add_to_transcript("assistant", greeting)

    # ── Speaking state ────────────────────────────────────────────────────────
    speaking_state = BotSpeakingState()

    # ── Greeting WAV task ─────────────────────────────────────────────────────
    _tts_provider = tts_cfg.get("provider", "elevenlabs").lower()
    if pre_greeting_task is not None:
        greeting_task = pre_greeting_task
    elif _tts_provider == "elevenlabs" and api_keys.get("ELEVENLABS_API_KEY"):
        greeting_task = asyncio.create_task(
            VobizAudioPlayer.generate_greeting_wav(
                text=greeting, voice_id=tts_cfg.get("voice_id", ""),
                api_key=api_keys["ELEVENLABS_API_KEY"],
                model=tts_cfg.get("model", "eleven_turbo_v2_5"),
                audio_dir="static/voice_audio", base_url=settings.PUBLIC_URL,
            )
        )
    elif _tts_provider == "sarvam" and api_keys.get("SARVAM_API_KEY"):
        greeting_task = asyncio.create_task(
            VobizAudioPlayer.generate_greeting_wav_sarvam(
                text=greeting, voice_id=tts_cfg.get("voice_id", "shubh"),
                api_key=api_keys["SARVAM_API_KEY"],
                model=tts_cfg.get("model", "bulbul:v3"),
                language=tts_cfg.get("language", "en-IN"),
                audio_dir="static/voice_audio", base_url=settings.PUBLIC_URL,
            )
        )
    else:
        greeting_task = None

    # ── Build system prompt ───────────────────────────────────────────────────
    system_prompt = _build_system_prompt(
        lead_name=lead_name,
        agent_name=agent_name,
        brand_name=brand_name,
        call_context=call_context,
        call_direction=call_direction,
        client_config=full_cfg,
    )

    context = OpenAILLMContext(messages=[
        {"role": "system", "content": system_prompt},
        {"role": "assistant", "content": greeting},
    ])

    # ── Create call log row ───────────────────────────────────────────────────
    _effective_uuid = call_uuid or f"local_{uuid.uuid4().hex[:8]}"

    async def _create_call_log():
        try:
            async with AsyncSessionFactory() as db:
                log = CallLog(
                    call_uuid=_effective_uuid,
                    phone=caller_phone,
                    lead_name=lead_name,
                    context=call_context,
                    direction=call_direction,
                    stt_provider=stt_cfg.get("provider", ""),
                    tts_provider=tts_cfg.get("provider", ""),
                    llm_model=llm_cfg.get("model", ""),
                )
                db.add(log)
                await db.commit()
        except Exception as exc:
            logger.error(f"[Bot] Failed to create call log: {exc}")

    asyncio.create_task(_create_call_log())
    await asyncio.sleep(0)   # yield so greeting HTTP request fires immediately

    # ── Services ──────────────────────────────────────────────────────────────
    stt = create_stt_service(stt_cfg, api_keys)
    llm = create_llm_service(llm_cfg, api_keys)
    tts = create_tts_service(tts_cfg, api_keys)

    # ── Tools ─────────────────────────────────────────────────────────────────
    llm.register_function("check_available_visit_slots",
                          lambda **kw: check_available_visit_slots(**kw))
    llm.register_function("schedule_appointment",
                          lambda **kw: schedule_appointment(call_uuid=_effective_uuid, **kw))
    llm.register_function("transfer_call_to_human",
                          lambda **kw: transfer_call_to_human(call_sid=call_uuid, **kw))

    # ── Transport ─────────────────────────────────────────────────────────────
    transport = FastAPIWebsocketTransport(
        websocket=websocket_client_ws,
        params=FastAPIWebsocketParams(
            audio_out_enabled=True,
            audio_in_enabled=True,
            add_wav_header=False,
            serializer=VobizFrameSerializer(stream_sid=stream_sid),
        ),
    )

    # ── Context aggregators ───────────────────────────────────────────────────
    user_context      = LLMUserContextAggregator(context)
    assistant_context = LLMAssistantContextAggregator(context)

    # ── Inline processors ─────────────────────────────────────────────────────

    class STTDebugLogger(FrameProcessor):
        async def process_frame(self, frame, direction: FrameDirection):
            await super().process_frame(frame, direction)
            if isinstance(frame, TranscriptionFrame):
                logger.info(f"[STT] FINAL: '{frame.text}'")
            elif isinstance(frame, InterimTranscriptionFrame):
                logger.debug(f"[STT] interim: '{frame.text}'")
            await self.push_frame(frame, direction)

    class NoVADTrigger(FrameProcessor):
        """Wraps every final transcript in Start/Stop speaking frames for LLMUserContextAggregator."""
        def __init__(self):
            super().__init__()
            self._last_user_ts: float = 0.0

        async def process_frame(self, frame, direction: FrameDirection):
            await super().process_frame(frame, direction)
            if isinstance(frame, TranscriptionFrame) and direction == FrameDirection.DOWNSTREAM:
                text = frame.text.strip()
                if len(text) < 3:
                    logger.info(f"[NoVAD] Ignoring noise: '{text}'")
                    return

                now = time.monotonic()
                if speaking_state.is_speaking:
                    logger.info(f"[NoVAD] Interruption: '{text}'")
                    speaking_state.speaking_until = 0.0
                    asyncio.create_task(vobiz_player._stop_playing())

                if now - self._last_user_ts < 1.5:
                    logger.info(f"[NoVAD] Debounced: '{text}'")
                    return

                self._last_user_ts = now
                speaking_state.speaking_until = now + 5.0
                add_to_transcript("user", text)
                await self.push_frame(UserStartedSpeakingFrame())
                await self.push_frame(frame, direction)
                await self.push_frame(UserStoppedSpeakingFrame())
            else:
                await self.push_frame(frame, direction)

    class ContextTrimmer(FrameProcessor):
        MAX_CONV = 10

        async def process_frame(self, frame, direction: FrameDirection):
            await super().process_frame(frame, direction)
            if hasattr(frame, "messages") and direction == FrameDirection.DOWNSTREAM:
                msgs = frame.messages
                if len(msgs) > self.MAX_CONV + 2:
                    system_msgs = [m for m in msgs if m.get("role") == "system"]
                    conv_msgs   = [m for m in msgs if m.get("role") != "system"]
                    first_greeting = [conv_msgs[0]] if conv_msgs and conv_msgs[0].get("role") == "assistant" else []
                    recent = conv_msgs[-(self.MAX_CONV):]
                    if first_greeting and first_greeting[0] in recent:
                        first_greeting = []
                    frame.messages = system_msgs + first_greeting + recent
            await self.push_frame(frame, direction)

    class TranscriptCapture(FrameProcessor):
        """Accumulates LLM TextFrames and stores them on LLMFullResponseEndFrame."""
        def __init__(self):
            super().__init__()
            self._buf: list[str] = []

        async def process_frame(self, frame, direction: FrameDirection):
            await super().process_frame(frame, direction)
            if isinstance(frame, TextFrame) and direction == FrameDirection.DOWNSTREAM:
                self._buf.append(frame.text)
            elif isinstance(frame, LLMFullResponseEndFrame) and direction == FrameDirection.DOWNSTREAM:
                if self._buf:
                    add_to_transcript("assistant", "".join(self._buf))
                    self._buf.clear()
            await self.push_frame(frame, direction)

    # ── Vobiz audio player ────────────────────────────────────────────────────
    vobiz_player = VobizAudioPlayer(
        call_uuid=call_uuid,
        auth_id=settings.VOBIZ_AUTH_ID,
        auth_token=settings.VOBIZ_AUTH_TOKEN,
        base_url=settings.PUBLIC_URL,
        speaking_state=speaking_state,
    )

    # ── Early greeting ────────────────────────────────────────────────────────
    _greeting_played_event = asyncio.Event()
    _greeting_succeeded = [False]

    async def _fire_early_greeting():
        t0 = time.monotonic()
        try:
            if greeting_task is None:
                return
            url, duration_s = await greeting_task
            speaking_state.speaking_until = time.monotonic() + duration_s + 2.5
            await vobiz_player._vobiz_play(url)
            logger.info(f"[Bot] Greeting played in {round((time.monotonic()-t0)*1000)}ms")
            _greeting_succeeded[0] = True
        except Exception as exc:
            logger.warning(f"[Bot] Early greeting failed: {exc}")
        finally:
            _greeting_played_event.set()

    asyncio.create_task(_fire_early_greeting())

    # ── Pipeline ──────────────────────────────────────────────────────────────
    vad_trigger       = NoVADTrigger()
    stt_debug         = STTDebugLogger()
    context_trimmer   = ContextTrimmer()
    transcript_capture= TranscriptCapture()

    pipeline = Pipeline([
        transport.input(),
        stt,
        stt_debug,
        vad_trigger,
        user_context,
        context_trimmer,
        llm,
        transcript_capture,
        tts,
        assistant_context,
        vobiz_player,
        transport.output(),
    ])

    task = PipelineTask(pipeline, PipelineParams(allow_interruptions=allow_interruptions))

    # ── on_client_connected ───────────────────────────────────────────────────
    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info(f"[Bot] Client connected call_uuid={call_uuid}")

        async def _play_greeting():
            try:
                await asyncio.wait_for(_greeting_played_event.wait(), timeout=8.0)
            except asyncio.TimeoutError:
                pass

            if _greeting_succeeded[0]:
                return

            # Fallback
            try:
                if greeting_task is not None:
                    greeting_url, duration_s = await greeting_task
                    speaking_state.speaking_until = time.monotonic() + duration_s + 2.5
                    await vobiz_player._vobiz_play(greeting_url)
                else:
                    from pipecat.frames.frames import TTSSpeakFrame
                    await task.queue_frames([TTSSpeakFrame(greeting)])
            except Exception as exc:
                logger.warning(f"[Bot] Fallback greeting failed: {exc}")
                try:
                    from pipecat.frames.frames import TTSSpeakFrame
                    await task.queue_frames([TTSSpeakFrame(greeting)])
                except Exception:
                    pass

        asyncio.create_task(_play_greeting())

    # ── on_client_disconnected ────────────────────────────────────────────────
    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info(f"[Bot] Disconnected — saving transcript ({len(transcript)} turns)")

        summary, outcome = await _generate_call_summary(transcript, lead_name)

        try:
            from sqlalchemy import update as _update
            from sqlalchemy.sql import func as _func
            async with AsyncSessionFactory() as db:
                await db.execute(
                    _update(CallLog)
                    .where(CallLog.call_uuid == _effective_uuid)
                    .values(
                        transcript=transcript,
                        summary=summary,
                        outcome=outcome,
                        ended_at=_func.now(),
                    )
                )
                await db.commit()
            logger.info(f"[Bot] Call log saved outcome={outcome}")
        except Exception as exc:
            logger.error(f"[Bot] Failed to save call log: {exc}")

        await task.cancel()

    # ── Run ───────────────────────────────────────────────────────────────────
    runner = PipelineRunner(handle_sigint=False)
    await runner.run(task)
