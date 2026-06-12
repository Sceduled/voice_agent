"""
app/voice_agent/elevenlabs_patched.py
──────────────────────────────────────
ElevenLabsRestTTSService: REST-based TTS with sentence-level streaming.

WHY REST INSTEAD OF WEBSOCKET
──────────────────────────────
Vobiz REST Play API requires a COMPLETE audio file before it starts playing.
The WebSocket approach streams audio in chunks, then waits stop_frame_timeout_s
(1.0 s) of silence to know the stream ended, THEN flushes the buffer. That dead
wait happens on every single conversation turn.

SENTENCE STREAMING OPTIMISATION
────────────────────────────────
Instead of waiting for the FULL LLM response before starting TTS, we detect
the first sentence boundary in the streaming LLM output and fire TTS immediately
for sentence 1. The remaining text is synthesised after LLMFullResponseEndFrame.

  Old flow:  LLM streams (350ms full) → TTS(full 20 words, 900ms) → play
             Total to first audio: ~1250ms

  New flow:  LLM streams → sentence 1 ready (~150ms) → TTS(sentence 1, ~400ms) → play
             While sentence 1 plays → TTS(remainder) fires in parallel
             Total to first audio: ~550ms  (saves ~700ms)

VobizAudioPlayer queues the two segments and plays them back-to-back.
"""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Optional

import httpx

from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    StartInterruptionFrame,
    TextFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

logger = logging.getLogger(__name__)

# Sentence boundary patterns:
# - Period: only a sentence end if NOT preceded by a digit AND NOT followed by a digit
#   (avoids splitting "1.5 crore", "2.5 lakh", "3.2 km")
# - ! and ?: always a sentence end IF followed by whitespace or end-of-string
_SENT_BOUNDARY = re.compile(
    r'(?:'
    r'(?<!\d)\.(?!\d)'   # period not surrounded by digits
    r'|'
    r'[!?]'              # ! and ? are always sentence ends
    r')'
    r'(?=\s|$)'
)


def _split_first_sentence(text: str, min_chars: int = 20) -> tuple[str, str]:
    """
    Split `text` into (first_sentence, remainder).
    Returns ("", text) if no good split point found.
    """
    if len(text) < min_chars:
        return "", text
    m = _SENT_BOUNDARY.search(text, min_chars)
    if not m:
        return "", text
    end = m.end()
    first = text[:end].strip()
    rest = text[end:].lstrip()
    # Only split if both parts are non-trivial
    if len(first) < 10 or not rest:
        return "", text
    return first, rest


class ElevenLabsRestTTSService(FrameProcessor):
    """
    Drop-in TTS service using ElevenLabs REST API with sentence streaming.

    - Watches streaming LLM TextFrames for the first sentence boundary.
    - Fires TTS for sentence 1 immediately (doesn't wait for full response).
    - Fires TTS for remaining text after LLMFullResponseEndFrame.
    - Pushes TextFrame(full_text) + LLMFullResponseEndFrame so
      LLMAssistantContextAggregator updates multi-turn context correctly.
    """

    def __init__(
        self,
        api_key: str,
        voice_id: str,
        model: str = "eleven_flash_v2_5",
        stability: float | None = None,
        similarity_boost: float | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._api_key = api_key
        self._voice_id = voice_id
        self._model = model
        self._voice_settings: dict = {}
        if stability is not None and similarity_boost is not None:
            self._voice_settings = {
                "stability": stability,
                "similarity_boost": similarity_boost,
            }
        # Rolling buffer for current LLM response
        self._stream_buf: list[str] = []   # pending text (post first sentence)
        self._full_buf: list[str] = []     # full response (for context aggregator)
        self._first_sent_fired: bool = False
        self._interrupt_pending: bool = False

        # Track background sentence-1 task so we can cancel it on interruption
        self._sent1_task: Optional[asyncio.Task] = None

        # Persistent HTTP client — reuses TCP connection across turns.
        self._http = httpx.AsyncClient(timeout=httpx.Timeout(8.0, connect=2.0))

        # Pre-warm TCP+TLS — schedule only if a running loop exists.
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._prewarm())
        except RuntimeError:
            pass  # no running loop at init time — prewarm skipped

    async def _prewarm(self) -> None:
        """Warm the TCP+TLS connection to ElevenLabs so first TTS call is fast."""
        try:
            await self._http.head(
                "https://api.elevenlabs.io/v1/voices",
                headers={"xi-api-key": self._api_key},
            )
            logger.debug("[ElevenLabsREST] Connection pre-warmed")
        except Exception:
            pass  # non-fatal

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TextFrame) and direction == FrameDirection.DOWNSTREAM:
            if self._interrupt_pending:
                return  # discard LLM output after interruption

            token = frame.text
            self._stream_buf.append(token)
            self._full_buf.append(token)

            # Try to fire sentence 1 early (before full LLM response is done)
            if not self._first_sent_fired:
                current = "".join(self._stream_buf)
                sent1, remainder = _split_first_sentence(current)
                if sent1:
                    self._stream_buf = [remainder] if remainder else []
                    self._first_sent_fired = True
                    logger.info(f"[ElevenLabsREST] Sentence-1 early fire ({len(sent1)} chars): '{sent1[:60]}'")
                    # Fire in background — track task so we can cancel on interruption
                    try:
                        loop = asyncio.get_running_loop()
                        self._sent1_task = loop.create_task(self._synthesize(sent1))
                    except RuntimeError:
                        pass

        elif isinstance(frame, LLMFullResponseEndFrame) and direction == FrameDirection.DOWNSTREAM:
            if self._interrupt_pending:
                self._interrupt_pending = False
                self._stream_buf.clear()
                self._full_buf.clear()
                self._first_sent_fired = False
                self._sent1_task = None
                await self.push_frame(frame, direction)
                return

            full_text = "".join(self._full_buf).strip()
            remaining = "".join(self._stream_buf).strip()
            self._stream_buf.clear()
            self._full_buf.clear()
            self._first_sent_fired = False
            self._sent1_task = None

            if remaining:
                # Synthesise the second part of the response
                await self._synthesize(remaining)

            # Push full text so LLMAssistantContextAggregator records it correctly.
            if full_text:
                await self.push_frame(TextFrame(full_text))
            await self.push_frame(LLMFullResponseEndFrame())

        elif isinstance(frame, TTSSpeakFrame) and direction == FrameDirection.DOWNSTREAM:
            # Direct TTS trigger (used for greeting fallback)
            await self._synthesize(frame.text)
            # Don't push TTSSpeakFrame downstream — consumed here.

        elif isinstance(frame, StartInterruptionFrame):
            # Cancel in-flight sentence-1 task if still running
            if self._sent1_task and not self._sent1_task.done():
                self._sent1_task.cancel()
            self._sent1_task = None
            self._interrupt_pending = True
            self._stream_buf.clear()
            self._full_buf.clear()
            self._first_sent_fired = False
            await self.push_frame(frame, direction)

        else:
            await self.push_frame(frame, direction)

    async def _synthesize(self, text: str) -> None:
        logger.info(f"[ElevenLabsREST] Synthesizing ({len(text)} chars): '{text[:80]}'")
        await self.push_frame(TTSStartedFrame())

        try:
            resp = await self._http.post(
                f"https://api.elevenlabs.io/v1/text-to-speech/{self._voice_id}"
                "?output_format=pcm_16000",
                headers={
                    "xi-api-key": self._api_key,
                    "Content-Type": "application/json",
                },
                json={
                    "text": text,
                    "model_id": self._model,
                    **({
                        "voice_settings": self._voice_settings
                    } if self._voice_settings else {}),
                },
            )
            resp.raise_for_status()
            audio_bytes = resp.content
            logger.info(f"[ElevenLabsREST] REST returned {len(audio_bytes)} bytes")
            await self.push_frame(TTSAudioRawFrame(audio_bytes, 16000, 1))

        except asyncio.CancelledError:
            logger.info("[ElevenLabsREST] Synthesize cancelled (interruption)")
            # Push TTSStoppedFrame so pipeline state stays consistent
        except Exception as exc:
            logger.error(f"[ElevenLabsREST] REST call failed: {type(exc).__name__}: {exc}")

        # TTSStoppedFrame always pushed so VobizAudioPlayer flushes/queues correctly.
        await self.push_frame(TTSStoppedFrame())
