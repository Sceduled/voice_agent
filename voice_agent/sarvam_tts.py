import asyncio
import base64
import httpx
import io
import re
import wave
from typing import Optional

from loguru import logger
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

# Sentence boundary: punctuation (.!?) followed by whitespace and an uppercase
# letter or apostrophe. Avoids splitting "1.5 crore" (lowercase after decimal).
_SENT_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z\'"])')

# Minimum characters in sentence 1 before we fire early synthesis.
# Short fillers ("Sure!", "Of course!") synthesize and finish playing before
# sentence 2 is ready, causing an audible gap. Keep them bundled instead.
_MIN_SENT1_CHARS = 40


class SarvamTTSService(FrameProcessor):
    """
    Sarvam AI TTS with sentence streaming.

    As soon as the first substantial sentence boundary is detected in the LLM
    stream, synthesis fires immediately (sentence 1). The remainder synthesizes
    after LLMFullResponseEndFrame. VobizAudioPlayer's _play_queue plays both
    segments back-to-back with no gap.

    A persistent httpx client is reused across all synthesis calls to avoid
    TCP+TLS setup overhead (~100-150ms) on every turn.
    """

    @staticmethod
    def _clean_text(text: str) -> str:
        text = text.replace("—", ", ").replace("–", ", ")
        text = re.sub(r"[*_`#]", "", text)
        text = re.sub(r" {2,}", " ", text)
        return text.strip()

    def __init__(
        self,
        *,
        api_key: str,
        voice_id: str = "shubh",
        model: str = "bulbul:v3",
        language: str = "en-IN",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._api_key = api_key
        self._voice_id = voice_id
        self._model = model
        self._language = language
        self._url = "https://api.sarvam.ai/text-to-speech"

        # Persistent client — reuses TCP connection to avoid ~100-150ms
        # handshake overhead on every synthesis call.
        self._http = httpx.AsyncClient(timeout=10.0)

        self._stream_buf: list[str] = []
        self._full_buf: list[str] = []
        self._interrupt_pending: bool = False
        self._sent1_task: Optional[asyncio.Task] = None
        self._first_sent_fired: bool = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TextFrame) and direction == FrameDirection.DOWNSTREAM:
            if self._interrupt_pending:
                return
            self._stream_buf.append(frame.text)
            self._full_buf.append(frame.text)

            # Fire sentence 1 synthesis as soon as its boundary appears and
            # it's long enough to avoid a playback gap before sentence 2.
            if not self._first_sent_fired:
                joined = "".join(self._stream_buf)
                parts = _SENT_BOUNDARY.split(joined, maxsplit=1)
                if len(parts) == 2:
                    sent1, remainder = parts
                    if len(sent1) >= _MIN_SENT1_CHARS:
                        self._stream_buf = [remainder]
                        self._first_sent_fired = True
                        logger.debug(f"[SarvamTTS] Streaming sentence 1: '{sent1[:60]}'")
                        self._sent1_task = asyncio.create_task(self._synthesize(sent1))
                        # Yield immediately so the synthesis task starts its
                        # HTTP call now, not after more TextFrames arrive.
                        await asyncio.sleep(0)

        elif isinstance(frame, LLMFullResponseEndFrame):
            was_interrupted = self._interrupt_pending
            self._interrupt_pending = False
            self._first_sent_fired = False

            if not was_interrupted:
                remainder = self._clean_text("".join(self._stream_buf))
                self._stream_buf.clear()
                full_text = "".join(self._full_buf)
                self._full_buf.clear()

                # Await sentence 1 first so VobizAudioPlayer queues segments
                # in the correct playback order.
                if self._sent1_task is not None:
                    try:
                        await self._sent1_task
                    except asyncio.CancelledError:
                        remainder = ""
                    self._sent1_task = None

                if remainder:
                    logger.debug(f"[SarvamTTS] Synthesizing remainder: '{remainder[:60]}'")
                    await self._synthesize(remainder)

                await self.push_frame(TextFrame(full_text))
                await self.push_frame(frame, direction)
            else:
                self._stream_buf.clear()
                self._full_buf.clear()
                if self._sent1_task is not None:
                    self._sent1_task.cancel()
                    self._sent1_task = None
                await self.push_frame(frame, direction)

        elif isinstance(frame, TTSSpeakFrame):
            if frame.text.strip():
                await self._synthesize(frame.text)

        elif isinstance(frame, StartInterruptionFrame):
            self._interrupt_pending = True
            self._first_sent_fired = False
            if self._sent1_task is not None:
                self._sent1_task.cancel()
                self._sent1_task = None
            self._stream_buf.clear()
            self._full_buf.clear()
            await self.push_frame(frame, direction)

        else:
            await self.push_frame(frame, direction)

    async def _synthesize(self, text: str) -> None:
        text = self._clean_text(text)
        if not text:
            await self.push_frame(TTSStartedFrame())
            await self.push_frame(TTSStoppedFrame())
            return
        logger.debug(f"[SarvamTTS] Synthesizing: '{text[:80]}'")

        headers = {
            "api-subscription-key": self._api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "inputs": [text],
            "target_language_code": self._language,
            "speaker": self._voice_id,
            "speech_sample_rate": 16000,
            "enable_preprocessing": True,
            "model": self._model,
        }

        await self.push_frame(TTSStartedFrame())
        try:
            response = await self._http.post(
                self._url, json=payload, headers=headers
            )
            if response.status_code != 200:
                logger.error(
                    f"[SarvamTTS] HTTP {response.status_code}: {response.text[:300]}"
                )
            response.raise_for_status()

            data = response.json()
            if "audios" in data and len(data["audios"]) > 0:
                audio_b64 = data["audios"][0]
                audio_bytes = base64.b64decode(audio_b64)

                with io.BytesIO(audio_bytes) as wav_io:
                    with wave.open(wav_io, "rb") as wf:
                        sample_rate = wf.getframerate()
                        num_channels = wf.getnchannels()
                        raw_pcm = wf.readframes(wf.getnframes())

                await self.push_frame(
                    TTSAudioRawFrame(
                        audio=raw_pcm,
                        sample_rate=sample_rate,
                        num_channels=num_channels,
                    )
                )
                logger.debug(
                    f"[SarvamTTS] Audio ready: {len(raw_pcm)} bytes @ {sample_rate}Hz"
                )
            else:
                logger.error(f"[SarvamTTS] No audio in response: {data}")

        except asyncio.CancelledError:
            logger.info("[SarvamTTS] Synthesis cancelled (interruption)")
            raise
        except Exception as exc:
            logger.error(f"[SarvamTTS] Error: {exc}")

        await self.push_frame(TTSStoppedFrame())
